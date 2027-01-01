"""Bounded full-training generation coverage with explicit approximate FP32 batching."""
import json
from pathlib import Path
import time

import modal
import torch
from transformers import AutoTokenizer

from architectures.taal.qwen.configuration import TaalQwen3Config
from evaluation.models import load_model
from evaluation.storage import atomic_json, ensure_manifest, file_sha256, read_results
from scripts.cloud_training import CloudRun
from scripts.modal_batching_pilots import TimedAudit
from scripts.modal_learned_parity import checkpoint_receipt
from scripts.modal_training import artifacts, executions, image, prepare_workspace, volumes
from scripts.varied_retrieval import generation
from scripts.varied_retrieval_scoring import leading_value_correct
from evaluation.shared.benchmarks import exact_match

app = modal.App('taal-full-training-generation-coverage', include_source=False)


def compare_serial(rows, predictions, serial):
    wanted = {row['example_id'] for row in rows}
    answers = {row['example_id']: row['answer'] for row in rows}
    if not set(serial).issubset(wanted):
        raise ValueError('Serial comparison contains unexpected IDs')
    differences = []
    for key, old in serial.items():
        new = predictions.get(key)
        if new is None:
            continue
        old = dict(old, scores={'exact_match': exact_match(old['hypothesis'], answers[key]),
                                'leading_value_correct': leading_value_correct(old['hypothesis'], answers[key])})
        new = dict(new, scores={'exact_match': exact_match(new['hypothesis'], answers[key]),
                                'leading_value_correct': leading_value_correct(new['hypothesis'], answers[key])})
        fields = [field for field in ('generated_token_ids', 'stop_reason', 'hypothesis', 'scores')
                  if old.get(field) != new.get(field)]
        if fields:
            differences.append({'example_id': key, 'fields': fields,
                                'serial': {field: old.get(field) for field in fields},
                                'batched': {field: new.get(field) for field in fields}})
    return {'expected_overlap': len(serial), 'completed_overlap': len(set(serial) & set(predictions)),
            'differences': differences, 'rerun_automatically': False}


def audit_checkpoint(checkpoint, weights_sha256, metadata_sha256, cohorts, manifest,
                     serial_root, output, deadline, source_sha256, device='cuda'):
    checkpoint, manifest, serial_root, output = map(Path, (checkpoint, manifest, serial_root, output))
    before = checkpoint_receipt(checkpoint, weights_sha256)
    if before['progress']['step'] != 768:
        raise ValueError('Expected terminal step768')
    if before['metadata_sha256'] != metadata_sha256:
        raise ValueError('Immutable checkpoint metadata changed')
    config = TaalQwen3Config.from_pretrained(checkpoint, local_files_only=True)
    if config.memory_chunk_size != 8 or config.execution_precision != 'fp32':
        raise ValueError('Coverage audit requires C8 FP32')
    model = load_model(str(checkpoint), config, dtype=torch.float32).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    provenance = {'checkpoint': str(checkpoint), 'checkpoint_sha256': weights_sha256,
                  'tokenizer': str(checkpoint), 'source_sha256': source_sha256,
                  'precision': 'fp32', 'chunk_size': 8}
    summary = {'complete': False, 'cohorts': {}, 'generation_batch_size': 4,
               'precision_scope': 'Approximate FP32 equal-length batching; strict trace parity not claimed',
               'max_new_tokens': 32, 'save_traces': True, 'held_out_test_used': False}
    started = time.time()
    try:
        for name, rows in cohorts.items():
            ensure_manifest(output / name / 'planned-rows.json', rows)
            complete = generation(model, tokenizer, provenance, rows, output / name,
                                  TimedAudit(deadline), dataset_manifest=manifest,
                                  max_new_tokens=32, generation_batch_size=4)
            predictions = read_results(output / name / 'predictions.jsonl', 'example_id')
            serial_name = 'seen16' if name == 'train256' else 'val32'
            serial = read_results(serial_root / serial_name / 'predictions.jsonl', 'example_id')
            summary['cohorts'][name] = {'complete': complete, 'planned': len(rows), 'completed': len(predictions),
                                      'serial_comparison': compare_serial(rows, predictions, serial)}
            if not complete:
                return summary
        summary['complete'] = True
        return summary
    finally:
        summary['wall_seconds'] = time.time() - started
        summary['checkpoint_unchanged'] = checkpoint_receipt(checkpoint, weights_sha256) == before
        atomic_json(output / 'summary.json', summary)
        del model


@app.function(image=image, gpu='A100-40GB', cpu=2, memory=32768, volumes=volumes,
              timeout=2700, retries=0, single_use_containers=True, max_containers=1)
def evaluate(request, checkpoint, weights_sha256, metadata_sha256, dataset,
             manifest_sha256, serial_root, device='cuda'):
    started = time.time()
    run = CloudRun(**request)
    if run.hours != 0.75 or run.attempts != 1:
        raise ValueError('Coverage audit requires one bounded45-minute attempt')
    if not executions.put(f'full-training-audit:{run.name}', modal.current_function_call_id(), skip_if_exists=True):
        raise ValueError('Evaluation allocation already exists')
    prepare_workspace(run)
    checkpoint, dataset = Path(checkpoint), Path(dataset)
    if checkpoint.name != 'step-768-immutable':
        raise ValueError('Audit requires frozen terminal step768, never rolling final')
    if file_sha256(dataset / 'manifest.json') != manifest_sha256:
        raise ValueError('Frozen dataset manifest changed')
    train = [json.loads(line) for line in (dataset / 'train.jsonl').read_text().splitlines()]
    val = json.loads((dataset / 'audit-cohorts.json').read_text())['val32']
    if len(train) != 256 or len(val) != 32 or len({r['example_id'] for r in train}) != 256:
        raise ValueError('Expected all256 distinct training rows and32 fixed validation rows')
    manifest = json.loads((dataset / 'manifest.json').read_text())
    if file_sha256(dataset / 'train.jsonl') != manifest['files']['train']['sha256']:
        raise ValueError('Training rows changed')
    val_file = dataset / 'val.jsonl'
    if file_sha256(val_file) != manifest['files']['val']['sha256'] or val != [json.loads(line) for line in val_file.read_text().splitlines()]:
        raise ValueError('Validation rows changed')
    for name, expected in [('seen16', 16), ('val32', 32)]:
        serial_path = Path(serial_root) / name
        serial_manifest = json.loads((serial_path / 'manifest.json').read_text())
        if serial_manifest['backend']['checkpoint_sha256'] != weights_sha256 or len(read_results(serial_path / 'predictions.jsonl', 'example_id')) != expected:
            raise ValueError('Serial comparison must use completed same-checkpoint audit')
    output = Path('output') / run.name
    ensure_manifest(output / 'request.json', {'request': request, 'checkpoint': str(checkpoint),
                    'weights_sha256': weights_sha256, 'metadata_sha256': metadata_sha256,
                    'manifest_sha256': manifest_sha256, 'serial_root': str(serial_root)})
    try:
        return audit_checkpoint(checkpoint, weights_sha256, metadata_sha256,
                                {'train256': train, 'val32': val}, dataset / 'manifest.json',
                                serial_root, output, started + 2580, run.source_sha256, device)
    finally:
        artifacts.commit()


@app.function(image=image, cpu=1, memory=4096, volumes={'/artifacts': artifacts},
              timeout=300, retries=0, single_use_containers=True, max_containers=1)
def freeze_final(expected_source_sha256, weights_sha256, metadata_sha256, artifact_root='/artifacts'):
    from scripts.cloud_training import source_fingerprint
    from scripts.modal_training import ROOT
    from training.checkpoint_storage import checkpoint_metadata, copy_checkpoint

    if source_fingerprint(ROOT) != expected_source_sha256:
        raise ValueError('Snapshot source differs from receipt')
    root = Path(artifact_root) / 'checkpoints/chunk8-b4-lr0003-matched2048examples-20261201'
    original, immutable = root / 'final', root / 'step-768-immutable'
    metadata = checkpoint_metadata(original)
    if (metadata['progress']['step'] != 768
            or metadata['files']['model.safetensors'] != weights_sha256
            or file_sha256(original / 'training_metadata.json') != metadata_sha256):
        raise ValueError('Terminal B4 checkpoint differs from receipt')
    if not immutable.exists():
        copy_checkpoint(original, immutable, {'snapshot_origin': str(original)},
                        sync_directory=artifact_root, modal_volume='taal-runs' if artifact_root == '/artifacts' else None)
    saved = checkpoint_metadata(immutable)
    if any(saved[key] != metadata[key] for key in ('progress', 'files', 'training_config')):
        raise ValueError('Immutable snapshot differs from terminal checkpoint')
    artifacts.commit()
    return {'checkpoint': str(immutable.relative_to(artifact_root)),
            'metadata_sha256': file_sha256(immutable / 'training_metadata.json'),
            'weights_sha256': saved['files']['model.safetensors'],
            'trainer_state_sha256': saved['files']['trainer_state.pt'], 'progress': saved['progress']}
