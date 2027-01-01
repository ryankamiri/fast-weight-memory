"""Bounded native128 oracle-prefix generation diagnostic; no automatic launch."""
import json
from pathlib import Path
import time

import modal
import torch
from transformers import AutoTokenizer

from architectures.taal.qwen.configuration import TaalQwen3Config
from evaluation.models import load_model
from evaluation.shared.backends import QwenBackend
from evaluation.storage import atomic_json, file_sha256
from scripts.cloud_training import CloudRun
from scripts.modal_batching_pilots import initial_checkpoint_source
from scripts.modal_training import artifacts, executions, image, prepare_workspace, volumes
from scripts.ruler_oracle_prefix import evaluate_conditions, select_rows
from training.checkpoint_storage import checkpoint_metadata
from utils.precision import precision_context

app = modal.App('taal-native-oracle-prefix', include_source=False)


@app.function(image=image, gpu='A100-40GB', cpu=2, memory=32768, volumes=volumes,
              timeout=600, retries=0, max_containers=1, single_use_containers=True)
def evaluate(request, checkpoint, metadata_sha256, dataset, manifest_sha256, device='cuda'):
    run = CloudRun(**request)
    if run.hours != 0.25 or run.attempts != 1:
        raise ValueError('One ten-minute allocation required')
    if not executions.put('oracle-prefix:' + run.name, modal.current_function_call_id(), skip_if_exists=True):
        raise ValueError('Already attempted')
    started = time.time(); output = Path('output') / run.name
    summary = {'complete': False, 'training_updates': 0, 'reservation_usd': 1,
               'hard_timeout_seconds': 600, 'automatic_extension': False}
    try:
        prepare_workspace(run)
        source = initial_checkpoint_source(checkpoint, metadata_sha256, run.name)
        metadata = checkpoint_metadata(source)
        if metadata['progress']['step'] != 128 or metadata['progress']['examples_seen'] != 512:
            raise ValueError('Expected native first-epoch128 checkpoint')
        dataset = Path(dataset); manifest_path = dataset / 'manifest.json'
        if file_sha256(manifest_path) != manifest_sha256:
            raise ValueError('Frozen dataset manifest changed')
        manifest = json.loads(manifest_path.read_text()); val_path = dataset / 'val.jsonl'
        if file_sha256(val_path) != manifest['files']['val']['sha256']:
            raise ValueError('Frozen validation changed')
        rows = [json.loads(line) for line in val_path.read_text().splitlines()]
        if len(rows) != 128:
            raise ValueError('Expected native validation128')
        tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
        selected = select_rows(rows, tokenizer)
        config = TaalQwen3Config.from_pretrained(source, local_files_only=True)
        if config.execution_precision != 'fp32' or config.memory_chunk_size != 8 or config.working_memory_size != 128:
            raise ValueError('Unexpected native checkpoint configuration')
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(output / 'selection.json', [{'visibility': kind, 'row': row} for kind, row in selected])
        atomic_json(output / 'request.json', {'run': request, 'checkpoint': str(source), 'metadata_sha256': metadata_sha256,
            'dataset_manifest_sha256': manifest_sha256, 'core_generations': 48, 'optional_generations': 24,
            'prefix_digits': [0, 1, 3, 6], 'max_new_tokens': 12, 'save_traces': True,
            'sealed_test_opened': False, 'read_scale_scope': 'Whole episode',
            'interpretation': 'Oracle prefix changes KV, neural memory and autoregressive conditioning; cannot prove memory storage.'})
        model = load_model(str(source), config, dtype=torch.float32).to(device).eval()
        def backend(scale):
            return QwenBackend(model, tokenizer, {'checkpoint': str(source), 'tokenizer': str(source), 'source_sha256': run.source_sha256, 'precision': 'fp32'},
                {'max_new_tokens': 12, 'do_sample': False}, memory_read_scale=scale)
        with precision_context(torch.device(device), 'fp32'):
            summary['audit'] = evaluate_conditions(backend, tokenizer, selected, output / 'audit', started + 555)
        summary['complete'] = summary['audit']['complete_core']
        if checkpoint_metadata(source) != metadata or file_sha256(source / 'training_metadata.json') != metadata_sha256:
            raise ValueError('Checkpoint source changed')
        summary['checkpoint_preserved'] = True
        return summary
    finally:
        summary['wall_seconds'] = time.time()-started
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(output / 'summary.json', summary)
        artifacts.commit()
