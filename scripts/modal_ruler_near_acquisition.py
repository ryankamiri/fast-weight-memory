"""Separate resource-bounded app for near acquisition and its immutable control."""

import json
from pathlib import Path
import time

import modal
import torch

from architectures.taal.qwen.configuration import TaalQwen3Config
from evaluation.storage import atomic_json, file_sha256
from scripts.cloud_training import CloudRun
from scripts.modal_batching_pilots import initial_checkpoint_source
import scripts.modal_ruler_initialization as initialization_worker
from scripts.modal_ruler_numeric import audit
from scripts.modal_training import artifacts, cache, executions, image, prepare_workspace, volumes
from training.checkpoint_storage import checkpoint_metadata

app = modal.App('taal-ruler-near-acquisition', include_source=False)


@app.function(image=image, gpu='A100-40GB', cpu=2, memory=32768, volumes=volumes,
              env={'WANDB_MODE': 'offline'}, secrets=[modal.Secret.from_name('taal-wandb')],
              timeout=3600, retries=0, max_containers=1, single_use_containers=True)
def learn(request, checkpoint, metadata_sha256, dataset, manifest_sha256, device='cuda'):
    run = CloudRun(**request)
    if run.hours != 1 or run.attempts != 1:
        raise ValueError('Near acquisition permits one one-hour allocation')
    # Separate hard-timeout/app ownership; the tested training logic remains shared.
    return initialization_worker.learn.local(
        request, checkpoint, metadata_sha256, dataset, manifest_sha256,
        initialization='inherited', device=device, acquisition='near')


def control_provenance(source, metadata):
    if metadata['progress']['step'] != 128:
        raise ValueError('Control must be immutable optimizer step128')
    if any(metadata['progress'].get(name, 0) for name in ('skipped_updates', 'nan_losses', 'nan_gradients', 'infinite_losses', 'infinite_gradients')):
        raise ValueError('Control has skipped or non-finite training updates')
    recipe = metadata['training_config']
    config = TaalQwen3Config.from_pretrained(source, local_files_only=True)
    if (config.execution_precision != 'fp32' or config.memory_chunk_size != 8
            or config.working_memory_size != 128 or recipe['training']['trainable_parameters'] != 'taal_only'
            or recipe['training'].get('initial_taal_gate') is not None
            or not recipe['training'].get('initialize_from_checkpoint')):
        raise ValueError('Expected inherited memory with frozen FP32/C8/KV128 Qwen and preserved gates')
    if not Path(recipe['training']['initialize_from_checkpoint']).name.endswith('step1920'):
        raise ValueError('Control must inherit the word-trained step1920 checkpoint')
    if (recipe['data']['batch_size'] != 4 or recipe['training']['gradient_accumulation_steps'] != 1
            or recipe['optimizer']['lr'] != 3e-4):
        raise ValueError('Control training recipe differs from matched B4/GA1/LR3e-4 arm')
    state = torch.load(source / 'trainer_state.pt', map_location='cpu', weights_only=False)
    steps = [float(value['step']) for value in state['optimizer']['state'].values()]
    if not steps or min(steps) != 128 or max(steps) != 128:
        raise ValueError('Control Adam counters do not match 128 updates from fresh moments')
    provenance = {'optimizer_steps': {'min': min(steps), 'max': max(steps)},
                  'training_parent': recipe['training']['initialize_from_checkpoint'],
                  'initialization_record_available': False,
                  'limit': 'Adam counters support, but alone do not prove, an optimizer reset.'}
    training_manifest = Path(recipe['data'].get('manifest_path') or '__missing_training_manifest__')
    provenance['training_manifest_available'] = training_manifest.is_file()
    if training_manifest.is_file():
        provenance['training_manifest_sha256'] = file_sha256(training_manifest)
    initial_path = Path('output') / source.parent.name / 'initialization.json'
    if initial_path.exists():
        initial = json.loads(initial_path.read_text())
        if (initial['initialization'] != 'inherited' or initial['starting_step'] != 0
                or initial['optimizer_state_entries'] != 0 or not initial['backbone']['verified_equal']):
            raise ValueError('Initialization record disagrees with matched inherited fresh-Adam control')
        provenance.update(initialization_record_available=True,
                          initialization_record_sha256=file_sha256(initial_path), initialization=initial)
    return provenance


@app.function(image=image, gpu='A100-40GB', cpu=2, memory=32768, volumes=volumes,
              timeout=900, retries=0, max_containers=1, single_use_containers=True)
def audit_control(request, checkpoint, metadata_sha256, dataset, manifest_sha256, device='cuda'):
    run = CloudRun(**request)
    if run.hours != 0.25 or run.attempts != 1:
        raise ValueError('Control audit permits one 15-minute allocation')
    if not executions.put('ruler-near-control:' + run.name, modal.current_function_call_id(), skip_if_exists=True):
        raise ValueError('Already attempted')
    started = time.time()
    output = Path('output') / run.name
    summary = {'complete': False, 'training_updates': 0, 'reservation_usd': 1,
               'hard_timeout_seconds': 900, 'automatic_extension': False}
    try:
        prepare_workspace(run)
        source = initial_checkpoint_source(checkpoint, metadata_sha256, run.name)
        metadata = checkpoint_metadata(source)
        provenance = control_provenance(source, metadata)
        dataset = Path(dataset)
        if file_sha256(dataset / 'manifest.json') != manifest_sha256:
            raise ValueError('Dataset manifest changed')
        manifest = json.loads((dataset / 'manifest.json').read_text())
        if (manifest['design_version'] != 'ruler-numeric-counterbalanced-v1'
                or manifest['digit_width'] != 1 or manifest.get('transform', {}).get('version') != 'same-length-just-evicted-v1'
                or set(manifest['files']) != {'train', 'val', 'official', 'far'}):
            raise ValueError('Expected the frozen matched near/far dataset')
        if (provenance['training_manifest_available']
                and provenance['training_manifest_sha256'] != manifest['parent_manifest_sha256']):
            raise ValueError('Control was not trained on the original far acquisition dataset')
        for name, info in manifest['files'].items():
            suffix = '.jsonl' if name in ('train', 'val') else '.json'
            if file_sha256(dataset / (name + suffix)) != info['sha256']:
                raise ValueError('Dataset file changed: ' + name)
        cohorts = {'val': [json.loads(line) for line in (dataset / 'val.jsonl').read_text().splitlines()],
                   'far': json.loads((dataset / 'far.json').read_text())}
        if any(len(rows) != 32 for rows in cohorts.values()):
            raise ValueError('Expected 32 near and 32 far validation examples')
        for near, far in zip(cohorts['val'], cohorts['far'], strict=True):
            if (near['example_id'] != far['example_id'] or near['answer'] != far['answer']
                    or len(near['prompt_input_ids']) != len(far['prompt_input_ids'])
                    or not 128 < near['metadata']['verified_gap_tokens'] <= 192
                    or far['metadata']['verified_gap_tokens'] <= 192):
                raise ValueError('Near/far control rows are not matched')
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(output / 'request.json', {
            'run': request, 'checkpoint': str(source), 'metadata_sha256': metadata_sha256,
            'dataset_manifest_sha256': manifest_sha256, 'provenance': provenance,
            'planned_generations': 64, 'conditions': ['trained/val', 'trained/far'],
            'max_new_tokens': 32, 'greedy': True, 'save_traces': True,
            'training_updates': 0, 'hard_timeout_seconds': 900, 'reservation_usd': 1})
        atomic_json(output / 'cohorts.json', cohorts)
        artifacts.commit()
        summary['audit'] = audit(source, cohorts, output / 'audit-step128', started + 840,
                                 run.source_sha256, device,
                                 [('trained', 'val', 1., 32), ('trained', 'far', 1., 32)], ())
        after = checkpoint_metadata(source)
        if after != metadata or file_sha256(source / 'training_metadata.json') != metadata_sha256:
            raise ValueError('Source checkpoint changed during read-only audit')
        summary['source_preserved'] = True
        summary['complete'] = summary['audit']['complete']
        return summary
    finally:
        summary['wall_seconds'] = time.time() - started
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(output / 'summary.json', summary)
        artifacts.commit()
        cache.commit()
