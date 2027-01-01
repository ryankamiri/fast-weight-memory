"""Read-only whole-episode memory-read control for the numeric step256 audit."""

import json
from pathlib import Path
import time

import modal

from architectures.taal.qwen.configuration import TaalQwen3Config
from evaluation.storage import atomic_json, file_sha256
from scripts.cloud_training import CloudRun
from scripts.modal_batching_pilots import initial_checkpoint_source
from scripts.modal_ruler_numeric import audit
from scripts.modal_training import artifacts, cache, executions, image, prepare_workspace, volumes
from training.checkpoint_storage import checkpoint_metadata

app = modal.App('taal-ruler-memory-control', include_source=False)


def validate_checkpoint(source, metadata):
    progress = metadata['progress']
    if progress['step'] != 256:
        raise ValueError('Memory control requires immutable step256')
    for key in ('skipped_updates', 'nan_losses', 'nan_gradients', 'infinite_losses', 'infinite_gradients'):
        if progress.get(key) != 0:
            raise ValueError('Missing or nonzero training-health counter: ' + key)
    config = TaalQwen3Config.from_pretrained(source, local_files_only=True)
    recipe = metadata['training_config']
    if (config.execution_precision != 'fp32' or config.memory_chunk_size != 8
            or config.working_memory_size != 128 or config.max_persistent_kv_tokens != 0
            or recipe['training']['trainable_parameters'] != 'taal_only'):
        raise ValueError('Expected frozen-Qwen FP32/C8/KV128 with no pinned task-prefix KV')
    return {'training_scope': 'taal_only', 'precision': 'fp32', 'memory_chunk_size': 8,
            'working_memory_size': 128, 'max_persistent_kv_tokens': 0,
            'training_health': {key: progress[key] for key in ('skipped_updates', 'nan_losses', 'nan_gradients', 'infinite_losses', 'infinite_gradients')}}


@app.function(image=image, gpu='A100-40GB', cpu=2, memory=32768, volumes=volumes,
              timeout=900, retries=0, max_containers=1, single_use_containers=True)
def evaluate(request, checkpoint, metadata_sha256, dataset, manifest_sha256, device='cuda'):
    run = CloudRun(**request)
    if run.hours != 0.25 or run.attempts != 1:
        raise ValueError('Memory control permits one 15-minute allocation')
    if not executions.put('ruler-memory-control:' + run.name, modal.current_function_call_id(), skip_if_exists=True):
        raise ValueError('Already attempted')
    started = time.time()
    output = Path('output') / run.name
    summary = {'complete': False, 'training_updates': 0, 'reservation_usd': 1,
               'hard_timeout_seconds': 900, 'automatic_extension': False}
    try:
        prepare_workspace(run)
        source = initial_checkpoint_source(checkpoint, metadata_sha256, run.name)
        metadata = checkpoint_metadata(source)
        provenance = validate_checkpoint(source, metadata)
        dataset = Path(dataset)
        if file_sha256(dataset / 'manifest.json') != manifest_sha256:
            raise ValueError('Dataset manifest changed')
        manifest = json.loads((dataset / 'manifest.json').read_text())
        if (manifest['design_version'] != 'ruler-numeric-counterbalanced-v1' or manifest['digit_width'] != 1
                or 'transform' in manifest or set(manifest['files']) != {'train', 'val', 'official'}):
            raise ValueError('Expected original one-digit acquisition dataset, not near transformation')
        for name, item in manifest['files'].items():
            suffix = '.jsonl' if name in ('train', 'val') else '.json'
            if file_sha256(dataset / (name + suffix)) != item['sha256']:
                raise ValueError('Dataset file changed: ' + name)
        rows = [json.loads(line) for line in (dataset / 'val.jsonl').read_text().splitlines()]
        if len(rows) != 32 or len({row['example_id'] for row in rows}) != 32:
            raise ValueError('Expected all32 unique original validation rows')
        if any(row['metadata']['verified_gap_tokens'] <= 128 for row in rows):
            raise ValueError('Control expects facts outside KV128')
        training_manifest = Path(metadata['training_config']['data'].get('manifest_path') or '__missing_manifest__')
        provenance['training_manifest_available'] = training_manifest.is_file()
        if training_manifest.is_file():
            if file_sha256(training_manifest) != manifest_sha256:
                raise ValueError('Checkpoint training dataset differs from matched original dataset')
            provenance['training_manifest_sha256'] = manifest_sha256
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(output / 'request.json', {
            'run': request, 'checkpoint': str(source), 'metadata_sha256': metadata_sha256,
            'dataset_manifest_sha256': manifest_sha256, 'provenance': provenance,
            'planned_generations': 32, 'conditions': ['reads-off/val'],
            'memory_read_scale': 0.0, 'read_scale_scope': 'whole_episode',
            'retain_task_prefix': False, 'max_persistent_kv_tokens': 0,
            'max_new_tokens': 32, 'greedy': True, 'save_traces': True,
            'interpretation': 'Compare identical saved reads-on32 outputs. Disables the memory read path throughout prefix and answer; no state swap. Learned persistent/shared components remain, so this is not untouched sliding-window Qwen and does not alone prove all binding resides in memory weights.',
            'training_updates': 0, 'hard_timeout_seconds': 900, 'reservation_usd': 1})
        atomic_json(output / 'cohorts.json', {'val': rows})
        artifacts.commit()
        summary['audit'] = audit(source, {'val': rows}, output / 'audit-step256', started + 840,
                                 run.source_sha256, device, [('reads-off', 'val', 0., 32)], ())
        actual_path = output / 'audit-step256/reads-off/val/manifest.json'
        if actual_path.exists():
            actual = json.loads(actual_path.read_text())
            backend = actual['backend']
            if (backend['memory_read_scale'] != 0.0 or backend['read_scale_scope'] != 'whole_episode'
                    or backend['retain_task_prefix'] is not False
                    or backend['model_config']['max_persistent_kv_tokens'] != 0 or actual['save_traces'] is not True):
                raise ValueError('Executed read-control policy differs from requested policy')
            summary['executed_policy_verified'] = True
        else:
            summary['executed_policy_verified'] = False
        after = checkpoint_metadata(source)
        if after != metadata or file_sha256(source / 'training_metadata.json') != metadata_sha256:
            raise ValueError('Source checkpoint changed during read-only audit')
        summary['source_preserved'] = True
        summary['complete'] = summary['audit']['complete'] and summary['executed_policy_verified']
        return summary
    finally:
        summary['wall_seconds'] = time.time() - started
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(output / 'summary.json', summary)
        artifacts.commit()
        cache.commit()
