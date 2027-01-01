"""Bounded distance-acquisition diagnostic starting from the direct seven-digit parent."""

import json
from pathlib import Path

import modal

from architectures.taal.qwen.configuration import TaalQwen3Config
from evaluation.storage import ensure_manifest, file_sha256
from scripts.cloud_training import CloudRun
from scripts.modal_batching_pilots import initial_checkpoint_source
import scripts.modal_ruler_initialization as worker
from scripts.modal_training import artifacts, image, prepare_workspace, volumes
from scripts.ruler_numeric_data import numeric_digit_width
from training.checkpoint_storage import checkpoint_metadata

app = modal.App('taal-ruler-near-seven-acquisition', include_source=False)


def validate_parent(source, metadata, near_manifest):
    progress, recipe = metadata['progress'], metadata['training_config']
    if progress['step'] != 256 or any(progress.get(k, -1) != 0 for k in (
            'skipped_updates', 'nan_losses', 'nan_gradients', 'infinite_losses', 'infinite_gradients')):
        raise ValueError('Require healthy immutable direct-seven step256')
    config = TaalQwen3Config.from_pretrained(source, local_files_only=True)
    if (config.execution_precision != 'fp32' or config.memory_chunk_size != 8
            or config.working_memory_size != 128 or recipe['training']['trainable_parameters'] != 'taal_only'
            or recipe['data']['batch_size'] != 4 or recipe['training']['gradient_accumulation_steps'] != 1
            or recipe['optimizer']['lr'] != 3e-4 or recipe['training'].get('initial_taal_gate') is not None):
        raise ValueError('Parent differs from frozen FP32/C8/KV128/B4/LR3e-4 recipe')
    if not Path(recipe['training'].get('initialize_from_checkpoint') or '').name.endswith('step1920'):
        raise ValueError('Require direct word-parent lineage, not numeric-warm lineage')
    path = Path(recipe['data'].get('manifest_path') or '__missing__')
    if not path.is_file() or file_sha256(path) != near_manifest['parent_manifest_sha256']:
        raise ValueError('Parent training dataset must exactly match original far source')
    original = json.loads(path.read_text())
    if numeric_digit_width(path.parent, original) != 7 or 'transform' in original:
        raise ValueError('Parent must be trained on original seven-digit assignments')
    return {'parent_step': 256, 'parent_training_manifest_sha256': file_sha256(path),
            'lineage': recipe['training']['initialize_from_checkpoint']}


@app.function(image=image, gpu='A100-40GB', cpu=2, memory=32768, volumes=volumes,
              env={'WANDB_MODE': 'offline'}, secrets=[modal.Secret.from_name('taal-wandb')],
              timeout=4500, retries=0, max_containers=1, single_use_containers=True)
def learn(request, checkpoint, metadata_sha256, dataset, manifest_sha256, device='cuda'):
    run = CloudRun(**request)
    if run.hours != 1.25 or run.attempts != 1:
        raise ValueError('One bounded75-minute allocation required')
    prepare_workspace(run)
    source = initial_checkpoint_source(checkpoint, metadata_sha256, run.name)
    dataset = Path(dataset)
    if file_sha256(dataset / 'manifest.json') != manifest_sha256:
        raise ValueError('Near dataset manifest changed')
    manifest = json.loads((dataset / 'manifest.json').read_text())
    if (manifest.get('digit_width') != 7 or manifest.get('transform', {}).get('version') != 'same-length-just-evicted-v1'
            or set(manifest['files']) != {'train', 'val', 'official', 'far'}):
        raise ValueError('Expected matched seven-digit near/far data')
    for name, entry in manifest['files'].items():
        path = dataset / (name + ('.jsonl' if name in ('train', 'val') else '.json'))
        if file_sha256(path) != entry['sha256']:
            raise ValueError('Near dataset file changed')
    provenance = validate_parent(source, checkpoint_metadata(source), manifest)
    output = Path('output') / run.name
    ensure_manifest(output / 'near-seven-parent.json', {
        'parent_metadata_sha256': metadata_sha256, 'dataset_manifest_sha256': manifest_sha256,
        'provenance': provenance, 'updates': 128, 'fresh_optimizer': True,
        'reservation_usd': 4, 'hard_timeout_seconds': 4500,
        'hypothesis': 'Seven-digit acquisition improves when trained just beyond direct KV visibility.',
        'confounds': 'Fact relocation changes encoding context and retention distance; extra128 updates also matter. A win is not proof of forgetting or a pure distance causal effect.'})
    artifacts.commit()
    return worker.learn.local(request, checkpoint, metadata_sha256, str(dataset), manifest_sha256,
                              initialization='inherited', device=device, acquisition='near-seven')
