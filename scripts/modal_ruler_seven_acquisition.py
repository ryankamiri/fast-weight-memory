"""Separate matched seven-digit pilots with explicit numeric-warm-start provenance."""

import json
from pathlib import Path
import time

import modal

from architectures.taal.qwen.configuration import TaalQwen3Config
from evaluation.storage import ensure_manifest, file_sha256
from scripts.cloud_training import CloudRun
from scripts.modal_batching_pilots import initial_checkpoint_source
import scripts.modal_ruler_initialization as initialization_worker
from scripts.modal_training import artifacts, image, prepare_workspace, volumes
from scripts.ruler_numeric_data import numeric_digit_width
from training.checkpoint_storage import checkpoint_metadata

app = modal.App('taal-ruler-seven-digit-acquisition', include_source=False)


def parent_provenance(source, metadata):
    step = metadata['progress']['step']
    if step not in (1920, 256):
        raise ValueError('Seven-digit parent must be word-step1920 or numeric-step256')
    for key in ('skipped_updates', 'nan_losses', 'nan_gradients', 'infinite_losses', 'infinite_gradients'):
        if metadata['progress'].get(key) != 0:
            raise ValueError('Parent has missing or nonzero training-health counter: ' + key)
    config = TaalQwen3Config.from_pretrained(source, local_files_only=True)
    recipe = metadata['training_config']
    if (config.execution_precision != 'fp32' or config.memory_chunk_size != 8
            or config.working_memory_size != 128 or recipe['training']['trainable_parameters'] != 'taal_only'
            or recipe['data']['batch_size'] != 4 or recipe['optimizer']['lr'] != 3e-4
            or recipe['training']['gradient_accumulation_steps'] != 1):
        raise ValueError('Expected matched frozen-Qwen FP32/C8/KV128/B4/GA1/LR3e-4 parent')
    if step == 256 and (recipe['training'].get('initial_taal_gate') is not None
                        or not recipe['training'].get('initialize_from_checkpoint')):
        raise ValueError('Numeric warm start must be the inherited-memory arm, not fresh memory')
    result = {'parent_type': 'word_trained_step1920' if step == 1920 else 'one_digit_trained_step256',
              'parent_step': step, 'source_checkpoint': str(source),
              'additional_one_digit_updates': 0 if step == 1920 else 256,
              'parent_training_manifest_available': False}
    manifest_path = Path(recipe['data'].get('manifest_path') or '__missing_parent_manifest__')
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if step == 256 and (manifest.get('design_version') != 'ruler-numeric-counterbalanced-v1'
                            or manifest.get('digit_width') != 1 or 'transform' in manifest):
            raise ValueError('Numeric warm start was not trained on original one-digit acquisition')
        result.update(parent_training_manifest_available=True,
                      parent_training_manifest_sha256=file_sha256(manifest_path))
    elif step == 256:
        raise ValueError('Numeric warm start requires its saved one-digit dataset manifest')
    return result


@app.function(image=image, gpu='A100-40GB', cpu=2, memory=32768, volumes=volumes,
              env={'WANDB_MODE': 'offline'}, secrets=[modal.Secret.from_name('taal-wandb')],
              timeout=5400, retries=0, max_containers=2, single_use_containers=True)
def learn(request, checkpoint, metadata_sha256, dataset, manifest_sha256, device='cuda'):
    run = CloudRun(**request)
    if run.hours != 1.5 or run.attempts != 1:
        raise ValueError('Seven-digit acquisition permits one 90-minute allocation per arm')
    started = time.time()
    prepare_workspace(run)
    source = initial_checkpoint_source(checkpoint, metadata_sha256, run.name)
    metadata = checkpoint_metadata(source)
    provenance = parent_provenance(source, metadata)
    dataset = Path(dataset)
    if file_sha256(dataset / 'manifest.json') != manifest_sha256:
        raise ValueError('Seven-digit dataset manifest changed')
    manifest = json.loads((dataset / 'manifest.json').read_text())
    if (manifest['design_version'] != 'ruler-numeric-counterbalanced-v1' or numeric_digit_width(dataset, manifest) != 7
            or 'transform' in manifest or set(manifest['files']) != {'train', 'val', 'official'}):
        raise ValueError('Use the frozen original seven-digit dataset, not fresh/near/one-digit data')
    for name, entry in manifest['files'].items():
        suffix = '.jsonl' if name in ('train', 'val') else '.json'
        if file_sha256(dataset / (name + suffix)) != entry['sha256']:
            raise ValueError('Seven-digit dataset file changed: ' + name)
    if tuple(manifest['files'][name]['rows'] for name in ('train', 'val', 'official')) != (64, 32, 16):
        raise ValueError('Expected64 train,32 validation,16 official seven-digit examples')
    output = Path('output') / run.name
    output.mkdir(parents=True, exist_ok=True)
    ensure_manifest(output / 'seven-digit-parent.json', {
        'run': request, 'checkpoint_metadata_sha256': metadata_sha256,
        'dataset_manifest_sha256': manifest_sha256, 'provenance': provenance,
        'initialization': 'inherited', 'acquisition': 'seven',
        'new_optimizer': True, 'new_scheduler': True, 'new_data_cursor': True,
        'adaptation_updates': 256, 'reservation_usd': 5, 'hard_timeout_seconds': 5400,
        'parent_verification_seconds': time.time() - started,
        'confound': 'Both receive256 new seven-digit updates. The numeric-warm arm also received256 prior one-digit updates. A warm-start win does not isolate curriculum from additional compute; compare a direct512-update extension before making that claim.'})
    artifacts.commit()
    # This app owns the two-container hard bound; reuse the tested training/audit body.
    return initialization_worker.learn.local(
        request, checkpoint, metadata_sha256, str(dataset), manifest_sha256,
        initialization='inherited', device=device, acquisition='seven')
