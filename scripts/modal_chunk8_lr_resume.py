"""Matched optimizer-preserving C8 continuation; prepare locally before deployment.

Deploy only with: modal deploy -m scripts.modal_chunk8_lr_resume
"""
import copy
import json
from pathlib import Path
import shutil
import tempfile
import time

import modal
import torch
from transformers import AutoTokenizer
import yaml

from architectures.taal.qwen.configuration import TaalQwen3Config
from data.retrieval import load_retrieval_splits
from evaluation.models import load_model
from evaluation.storage import atomic_json, ensure_manifest, file_sha256, read_results
from scripts.cloud_training import CloudRun
from scripts.modal_batching_pilots import initial_checkpoint_source, TimedAudit, train_until_deadline
from scripts.modal_chunk8_continuation import audit_stage, likelihood_summary, token_diagnostics
from scripts.modal_training import artifacts, cache, executions, image, prepare_workspace, volumes
from training.checkpoint_storage import checkpoint_metadata, publish_checkpoint
from training.config import load_config
from training.resume import recipe_identity

app = modal.App('taal-chunk8-matched-lr-resume', include_source=False)
LRS = (0.0012, 0.0006)


def fork_resume_checkpoint(parent, destination, lr, max_steps, recipe_path, batch_size=16):
    """Explicit full-state branch; ordinary strict resume validation stays intact."""
    parent, destination, recipe_path = Path(parent), Path(destination), Path(recipe_path)
    metadata = checkpoint_metadata(parent)
    if (batch_size, lr) not in ((16, 0.0012), (16, 0.0006), (4, 0.0003)) or max_steps <= metadata['progress']['step']:
        raise ValueError('Expected a registered LR and a larger update budget')
    original = metadata['training_config']
    if (original['model']['memory_chunk_size'] != 8 or original['data']['batch_size'] != 16
            or original['optimizer']['lr'] != 0.0012
            or original['scheduler']['warmup_steps'] != 0
            or original['scheduler']['final_lr'] != 0.0012):
        raise ValueError('Expected constant-LR C8 B16 parent')
    identity = {'parent': str(parent), 'parent_metadata_sha256': file_sha256(parent / 'training_metadata.json'),
                'parent_weights_sha256': metadata['files']['model.safetensors'],
                'parent_trainer_sha256': metadata['files']['trainer_state.pt'],
                'from_lr': 0.0012, 'to_lr': lr, 'from_batch_size': 16, 'to_batch_size': batch_size, 'starting_step': metadata['progress']['step'],
                'preserved': ['model', 'Adam moments and counters', 'scheduler counters', 'RNG',
                              'loader RNG', 'dataset identity/epoch/cursor', 'progress', 'best metric'],
                'evaluation_policy': 'External audits configured by the launcher; no baseline rerun'}
    settings = copy.deepcopy(original)
    settings["loss"].pop("objective", None)
    settings['data']['batch_size'] = batch_size
    settings['optimizer']['lr'] = lr
    settings['scheduler']['final_lr'] = lr
    settings['training'].update(max_steps=max_steps, eval_at_end=False)
    settings['wandb']['name'] = f'chunk8-resume-lr{lr:g}'
    recipe_path.parent.mkdir(parents=True, exist_ok=True)
    recipe_path.write_text(yaml.safe_dump(settings, sort_keys=False))
    config = load_config(recipe_path)
    state = torch.load(parent / 'trainer_state.pt', map_location='cpu', weights_only=False)
    # Verify the parent's recorded recipe before deriving a new one. The only
    # differences below are explicitly listed; do not accept arbitrary drift.
    expected_parent = copy.deepcopy(recipe_identity(config))
    expected_parent['data']['batch_size'] = original['data']['batch_size']
    expected_parent['optimizer']['lr'] = original['optimizer']['lr']
    expected_parent['scheduler']['final_lr'] = original['scheduler']['final_lr']
    expected_parent['training']['eval_at_end'] = original['training']['eval_at_end']
    if state['schema'] != 'training-resume/v1' or state['recipe'] != expected_parent:
        raise ValueError('Parent metadata and trainer recipe disagree')
    ratio = lr / original['optimizer']['lr']
    state['recipe'] = recipe_identity(config)
    for group in state['optimizer']['param_groups']:
        if group['lr'] != group['initial_lr']:
            raise ValueError('Parent optimizer is not at its constant learning rate')
        group['lr'] *= ratio
        group['initial_lr'] *= ratio
    scheduler = state['scheduler']
    scheduler['base_lrs'] = [value * ratio for value in scheduler['base_lrs']]
    scheduler['_last_lr'] = [value * ratio for value in scheduler['_last_lr']]
    if destination.exists():
        raise FileExistsError('A resume branch is immutable; choose a new destination')
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.lr-resume-', dir=destination.parent))
    try:
        shutil.copytree(parent, temporary, dirs_exist_ok=True)
        torch.save(state, temporary / 'trainer_state.pt')
        metadata['training_config'] = config.to_dict()
        metadata['files']['trainer_state.pt'] = file_sha256(temporary / 'trainer_state.pt')
        metadata['resume_branch'] = identity
        atomic_json(temporary / 'training_metadata.json', metadata)
        checkpoint_metadata(temporary)
        publish_checkpoint(temporary, destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return identity


def midpoint_likelihood(checkpoint, cohorts, output, deadline, device='cuda'):
    model = load_model(str(checkpoint), TaalQwen3Config.from_pretrained(checkpoint),
                       dtype=torch.float32).to(device).eval()
    allocation = TimedAudit(deadline)
    summary = {'complete': False, 'cohorts': {}, 'scope': 'Teacher-forced answer/EOS only; no generation'}
    try:
        for name, rows in cohorts.items():
            path = output / name
            if not token_diagnostics(model, rows, path, 'loss', allocation):
                return summary
            summary['cohorts'][name] = likelihood_summary(rows, read_results(path / 'records.jsonl', 'example_id'))
        summary['complete'] = True
        return summary
    finally:
        atomic_json(output / 'summary.json', summary)
        del model
        if torch.device(device).type == 'cuda':
            torch.cuda.empty_cache()


@app.function(image=image, gpu='A100-40GB', cpu=2, memory=32768, volumes=volumes,
              secrets=[modal.Secret.from_name('taal-wandb')], timeout=3600, retries=0,
              single_use_containers=True, max_containers=2)
def continue_learning(request, checkpoint, metadata_sha256, lr, device="cuda"):
    run = CloudRun(**request)
    if run.hours != 1 or run.attempts != 1 or lr not in LRS:
        raise ValueError('One bounded60-minute registered arm only')
    if not executions.put(f'chunk8-lr-resume:{run.name}', modal.current_function_call_id(), skip_if_exists=True):
        raise ValueError('Already submitted; no duplicate or automatic retry')
    started = time.time()
    prepare_workspace(run)
    parent = initial_checkpoint_source(checkpoint, metadata_sha256, run.name)
    metadata = checkpoint_metadata(parent)
    if metadata['progress']['step'] != 256:
        raise ValueError('Matched branches require the same completed step256')
    output = Path('output') / run.name
    output.mkdir(parents=True, exist_ok=True)
    dataset = Path(metadata['training_config']['data']['manifest_path']).parent
    cohorts = json.loads((dataset / 'audit-cohorts.json').read_text())
    if set(cohorts) != {'seen16', 'val32'} or len(cohorts['seen16']) != 16 or len(cohorts['val32']) != 32:
        raise ValueError('Expected the fixed16seen/32validation audit')
    # Keep training dataset paths and hashes unchanged for exact cursor restore.
    # The existing audit helper locates its manifest beside final-audit.
    (output / 'dataset').symlink_to(dataset.resolve(), target_is_directory=True)
    recipe = output / 'recipe.yaml'
    branch = output / 'resume-step256'
    identity = fork_resume_checkpoint(parent, branch, lr, 320, recipe)
    config = load_config(recipe)
    load_retrieval_splits(config.data)
    ensure_manifest(output / 'request.json', {'run': request, 'branch': identity,
        'planned_additional_updates': 128, 'final_step': 384, 'midpoint_step': 320,
        'fresh_optimizer': False, 'baseline_rerun': False, 'save_traces': True,
        'hard_seconds': 3600, 'automatic_extension': False})
    artifacts.commit()
    summary = {'complete': False, 'branch': identity}
    try:
        first = train_until_deadline(recipe, run.name, output, started + 1200, 0,
                                     initial_checkpoint=branch, probe_policy='end-only')
        final = Path('checkpoints') / run.name / 'final'
        first_meta = checkpoint_metadata(final)
        summary['first_segment'] = first
        summary['midpoint_progress'] = first_meta['progress']
        if first_meta['progress']['step'] != 320:
            raise RuntimeError('Midpoint incomplete; preserve checkpoint and stop')
        summary['midpoint_likelihood'] = midpoint_likelihood(final, cohorts, output / 'midpoint',
                                                            min(started + 1500, time.time() + 300), device)
        if not summary['midpoint_likelihood']['complete']:
            raise RuntimeError('Midpoint likelihood incomplete; stop before extending')
        settings = yaml.safe_load(recipe.read_text())
        settings['training']['max_steps'] = 384
        recipe.write_text(yaml.safe_dump(settings, sort_keys=False))
        second = train_until_deadline(recipe, run.name, output, started + 2700, 1,
                                      initial_checkpoint=final, probe_policy='end-only')
        summary['second_segment'] = second
        summary['progress'] = checkpoint_metadata(final)['progress']
        summary['final_audit'] = audit_stage(final, cohorts, output / 'final-audit', started + 3500,
                                           run.source_sha256, device=device)
        summary['complete'] = summary['progress']['step'] == 384 and summary['final_audit']['complete']
        return summary
    finally:
        summary['wall_seconds'] = time.time() - started
        atomic_json(output / 'summary.json', summary)
        artifacts.commit()
        cache.commit()


@app.function(image=image, cpu=1, memory=4096, volumes={'/artifacts': artifacts},
              timeout=300, retries=0, single_use_containers=True, max_containers=1)
def freeze_parent(expected_source_sha256, artifact_root='/artifacts'):
    from scripts.cloud_training import source_fingerprint
    from scripts.modal_training import ROOT
    from training.checkpoint_storage import copy_checkpoint

    if source_fingerprint(ROOT) != expected_source_sha256:
        raise ValueError('Snapshot source differs from frozen receipt')
    root = Path(artifact_root) / 'checkpoints/chunk8-b16-broad-256updates-20261201'
    original, immutable = root / 'final', root / 'step-256-immutable'
    expected_files = {
        'model.safetensors': '0fd21bb2d5c9b1beaef5e35299afe1e28a5154349f17eca2ca3068b14082c023',
        'trainer_state.pt': 'f67f2fd5a8a08f03bd41685afa75b9b168e7d97a88d228b72b7be746be368a4c',
    }
    metadata = checkpoint_metadata(original)
    if (metadata['progress']['step'] != 256
            or any(metadata['files'][name] != digest for name, digest in expected_files.items())
            or file_sha256(original / 'training_metadata.json') !=
            '33e74725c5b6621632c4a239e1761c8915f983f8890f884b66bf6186e5a37872'):
        raise ValueError('C8 step256 parent differs from verified receipt')
    if not immutable.exists():
        copy_checkpoint(original, immutable, {'snapshot_origin': str(original)},
                        sync_directory=artifact_root, modal_volume='taal-runs')
    saved = checkpoint_metadata(immutable)
    if (saved['progress'] != metadata['progress'] or saved['files'] != metadata['files']
            or saved['training_config'] != metadata['training_config']):
        raise ValueError('Existing immutable parent differs')
    artifacts.commit()
    return {'checkpoint': str(immutable.relative_to(artifact_root)),
            'metadata_sha256': file_sha256(immutable / 'training_metadata.json'),
            'weights_sha256': saved['files']['model.safetensors'],
            'trainer_state_sha256': saved['files']['trainer_state.pt'], 'progress': saved['progress']}
