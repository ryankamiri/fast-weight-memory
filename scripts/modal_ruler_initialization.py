"""Matched numeric acquisition from fresh versus word-trained TaaL weights."""

import copy
import gc
import hashlib
import json
from pathlib import Path
import shutil
import time

import modal
from safetensors import safe_open
import torch
from transformers import AutoTokenizer
import yaml

from data.dataloader import create_dataloader
from evaluation.storage import atomic_json, ensure_manifest, file_sha256
from scripts.cloud_training import CloudRun
from scripts.modal_batching_pilots import initial_checkpoint_source, train_until_deadline
from scripts.modal_ruler_numeric import audit
from scripts.modal_training import artifacts, cache, executions, image, prepare_workspace, volumes
from scripts.ruler_numeric_data import attention_visible_rows, numeric_digit_width
from training.checkpoint_storage import checkpoint_metadata, copy_checkpoint
from training.checkpoints import ModelCheckpoints
from training.config import load_config
from training.engine import Progress, build_scheduler
from training.optimization import build_optimizer
from training.resume import TrainingState
from training.retrieval_validation import trainable_fingerprint
from training.train import configure_trainable_parameters, initialize_taal_gates, load_model
from utils.seed import seed_everything

app = modal.App('taal-ruler-initialization-comparison', include_source=False)


def verify_backbone(model, parent):
    """Prove fresh initialization changes added memory, not pretrained Qwen."""
    state = model.state_dict()
    parent_hash, model_hash = hashlib.sha256(), hashlib.sha256()
    with safe_open(Path(parent) / 'model.safetensors', framework='pt', device='cpu') as saved:
        keys = sorted(name for name in saved.keys() if '.taal.' not in name)
        for name in keys:
            expected, actual = saved.get_tensor(name), state[name].detach().cpu().contiguous()
            if expected.dtype != actual.dtype or expected.shape != actual.shape:
                raise ValueError('Backbone tensor shape/dtype changed: ' + name)
            parent_hash.update(name.encode())
            parent_hash.update(expected.numpy().tobytes())
            model_hash.update(name.encode())
            model_hash.update(actual.numpy().tobytes())
        extra = {name for name in state if '.taal.' not in name} - set(keys)
        if extra and not (extra == {'lm_head.weight'} and model.config.tie_word_embeddings
                          and torch.equal(state['lm_head.weight'], state['model.embed_tokens.weight'])):
            raise ValueError('Unexpected backbone tensors: ' + str(extra))
    if model_hash.digest() != parent_hash.digest():
        raise ValueError('Pretrained backbone differs between initialization arms')
    return {'sha256': model_hash.hexdigest(), 'tensors': len(keys), 'verified_equal': True}


def initialize_arm(parent, dataset, output, name, initialization, target_steps=256,
                   expected_rows=64, seq_len=512, probe_families=2, probe_max_new_tokens=16,
                   learning_rate=0.0003, probe_every=64, include_train_probe=True,
                   selection_metric="val/loss", selection_mode="min",
                   include_likelihood_probe=True, retained_steps=(), train_probe_families=None):
    if initialization not in ('fresh', 'inherited'):
        raise ValueError('Choose fresh or inherited memory weights')
    if target_steps not in (16, 32, 64, 128, 256):
        raise ValueError('Expected a bounded 16, 32, 64, 128 or 256 update pilot')
    if learning_rate not in (0.00003, 0.0001, 0.0003) or probe_every not in (8, 16, 64):
        raise ValueError('Unsupported bounded continuation recipe')
    settings = copy.deepcopy(checkpoint_metadata(parent)['training_config'])
    settings['loss'].pop('objective', None)
    settings['data'].update(dataset_id=str(dataset), manifest_path=str(dataset / 'manifest.json'),
                            split_files={split: str(dataset / f'{split}.jsonl') for split in ('train', 'val')},
                            seq_len=seq_len, preserve_order=True)
    settings['training'].update(max_steps=target_steps, eval_every_steps=probe_every, eval_at_end=False,
                                initialize_from_checkpoint=str(parent) if initialization == 'inherited' else None,
                                initial_taal_gate=None if initialization == 'inherited' else 0.05,
                                early_stop_val_loss=None, early_stop_accuracy_metric=None, save_traces=True)
    settings['optimizer']['lr'] = learning_rate
    settings['scheduler'].update(warmup_steps=0, schedule_steps=256, final_lr=learning_rate)
    settings['validation'].update(probe_families=probe_families, probe_max_new_tokens=probe_max_new_tokens, memory_read_scales=[1.0])
    settings['validation']['include_train_probe'] = include_train_probe
    settings['validation']['include_likelihood_probe'] = include_likelihood_probe
    settings['validation']['train_probe_families'] = train_probe_families
    settings['checkpoints'].update(output_dir='checkpoints', save_steps=list(retained_steps), save_best=True,
                                   save_final=True, save_training_state=True,
                                   selection_metric=selection_metric, selection_mode=selection_mode)
    settings['wandb']['name'] = name
    recipe = output / 'recipe.yaml'
    recipe.write_text(yaml.safe_dump(settings, sort_keys=False))
    config = load_config(recipe)
    if (config.data.batch_size != 4 or config.training.gradient_accumulation_steps != 1
            or config.optimizer.lr != learning_rate or config.model.memory_chunk_size != 8
            or config.model.execution_precision != 'fp32' or config.model.working_memory_size != 128
            or config.training.trainable_parameters != 'taal_only'):
        raise ValueError('Unexpected matched numeric recipe')
    seed_everything(config.training.seed)
    model = load_model(config)
    initialize_taal_gates(model, config.training.initial_taal_gate)
    configure_trainable_parameters(model, 'taal_only')
    backbone = verify_backbone(model, parent)
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    loader = create_dataloader(config.data, config.data.train, config.loss, True, config.training.seed)
    if len(loader.dataset.rows) != expected_rows or optimizer.state:
        raise ValueError(f'Expected {expected_rows} rows and a new optimizer with no inherited moments')
    tokenizer = AutoTokenizer.from_pretrained(parent, local_files_only=True)
    state = TrainingState(optimizer, scheduler, loader)
    checkpoints = ModelCheckpoints(config, name, state, tokenizer)
    checkpoints.directory = output / 'initial'
    checkpoints.save(model, Progress(), 'current', reason='matched initialization, fresh optimizer')
    atomic_json(output / 'initialization.json', {
        'initialization': initialization, 'parent': str(parent), 'backbone': backbone,
        'trainable_sha256': trainable_fingerprint(model), 'optimizer_state_entries': len(optimizer.state),
        'starting_step': 0, 'fresh_effective_gate': config.training.initial_taal_gate,
        'scope': 'Fresh and inherited added-memory weights; both reset Adam, schedule, data cursor and progress.'})
    initial = checkpoints.directory / 'current'
    checkpoint_metadata(initial)
    del model, optimizer, scheduler, loader, state, checkpoints
    gc.collect()
    return recipe, initial


@app.function(image=image, gpu='A100-40GB', cpu=2, memory=32768, volumes=volumes,
              env={'WANDB_MODE': 'offline'}, secrets=[modal.Secret.from_name('taal-wandb')],
              timeout=5400, retries=0, single_use_containers=True, max_containers=2)
def learn(request, checkpoint, metadata_sha256, dataset, manifest_sha256, initialization, device='cuda', acquisition='original'):
    run = CloudRun(**request)
    if acquisition not in ('original', 'near', 'seven', 'near-seven') or (acquisition != 'original' and initialization != 'inherited'):
        raise ValueError('Near and seven-digit acquisition require inherited added-memory weights')
    is_near = acquisition in ('near', 'near-seven')
    expected_hours = 1.25 if acquisition == 'near-seven' else 1 if is_near else 1.5
    if initialization not in ('fresh', 'inherited') or run.hours != expected_hours or run.attempts != 1:
        raise ValueError('Expected one bounded acquisition allocation')
    target_steps = 128 if is_near else 256
    training_seconds = 2700 if acquisition == 'near-seven' else 2100 if is_near else 4200
    audit_seconds = 4440 if acquisition == 'near-seven' else 3540 if is_near else 5340
    if not executions.put('ruler-initialization:' + run.name, modal.current_function_call_id(), skip_if_exists=True):
        raise ValueError('Already attempted')
    started = time.time()
    output = Path('output') / run.name
    summary = {'complete': False, 'automatic_extension': False, 'initialization': initialization,
               'acquisition': acquisition}
    try:
        prepare_workspace(run)
        parent = initial_checkpoint_source(checkpoint, metadata_sha256, run.name)
        source = Path(dataset)
        if file_sha256(source / 'manifest.json') != manifest_sha256:
            raise ValueError('Dataset manifest differs')
        manifest = json.loads((source / 'manifest.json').read_text())
        expected_width = 7 if acquisition in ('seven', 'near-seven') else 1
        if manifest['design_version'] != 'ruler-numeric-counterbalanced-v1' or numeric_digit_width(source, manifest) != expected_width:
            raise ValueError('Numeric dataset differs from the requested acquisition stage')
        for name, item in manifest['files'].items():
            suffix = '.jsonl' if name in ('train', 'val') else '.json'
            if file_sha256(source / (name + suffix)) != item['sha256']:
                raise ValueError('Dataset file changed: ' + name)
        output.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, output / 'dataset')
        rows = {split: [json.loads(line) for line in (source / f'{split}.jsonl').read_text().splitlines()]
                for split in ('train', 'val')}
        tokenizer = AutoTokenizer.from_pretrained(parent, local_files_only=True)
        cohorts = {'train8': rows['train'][:8], 'val8': rows['val'][:8], 'val': rows['val'],
                   'official': json.loads((source / 'official.json').read_text()),
                   'visible': attention_visible_rows(rows['val'][:16], manifest, tokenizer)}
        if is_near:
            cohorts['far'] = json.loads((source / 'far.json').read_text())
            if len(cohorts['far']) != 32 or any(
                    not 128 < row['metadata']['verified_gap_tokens'] <= 192
                    for split in ('train', 'val') for row in rows[split]):
                raise ValueError('Near acquisition requires verified eviction and a full far transfer panel')
        if (len(rows['train']), len(rows['val']), len(cohorts['official'])) != (64, 32, 16):
            raise ValueError('Unexpected cohort sizes')
        atomic_json(output / 'cohorts.json', cohorts)
        ensure_manifest(output / 'request.json', {
            'run': request, 'parent': str(parent), 'parent_metadata_sha256': metadata_sha256,
            'dataset_manifest_sha256': manifest_sha256, 'initialization': initialization,
            'updates': target_steps, 'training_rows': 64, 'epochs': target_steps // 16,
            'optimizer': 'new in all arms', 'acquisition': acquisition,
            'probe_steps': list(range(64, target_steps + 1, 64)),
            'final_generations': 120 if acquisition == 'near-seven' else 136 if is_near else 104, 'final_likelihoods': 16,
            'training_cutoff_seconds': training_seconds, 'audit_cutoff_seconds': audit_seconds,
            'hard_seconds': int(expected_hours * 3600),
            'reservation_usd': 4 if acquisition == 'near-seven' else 3 if is_near else 5, 'save_traces': True,
            'baseline_reuse': 'Untouched full/SW are reusable only on identical original far and official panels. Near/visible read-off is an interference control, not a separate trained baseline; no bare near baseline is claimed.'})
        recipe, initial = initialize_arm(parent, output / 'dataset', output, run.name, initialization, target_steps)
        artifacts.commit()
        if time.time() >= started + training_seconds:
            summary['stop_reason'] = 'Initialization exceeded training cutoff'
            return summary
        summary['training'] = train_until_deadline(recipe, run.name, output, started + training_seconds, 0,
                                                   initial_checkpoint=initial, probe_policy='recipe')
        final = Path('checkpoints') / run.name / 'final'
        progress = checkpoint_metadata(final)['progress']
        snapshot = final.parent / f'numeric-{initialization}-step{progress["step"]}'
        copy_checkpoint(final, snapshot, sync_directory='/artifacts', modal_volume='taal-runs')
        bad = any(progress[key] for key in ('skipped_updates', 'nan_losses', 'nan_gradients',
                                           'infinite_losses', 'infinite_gradients'))
        summary.update(progress=progress, checkpoint=str(snapshot), new_nonfinite_or_skipped_updates=bad)
        conditions = [('trained', 'train8', 1., 32), ('trained', 'val', 1., 32),
                      ('trained', 'visible', 1., 32), ('reads-off', 'visible', 0., 32),
                      ('trained', 'official', 1., 128), ('reads-off', 'official', 0., 128)]
        if is_near:
            conditions = [('trained', 'train8', 1., 32), ('trained', 'val', 1., 32),
                          ('reads-off', 'val', 0., 32), ('trained', 'far', 1., 32),
                          ('trained', 'official', 1., 128), ('reads-off', 'official', 0., 128)]
        if acquisition == 'near-seven':
            conditions = [condition for condition in conditions if condition[:2] != ('reads-off', 'official')]
        summary['audit'] = audit(snapshot, cohorts, output / f'audit-step{progress["step"]}',
                                 started + audit_seconds, run.source_sha256, device, conditions, ('train8', 'val8'))
        summary['complete'] = progress['step'] == target_steps and summary['audit']['complete'] and not bad
        return summary
    finally:
        summary['wall_seconds'] = time.time() - started
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(output / 'summary.json', summary)
        artifacts.commit()
        cache.commit()
