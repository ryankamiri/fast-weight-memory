"""Conditional C8 capability control. Prepare only; launch requires budget review."""
import copy
import json
from pathlib import Path
import shutil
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
from scripts.modal_batching_pilots import TimedAudit, initial_checkpoint_source, train_until_deadline
from scripts.modal_chunk8_continuation import derive_chunk8_initialization
from scripts.modal_training import artifacts, cache, executions, image, prepare_workspace, volumes
from scripts.varied_retrieval import generation
from scripts.varied_retrieval_early_audit import counterfactual_pairs
from training.checkpoint_storage import checkpoint_metadata
from training.config import load_config

app = modal.App('taal-chunk8-tiny-positive-control', include_source=False)
PARENT_WEIGHTS = '70978059ab7cd09760ed0822cbadd15bf5324f34255bdf1ae9bfef1d6566db7d'
TRAIN_SHA = '1518c07229bcc1ca2d8419071a07f7e7f39ef40e8eab8d8fe502df84989709cf'


def tiny_recipe(metadata, initializer, dataset):
    settings = copy.deepcopy(metadata['training_config'])
    settings['loss'].pop('objective', None)
    if (metadata['progress']['step'] != 16 or settings['model']['memory_chunk_size'] != 1
            or settings['model']['execution_precision'] != 'fp32'
            or not settings['model']['memory_pre_rmsnorm']
            or settings['model']['memory_max_write_grad_norm'] != 1
            or settings['loss'].get('eos_weight', 1) != 1):
        raise ValueError('Expected known C1 EOS1 FP32 RMS clipped step16 parent')
    settings['model']['memory_chunk_size'] = 8
    settings['data'].update(dataset_id=str(dataset), manifest_path=str(dataset / 'manifest.json'),
        split_files={split: str(dataset / f'{split}.jsonl') for split in ('train', 'val')},
        batch_size=4, preserve_order=True)
    for split in ('train', 'val'):
        settings['data'][split].update(start=0, end=None)
    settings['loss'].update(eos_weight=1.0, prompt_weight=0.0, reduction='example_mean')
    settings['optimizer']['lr'] = .0003
    settings['scheduler'].update(warmup_steps=0, schedule_steps=128, final_lr=.0003)
    settings['training'].update(max_steps=128, gradient_accumulation_steps=1,
        initialize_from_checkpoint=str(initializer), initial_taal_gate=None,
        eval_at_end=False, eval_every_steps=128, early_stop_val_loss=None,
        early_stop_accuracy_metric=None, save_traces=True)
    settings['checkpoints'].update(save_training_state=True, save_final=True, save_steps=[])
    settings['wandb']['name'] = 'c8-tiny-four-binding-positive-control'
    return settings


def paired_audit(checkpoint, rows, dataset, output, deadline, source_sha, device='cuda'):
    model = load_model(str(checkpoint), TaalQwen3Config.from_pretrained(checkpoint),
                       dtype=torch.float32).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    provenance = {'checkpoint': str(checkpoint), 'checkpoint_sha256': file_sha256(checkpoint / 'model.safetensors'),
                  'tokenizer': str(checkpoint), 'source_sha256': source_sha, 'precision': 'fp32', 'chunk_size': 8}
    result = {'complete': False, 'generation': {}}
    try:
        for name, scale in (('reads-on', 1.0), ('reads-off', 0.0)):
            path = output / name
            if not generation(model, tokenizer, provenance, rows, path, TimedAudit(deadline),
                              scale, dataset / 'manifest.json', max_new_tokens=16):
                return result
            predictions = read_results(path / 'predictions.jsonl', 'example_id')
            result['generation'][name] = {
                'accuracy': json.loads((path / 'accuracy.json').read_text())['strata']['all'],
                'pairs': counterfactual_pairs(rows, predictions)}
        result['complete'] = True
        on, off = (result['generation'][name] for name in ('reads-on', 'reads-off'))
        result['capability_pass'] = (on['pairs']['both_exact'] == 2
            and on['accuracy']['exact_correct'] == 4 and off['accuracy']['exact_correct'] < 4)
        return result
    finally:
        atomic_json(output / 'summary.json', result)
        del model
        if torch.device(device).type == 'cuda':
            torch.cuda.empty_cache()


@app.function(image=image, gpu='A100-40GB', cpu=2, memory=32768, volumes=volumes,
              secrets=[modal.Secret.from_name('taal-wandb')], timeout=1800, retries=0,
              single_use_containers=True, max_containers=1)
def check_capability(request, checkpoint, metadata_sha256, dataset_source, device='cuda'):
    run = CloudRun(**request)
    if run.hours != .5 or run.attempts != 1:
        raise ValueError('One30-minute allocation only')
    if not executions.put(f'c8-tiny-control:{run.name}', modal.current_function_call_id(), skip_if_exists=True):
        raise ValueError('No duplicate or automatic retry')
    started = time.time()
    prepare_workspace(run)
    parent = initial_checkpoint_source(checkpoint, metadata_sha256, run.name)
    metadata = checkpoint_metadata(parent)
    if metadata['files']['model.safetensors'] != PARENT_WEIGHTS:
        raise ValueError('Parent is not known successful C1 EOS1 checkpoint')
    source = Path(dataset_source)
    if file_sha256(source / 'train.jsonl') != TRAIN_SHA:
        raise ValueError('Must use original four C1 counterbalanced rows byte-for-byte')
    output = Path('output') / run.name
    dataset, initializer = output / 'dataset', output / 'c8-initializer'
    dataset.mkdir(parents=True, exist_ok=True)
    for filename in ('train.jsonl', 'val.jsonl', 'manifest.json'):
        shutil.copy2(source / filename, dataset / filename)
    identity = derive_chunk8_initialization(parent, initializer)
    recipe = output / 'recipe.yaml'
    recipe.write_text(yaml.safe_dump(tiny_recipe(metadata, initializer, dataset), sort_keys=False))
    splits, _ = load_retrieval_splits(load_config(recipe).data)
    rows = splits['train']
    if len(rows) != 4 or len({r['group_id'] for r in rows}) != 2:
        raise ValueError('Expected exactly two original counterfactual pairs')
    ensure_manifest(output / 'request.json', {'run': request, 'initialization': identity,
        'train_sha256': TRAIN_SHA, 'updates_max': 128, 'fresh_optimizer': True,
        'scope': 'C8 capability/recovery only, not generalization', 'save_traces': True,
        'hard_seconds': 1800, 'training_cutoff_seconds': 1400, 'automatic_extension': False})
    summary = {'complete': False, 'trained': False}
    try:
        summary['initial_audit'] = paired_audit(initializer, rows, dataset, output / 'initial-audit',
                                               started + 400, run.source_sha256, device)
        if not summary['initial_audit']['complete']:
            raise RuntimeError('Initial paired audit incomplete; no training')
        if summary['initial_audit']['capability_pass']:
            summary.update(complete=True, stop_reason='C8 conversion already passes; training skipped')
            return summary
        artifacts.commit()
        summary['training'] = train_until_deadline(recipe, run.name, output, started + 1400, 0,
                                                   probe_policy='end-only')
        summary['trained'] = True
        final = Path('checkpoints') / run.name / 'final'
        summary['progress'] = checkpoint_metadata(final)['progress']
        summary['final_audit'] = paired_audit(final, rows, dataset, output / 'final-audit',
                                             started + 1750, run.source_sha256, device)
        summary['complete'] = summary['final_audit']['complete']
        return summary
    finally:
        summary['wall_seconds'] = time.time() - started
        atomic_json(output / 'summary.json', summary)
        artifacts.commit()
        cache.commit()
