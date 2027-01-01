"""One bounded RULER-native acquisition epoch with sealed-test isolation."""

import copy
import json
from pathlib import Path
import shutil
import time

import modal
import torch
import yaml
from transformers import AutoTokenizer

from evaluation.storage import atomic_json, ensure_manifest, file_sha256
from scripts.cloud_training import CloudRun
from scripts.modal_batching_pilots import initial_checkpoint_source, train_until_deadline
from scripts.modal_ruler_initialization import initialize_arm
from scripts.modal_ruler_numeric import audit
from scripts.modal_training import artifacts, cache, executions, image, prepare_workspace, volumes
from training.checkpoint_storage import checkpoint_metadata
from training.config import load_config
from training.resume import recipe_identity

app = modal.App('taal-ruler-native-acquisition', include_source=False)


def prepare_training_data(source, manifest_sha256, destination, tokenizer):
    """Copy only hash-verified train/val; never open the sealed test examples."""
    source = Path(source)
    if file_sha256(source / 'manifest.json') != manifest_sha256:
        raise ValueError('Native dataset manifest changed')
    manifest = json.loads((source / 'manifest.json').read_text())
    if (manifest.get('generator_version') != 'ruler-benchmark-native-v1'
            or manifest.get('design_version') not in ('ruler-benchmark-native-v1', 'ruler-benchmark-native-words-v1')
            or manifest['config']['kv_window'] != 128
            or manifest.get('split_policy', {}).get('allow_shared_keys') is not True):
        raise ValueError('Expected the frozen benchmark-native KV128 dataset')
    if json.loads(tokenizer.backend_tokenizer.to_str()) != manifest['tokenizer_backend']:
        raise ValueError('Native dataset tokenizer differs from checkpoint')
    if tokenizer.special_tokens_map != manifest['special_tokens']:
        raise ValueError('Native dataset special tokens differ from checkpoint')
    rows = {}
    for split, expected_count in (('train', 512), ('val', 128)):
        path = source / (split + '.jsonl')
        if file_sha256(path) != manifest['files'][split]['sha256']:
            raise ValueError('Native dataset file changed: ' + split)
        rows[split] = [json.loads(line) for line in path.read_text().splitlines()]
        if len(rows[split]) != expected_count or manifest['files'][split]['rows'] != expected_count:
            raise ValueError('Native dataset cohort count changed: ' + split)
        for row in rows[split]:
            prompt = tokenizer.encode(row['prompt'], add_special_tokens=False)
            answer = tokenizer.encode(row.get('supervised_answer_text', ' ' + row['answer']), add_special_tokens=False)
            expected = prompt + answer + [tokenizer.eos_token_id]
            if (row['prompt_input_ids'] != prompt or row['input_ids'] != expected
                    or row['labels'] != [-100] * len(prompt) + expected[len(prompt):]
                    or len(prompt) + 128 > 1024 or len(expected) > 1024):
                raise ValueError('Native prompt, answer labels or sequence budget differ')
            if (row['metadata']['family_id'] != row['example_id']
                    or row['group_id'] != row['example_id']):
                raise ValueError('Native probes require independent singleton episodes')
    destination.mkdir(parents=True)
    # Explicit filenames prevent accidental copying or reading of test.jsonl.
    for name in ('manifest.json', 'train.jsonl', 'val.jsonl'):
        shutil.copyfile(source / name, destination / name)
    return rows


def continuation_recipe(parent, output, name, manifest_sha256):
    """Extend only the budget; restore optimizer, scheduler, RNG and data cursor."""
    metadata = checkpoint_metadata(parent)
    progress = metadata['progress']
    if (progress['step'] != 128 or progress['examples_seen'] != 512
            or any(progress[key] for key in ('skipped_updates', 'nan_losses', 'nan_gradients',
                                             'infinite_losses', 'infinite_gradients'))):
        raise ValueError('Continuation requires healthy native step128 / 512-example checkpoint')
    settings = copy.deepcopy(metadata['training_config'])
    settings['loss'].pop('objective', None)
    data = settings['data']
    if file_sha256(Path(data['manifest_path'])) != manifest_sha256:
        raise ValueError('Continuation must retain identical native dataset')
    manifest = json.loads(Path(data['manifest_path']).read_text())
    for split in ('train', 'val'):
        if file_sha256(Path(data['split_files'][split])) != manifest['files'][split]['sha256']:
            raise ValueError('Saved continuation dataset file changed')
    settings['training']['max_steps'] = 256
    settings['wandb']['name'] = name
    recipe = output / 'recipe.yaml'
    recipe.write_text(yaml.safe_dump(settings, sort_keys=False))
    config = load_config(recipe)
    state = torch.load(parent / 'trainer_state.pt', map_location='cpu', weights_only=False)
    if (state['recipe'] != recipe_identity(config) or state['progress'] != progress
            or state['data']['epoch'] != 0 or state['data']['cursor'] != 512
            or not state['optimizer']['state']):
        raise ValueError('Continuation requires intact optimizer, recipe and exhausted first-pass cursor')
    if (config.data.batch_size != 4 or config.data.seq_len != 1024
            or config.training.gradient_accumulation_steps != 1 or config.optimizer.lr != .0003
            or config.model.memory_chunk_size != 8 or config.model.execution_precision != 'fp32'
            or config.model.working_memory_size != 128
            or config.training.trainable_parameters != 'taal_only'):
        raise ValueError('Unexpected native continuation recipe')
    atomic_json(output / 'initialization.json', {
        'initialization': 'resume full state', 'parent': str(parent), 'starting_step': 128,
        'starting_examples': 512, 'target_step': 256, 'target_examples': 1024,
        'optimizer_state_entries': len(state['optimizer']['state']),
        'preserved': ['Adam moments', 'scheduler', 'RNG', 'loader RNG', 'epoch/cursor', 'recipe'],
        'hypothesis': 'A second pass may acquire evicted seven-digit retrieval with more updates.',
        'stop_rule': 'No automatic extension; judge evicted generation against epoch1 and sliding-window baseline, not loss alone.'})
    return recipe, parent


@app.function(image=image, gpu='A100-40GB', cpu=2, memory=32768, volumes=volumes,
              env={'WANDB_MODE': 'offline'}, secrets=[modal.Secret.from_name('taal-wandb')],
              timeout=7200, retries=0, single_use_containers=True, max_containers=1)
def learn(request, checkpoint, metadata_sha256, dataset, manifest_sha256, device='cuda', continuation=False):
    run = CloudRun(**request)
    if run.hours != 2 or run.attempts != 1:
        raise ValueError('Native acquisition permits one bounded two-hour allocation')
    if not executions.put('ruler-native:' + run.name, modal.current_function_call_id(), skip_if_exists=True):
        raise ValueError('Already attempted')
    target_steps = 256 if continuation else 128
    started = time.time()
    output = Path('output') / run.name
    summary = {'complete': False, 'automatic_extension': False, 'sealed_test_opened': False,
               'continuation': continuation, 'target_step': target_steps,
               'target_examples': 1024 if continuation else 512}
    try:
        prepare_workspace(run)
        parent = initial_checkpoint_source(checkpoint, metadata_sha256, run.name)
        tokenizer = AutoTokenizer.from_pretrained(parent, local_files_only=True)
        rows = prepare_training_data(dataset, manifest_sha256, output / 'dataset', tokenizer)
        data_manifest = json.loads((output / 'dataset/manifest.json').read_text())
        design = data_manifest['design_version']
        words = design == 'ruler-benchmark-native-words-v1'
        if words and (continuation or checkpoint_metadata(parent)['progress']['step'] != 256
                      or data_manifest['parent_metadata_sha256'] != metadata_sha256):
            raise ValueError('Word acquisition requires the matched step256 parent and fresh Adam')
        cohorts = {'train8': rows['train'][:8], 'val': rows['val']}
        if words:
            cohorts['evicted32'] = [row for row in rows['val'] if row['metadata']['verified_gap_tokens'] > 128][:32]
            if len(cohorts['evicted32']) != 32:
                raise ValueError('Word audit needs32 verified evicted validation examples')
        atomic_json(output / 'cohorts.json', cohorts)
        ensure_manifest(output / 'request.json', {
            'run': request, 'parent': str(parent), 'parent_metadata_sha256': metadata_sha256,
            'dataset_manifest_sha256': manifest_sha256, 'updates': target_steps, 'additional_updates': 128, 'training_rows': 512,
            'epochs': 2 if continuation else 1, 'initialization': 'resume' if continuation else 'inherited',
            'optimizer': 'preserved Adam' if continuation else 'fresh Adam',
            'probe_steps': [128, 192, 256] if continuation else [64, 128], 'probe_questions_per_split': 16,
            'design_version': design, 'final_generations': 136, 'optional_generations': 32 if words else 0, 'final_likelihoods': 0, 'max_new_tokens': 128,
            'training_cutoff_seconds': 5400, 'audit_cutoff_seconds': 7140,
            'hard_seconds': 7200, 'reservation_usd': 6, 'save_traces': True,
            'sealed_test': 'Never loaded or copied; only manifest aggregate/hash metadata retained',
            'group_metric': 'Singleton episodes; group accuracy is not counterbalanced-family evidence',
            'reads_off': 'Optional matched evicted32 after core audit' if words else 'Separate optional audit, not part of this allocation'})
        if continuation:
            recipe, initial = continuation_recipe(parent, output, run.name, manifest_sha256)
        else:
            recipe, initial = initialize_arm(parent, output / 'dataset', output, run.name, 'inherited',
                                             target_steps=128, expected_rows=512, seq_len=1024,
                                             probe_families=16, probe_max_new_tokens=128)
        summary['initialization_seconds'] = time.time() - started
        artifacts.commit()
        if time.time() >= started + 5400:
            summary['stop_reason'] = 'Initialization exceeded training cutoff'
            return summary
        training_started = time.time()
        summary['training'] = train_until_deadline(recipe, run.name, output, started + 5400, 0,
                                                   initial_checkpoint=initial, probe_policy='recipe')
        summary['training_wall_seconds'] = time.time() - training_started
        final = Path('checkpoints') / run.name / 'final'
        metadata = checkpoint_metadata(final)
        progress = metadata['progress']
        bad = any(progress[key] for key in ('skipped_updates', 'nan_losses', 'nan_gradients',
                                           'infinite_losses', 'infinite_gradients'))
        summary.update(progress=progress, checkpoint=str(final),
                       checkpoint_sha256=metadata['files']['model.safetensors'],
                       new_nonfinite_or_skipped_updates=bad)
        # Training has exited and the valid final checkpoint supersedes the bootstrap copy.
        if (output / 'initial').exists():
            shutil.rmtree(output / 'initial')
        artifacts.commit()
        conditions = [('trained', 'val', 1., 128), ('trained', 'train8', 1., 128)]
        audit_started = time.time()
        summary['audit'] = audit(final, cohorts, output / f'audit-step{progress["step"]}',
                                 started + 7140, run.source_sha256, device, conditions, ())
        if words:
            summary['reads_off_audit'] = {'complete': False, 'conditions': {}, 'stop_reason': 'Audit cutoff reached before optional reads-off'}
            if time.time() < started + 7140:
                summary['reads_off_audit'] = audit(final, cohorts, output / f'reads-off-step{progress["step"]}',
                    started + 7140, run.source_sha256, device, [('reads-off', 'evicted32', 0., 128)], ())
        summary['audit_wall_seconds'] = time.time() - audit_started
        summary['complete'] = progress['step'] == target_steps and summary['audit']['complete'] and not bad
        return summary
    finally:
        summary['wall_seconds'] = time.time() - started
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(output / 'summary.json', summary)
        artifacts.commit()
        cache.commit()
