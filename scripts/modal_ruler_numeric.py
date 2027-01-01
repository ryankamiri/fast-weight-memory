"""Bounded numeric acquisition followed by held-out RULER generation."""
import json
from pathlib import Path
import shutil
import time

import modal
import torch
from transformers import AutoTokenizer

from architectures.taal.qwen.configuration import TaalQwen3Config
from evaluation.models import load_model
from evaluation.shared.backends import QwenBackend
from evaluation.shared.benchmarks import RulerBenchmark
from evaluation.shared.runner import run as evaluate_examples
from evaluation.storage import atomic_json, ensure_manifest, file_sha256, read_results
from scripts.cloud_training import CloudRun
from scripts.modal_babilong_adaptation import initialize_stage
from scripts.modal_batching_pilots import initial_checkpoint_source, train_until_deadline, TimedAudit
from scripts.modal_training import artifacts, cache, executions, image, prepare_workspace, volumes
from scripts.retrieval_exposure_audit import token_diagnostics
from scripts.varied_retrieval_early_audit import likelihood_summary
from training.checkpoint_storage import checkpoint_metadata, copy_checkpoint
from utils.precision import precision_context

app = modal.App('taal-ruler-numeric-acquisition', include_source=False)


def audit(checkpoint, cohorts, destination, deadline, source_sha256, device,
          generation_conditions=None, likelihood_cohorts=('train16',)):
    started = time.time()
    stop = TimedAudit(deadline)
    benchmark = RulerBenchmark('niah_single_1')
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    metadata = checkpoint_metadata(checkpoint)
    config = TaalQwen3Config.from_pretrained(checkpoint, local_files_only=True)
    model = load_model(str(checkpoint), config, dtype=torch.float32).to(device).eval()
    provenance = {'checkpoint': str(checkpoint), 'tokenizer': str(checkpoint),
        'checkpoint_sha256': metadata['files']['model.safetensors'], 'source_sha256': source_sha256, 'precision': 'fp32'}
    result = {'complete': False, 'conditions': {}, 'likelihood': {}}
    if generation_conditions is None:
        generation_conditions = [
            ('trained', 'train8', 1., 32), ('trained', 'val', 1., 32),
            ('trained', 'official', 1., 128), ('reads-off', 'official', 0., 128)]
    try:
        for mode, name, scale, budget in generation_conditions:
            if stop.stopped():
                break
            examples = [benchmark.prepare(row, tokenizer) for row in cohorts[name]]
            for row, example in zip(cohorts[name], examples):
                if 'prompt_input_ids' in row and list(example.prompt.token_ids) != row['prompt_input_ids']:
                    raise ValueError('Train/eval prompt IDs differ')
            backend = QwenBackend(model, tokenizer, provenance, {'max_new_tokens': budget, 'do_sample': False}, memory_read_scale=scale)
            dest = destination / mode / name
            with precision_context(torch.device(device), 'fp32'):
                scores = evaluate_examples(backend, benchmark, examples, dest,
                    dataset_identity={'split': name, 'protocol': 'official-rendered-template', 'max_new_tokens': budget},
                    seed=42, save_traces=True, should_stop=stop.stopped, generation_batch_size=4)
            predictions = read_results(dest / 'predictions.jsonl', 'example_id')
            result['conditions'][f'{mode}/{name}'] = {'complete': scores is not None,
                'completed': len(predictions), 'planned': len(examples), 'scores': scores}
            atomic_json(destination / 'summary.json', result)
            artifacts.commit()
        for name in likelihood_cohorts:
            if stop.stopped():
                break
            rows = cohorts[name]
            path = destination / 'likelihood' / name
            with precision_context(torch.device(device), 'fp32'):
                complete = token_diagnostics(model, rows, path, 'loss', stop)
            records = read_results(path / 'records.jsonl', 'example_id')
            result['likelihood'][name] = {'complete': complete, 'records': len(records),
                'metrics': likelihood_summary(rows, records) if complete else None}
    finally:
        del model
        if torch.device(device).type == 'cuda':
            torch.cuda.empty_cache()
    result['complete'] = (len(result['conditions']) == len(generation_conditions) and
        all(item['complete'] and item['completed'] == item['planned'] for item in result['conditions'].values()) and
        all(result['likelihood'].get(name, {}).get('complete', False) and
            result['likelihood'][name]['records'] == len(cohorts[name]) for name in likelihood_cohorts))
    result['wall_seconds'] = time.time() - started
    atomic_json(destination / 'summary.json', result)
    return result


@app.function(image=image, gpu='A100-40GB', cpu=2, memory=32768, volumes=volumes,
    env={'WANDB_MODE': 'offline'}, secrets=[modal.Secret.from_name('taal-wandb')],
    timeout=3600, retries=0, single_use_containers=True, max_containers=1)
def learn(request, checkpoint, metadata_sha256, dataset, manifest_sha256, device='cuda', parent_step=1920):
    if parent_step not in (1920,2048):
        raise ValueError('Unplanned parent step')
    target_step = parent_step + 128
    run = CloudRun(**request)
    if run.hours != 1 or run.attempts != 1:
        raise ValueError('One bounded one-hour attempt required')
    if not executions.put('ruler-numeric:' + run.name, modal.current_function_call_id(), skip_if_exists=True):
        raise ValueError('Already attempted')
    started = time.time()
    output = Path('output') / run.name
    summary = {'complete': False, 'automatic_extension': False}
    try:
        prepare_workspace(run)
        parent = initial_checkpoint_source(checkpoint, metadata_sha256, run.name)
        source = Path(dataset)
        if file_sha256(source / 'manifest.json') != manifest_sha256:
            raise ValueError('Dataset manifest differs')
        manifest = json.loads((source / 'manifest.json').read_text())
        if manifest['design_version'] != 'ruler-numeric-counterbalanced-v1':
            raise ValueError('Wrong dataset')
        for name, item in manifest['files'].items():
            suffix = '.jsonl' if name in ['train', 'val'] else '.json'
            if file_sha256(source / (name + suffix)) != item['sha256']:
                raise ValueError('Changed dataset file ' + name)
        output.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, output / 'dataset')
        rows = {s: [json.loads(line) for line in (source / f'{s}.jsonl').read_text().splitlines()] for s in ['train', 'val']}
        cohorts = {'train8': rows['train'][:8], 'train16': rows['train'][:16], 'val': rows['val'],
            'official': json.loads((source / 'official.json').read_text())}
        if len(rows['train']) != 64 or len(rows['val']) != 32 or len(cohorts['official']) != 16:
            raise ValueError('Unexpected cohort sizes')
        recipe, initial = initialize_stage(parent, output / 'dataset', output, run.name, parent_step, target_step, 512, 64)
        ensure_manifest(output / 'request.json', {'run': request, 'checkpoint': str(parent),
            'metadata_sha256': metadata_sha256, 'dataset_manifest_sha256': manifest_sha256,
            'parent_step': parent_step, 'target_step': target_step, 'digit_width': manifest.get('digit_width', 7), 'updates': 128, 'training_rows': 64, 'epochs': 8,
            'training_cutoff_seconds': 2400, 'audit_cutoff_seconds': 3540, 'hard_seconds': 3600,
            'reservation_usd': 4, 'save_traces': True, 'planned_generations': 72, 'planned_likelihoods': 16})
        artifacts.commit()
        if time.time() >= started + 2400:
            summary['stop_reason'] = 'Startup exceeded training cutoff'
            return summary
        summary['training'] = train_until_deadline(recipe, run.name, output, started + 2400, 0,
            initial_checkpoint=initial, probe_policy='end-only')
        final = Path('checkpoints') / run.name / 'final'
        progress = checkpoint_metadata(final)['progress']
        snapshot = final.parent / f'ruler-numeric-step{progress["step"]}'
        copy_checkpoint(final, snapshot, sync_directory='/artifacts', modal_volume='taal-runs')
        before = checkpoint_metadata(parent)['progress']
        bad = any(progress[k] > before[k] for k in ['skipped_updates', 'nan_losses', 'nan_gradients', 'infinite_losses', 'infinite_gradients'])
        summary.update(progress=progress, checkpoint=str(snapshot), new_nonfinite_or_skipped_updates=bad)
        summary['audit'] = audit(snapshot, cohorts, output / f'audit-step{progress["step"]}', started + 3540, run.source_sha256, device)
        summary['complete'] = progress['step'] == target_step and summary['audit']['complete'] and not bad
        return summary
    finally:
        summary['wall_seconds'] = time.time() - started
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(output / 'summary.json', summary)
        artifacts.commit()
        cache.commit()
