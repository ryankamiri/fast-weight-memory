"""Untouched-host references on the exact custom acquisition validation sets."""
from dataclasses import replace
import json
import shutil
from pathlib import Path
import time

import modal
import torch

from evaluation.shared.backends import QwenBackend
from evaluation.shared.benchmarks import BabilongBenchmark, RulerBenchmark
from evaluation.shared.contracts import Prompt, Example
from evaluation.shared.runner import run as evaluate_examples, validate_predictions, digest, rescore
from evaluation.shared.__main__ import source_fingerprint
from evaluation.storage import atomic_json, file_sha256, read_results
from scripts.cloud_training import CloudRun
from scripts.modal_batching_pilots import TimedAudit
from scripts.modal_training import artifacts, cache, executions, image, prepare_workspace, volumes
from scripts.retrieval_parallel_audit import load_baseline
from utils.precision import precision_context

app = modal.App('taal-curriculum-bare-baselines', include_source=False)


def restore_native_results(source, output, datasets, panels):
    source = Path(source)
    if source.is_absolute() or '..' in source.parts or len(source.parts) != 2 or source.parts[0] != 'output' or source == output:
        raise ValueError('Resume requires a separate relative output/run directory')
    prior = json.loads((source / 'request.json').read_text())
    if (set(datasets) != {'ruler-native'} or prior['datasets'] != datasets
            or prior['precision'] != 'fp32 TF32 off' or prior['save_traces'] is not True
            or prior['trainable_parameters'] != 0):
        raise ValueError('Resume dataset or execution settings changed')
    reused = {}
    for mode, window in [('full-attention', 4096), ('sliding-window', 128)]:
        previous = source / mode / 'ruler-native'
        if not previous.exists():
            continue
        manifest = json.loads((previous / 'manifest.json').read_text())
        backend = manifest['backend']
        if (backend.get('source_sha256') != source_fingerprint()
                or backend.get('precision') != 'fp32' or backend.get('attention_window') != window
                or backend.get('trainable_parameters') != 0 or backend.get('fast_weight_layers') != []
                or backend['generation'] != {'max_new_tokens':128, 'do_sample':False}
                or manifest['dataset'] != {'split':'val', 'source_manifest':datasets['ruler-native']['manifest_sha256'], 'max_new_tokens':128}
                or manifest['save_traces'] is not True or manifest['seed'] != 42):
            raise ValueError('Resume baseline source or generation settings changed')
        records = json.loads((previous / 'examples.json').read_text())
        if digest(records) != manifest['examples_sha256'] or len(records) != 128:
            raise ValueError('Resume examples changed')
        examples = []
        for record, row in zip(records, panels['ruler-native'], strict=True):
            example = Example(**{**record, 'prompt':Prompt(**record['prompt'])})
            if (example.example_id != row['example_id'] or list(example.prompt.token_ids) != row['prompt_input_ids']
                    or list(example.references) != row['outputs']):
                raise ValueError('Resume prompts or answers changed')
            examples.append(example)
        predictions = read_results(previous / 'predictions.jsonl', 'example_id')
        validate_predictions(previous, predictions, examples, True, False)
        dest = output / mode / 'ruler-native'
        shutil.copytree(previous, dest)
        scores = rescore(RulerBenchmark('niah_single_1'), examples, dest) if len(predictions) == 128 else None
        reused[mode + '/ruler-native'] = {'complete':len(predictions) == 128, 'completed':len(predictions),
            'planned':128, 'reused':len(predictions), 'new':0, 'scores':scores}
    return reused


@app.function(image=image, gpu='A100-40GB', cpu=2, memory=32768, volumes=volumes,
    timeout=900, retries=0, single_use_containers=True, max_containers=1)
def evaluate(request, datasets, device='cuda', resume_from=None):
    run = CloudRun(**request)
    if run.hours != .25 or run.attempts != 1:
        raise ValueError('One15-minute audit only')
    expected = {'babilong', 'ruler-seven-digit', 'ruler-one-digit', 'ruler-native', 'ruler-limited-known', 'ruler-limited-novel', 'ruler-native-words-evicted32',
                'ruler-limited-words-known', 'ruler-limited-words-novel',
                'ruler-word-recovery-shard0', 'ruler-word-recovery-shard1'}
    if not datasets or set(datasets) - expected:
        raise ValueError('Expected named frozen validation panels')
    if not executions.put('curriculum-baselines:' + run.name, modal.current_function_call_id(), skip_if_exists=True):
        raise ValueError('Already attempted')
    started = time.time()
    stop = TimedAudit(started + 780)
    output = Path('output') / run.name
    planned_generations = sum(256 if name == 'ruler-native' else 128 if name.startswith('ruler-word-recovery-') else 64 for name in datasets)
    summary = {'complete': False, 'conditions': {}, 'planned_generations': planned_generations}
    try:
        prepare_workspace(run)
        panels = {}
        for name, info in datasets.items():
            source = Path(info['path'])
            if file_sha256(source / 'manifest.json') != info['manifest_sha256']:
                raise ValueError('Manifest changed ' + name)
            manifest = json.loads((source / 'manifest.json').read_text())
            if name.startswith('ruler-limited-'):
                if (manifest.get('generator_version') != 'ruler-benchmark-native-v1'
                        or manifest.get('design_version') != ('ruler-native-limited-word-inventory-v1' if '-words-' in name else 'ruler-native-limited-inventory-v1')):
                    raise ValueError('Expected frozen limited-inventory diagnostic manifest')
                cohort_path = source / 'cohorts.json'
                if file_sha256(cohort_path) != manifest['cohorts_sha256']:
                    raise ValueError('Diagnostic cohorts changed')
                cohort = 'known32' if name.endswith('-known') else 'novel32'
                rows = json.loads(cohort_path.read_text())[cohort]
            else:
                if file_sha256(source / 'val.jsonl') != manifest['files']['val']['sha256']:
                    raise ValueError('Validation rows changed ' + name)
                rows = [json.loads(line) for line in (source / 'val.jsonl').read_text().splitlines()]
            if name == 'ruler-native-words-evicted32':
                if (manifest.get('generator_version') != 'ruler-benchmark-native-v1'
                        or manifest.get('design_version') != 'ruler-benchmark-native-words-v1' or len(rows) != 128):
                    raise ValueError('Expected frozen native word128 validation rows')
                rows = [row for row in rows if row['metadata']['verified_gap_tokens'] > 128][:32]
                for row in rows:
                    span = row['metadata']['value_token_span']
                    if not (0 <= span[0] < span[1] <= len(row['prompt_input_ids']) - 128):
                        raise ValueError('Word value is not fully evicted')
            if name.startswith('ruler-word-recovery-'):
                if (manifest.get('generator_version') != 'binding-learnability-v1'
                        or manifest.get('design_version') != 'ruler-word-recovery-v1' or len(rows) != 128):
                    raise ValueError('Expected frozen128 recovery validation rows')
                start = 64 * int(name[-1])
                rows = rows[start:start+64]
            expected_rows = 128 if name == 'ruler-native' else 64 if name.startswith('ruler-word-recovery-') else 32
            if name == 'ruler-native' and (manifest.get('generator_version') != 'ruler-benchmark-native-v1' or manifest.get('design_version') != 'ruler-benchmark-native-v1'):
                raise ValueError('Expected frozen native RULER manifest')
            if len(rows) != expected_rows or len({row['example_id'] for row in rows}) != expected_rows:
                raise ValueError(f'Expected {expected_rows} unique validation IDs')
            panels[name] = rows
            atomic_json(output / 'datasets' / f'{name}.json', rows)
        if resume_from is not None:
            summary['conditions'] = restore_native_results(resume_from, output, datasets, panels)
        reused_counts = {key: condition['completed'] for key, condition in summary['conditions'].items()}
        summary['reused_generations'] = sum(reused_counts.values())
        summary['new_generations'] = 0
        atomic_json(output / 'request.json', {'run': request, 'datasets': datasets, 'resume_from':resume_from,
            'precision': 'fp32 TF32 off', 'save_traces': True, 'trainable_parameters': 0,
            'panel_scope': 'Limited panels modify value inventory; word evicted32 is a fixed validation subset, not a full benchmark score',
            'planned_generations': planned_generations, 'soft_seconds': 780, 'hard_seconds': 900, 'reservation_usd': 1})
        for mode in ['full-attention', 'sliding-window']:
            if all(summary['conditions'].get(mode + '/' + name, {}).get('complete') for name in panels):
                continue
            if stop.stopped():
                break
            model, tokenizer, provenance = load_baseline('u_full' if mode == 'full-attention' else 'u_sw128',
                torch.device(device), output / mode / 'baseline', next(iter(panels.values()))[0], 'fp32')
            try:
                for name, rows in panels.items():
                    if stop.stopped():
                        break
                    benchmark = BabilongBenchmark('qa1') if name == 'babilong' else RulerBenchmark('niah_single_1')
                    examples = ([Example(row['example_id'], Prompt(tuple(row['prompt_input_ids'])), (row['answer'],), row.get('metadata', {}), row.get('group_id')) for row in rows]
                                if name.startswith('ruler-word-recovery-') else [benchmark.prepare(row, tokenizer) for row in rows])
                    if name == 'babilong':
                        examples = [replace(e, prompt=Prompt(tuple(tokenizer.encode(row['prompt'], add_special_tokens=False)), e.prompt.persistent_prefix_length)) for row, e in zip(rows, examples)]
                    if any(list(e.prompt.token_ids) != row['prompt_input_ids'] for row, e in zip(rows, examples)):
                        raise ValueError('Baseline prompt differs from trained evaluation')
                    budget = 128 if name.startswith(('ruler-native', 'ruler-limited-', 'ruler-word-recovery-')) else 64 if name == 'babilong' else 32
                    backend = QwenBackend(model, tokenizer, provenance, {'max_new_tokens': budget, 'do_sample': False})
                    dest = output / mode / name
                    with precision_context(torch.device(device), 'fp32'):
                        scores = evaluate_examples(backend, benchmark, examples, dest,
                            dataset_identity={'split': 'val', 'source_manifest': datasets[name]['manifest_sha256'], 'max_new_tokens': budget},
                            seed=42, save_traces=True, should_stop=stop.stopped, generation_batch_size=4)
                    predictions = read_results(dest / 'predictions.jsonl', 'example_id')
                    reused = reused_counts.get(f'{mode}/{name}', 0)
                    summary['conditions'][f'{mode}/{name}'] = {'complete': scores is not None,
                        'completed': len(predictions), 'planned': len(examples), 'reused':reused, 'new':len(predictions)-reused, 'scores': scores}
                    summary['new_generations'] = sum(c['new'] for c in summary['conditions'].values())
                    atomic_json(output / 'summary.json', summary)
                    artifacts.commit()
            finally:
                del model
                if torch.device(device).type == 'cuda':
                    torch.cuda.empty_cache()
        summary['complete'] = len(summary['conditions']) == 2 * len(panels) and all(x['complete'] and x['completed'] == x['planned'] for x in summary['conditions'].values())
        return summary
    finally:
        summary['wall_seconds'] = time.time() - started
        atomic_json(output / 'summary.json', summary)
        artifacts.commit()
        cache.commit()
