"""One bounded repeated-association pilot, followed by matched development evaluation."""

import json
from pathlib import Path
import shutil
import time

import modal
from transformers import AutoTokenizer

from evaluation.storage import atomic_json, file_sha256
from scripts.modal_batching_pilots import initial_checkpoint_source, train_until_deadline
from scripts.modal_matched_memory import healthy_final
from scripts.modal_ruler_initialization import initialize_arm
from scripts.modal_staged_pressure import audit, begin, finish, prepare_data
from scripts.modal_training import artifacts, image, volumes
from training.checkpoint_storage import checkpoint_metadata, copy_checkpoint

app = modal.App('taal-b16-hard-acquisition-dec03', include_source=False)


def probe_score(directory, rows):
    predictions = [json.loads(line) for line in (directory / 'predictions.jsonl').read_text().splitlines()]
    expected = {r['example_id']: r for r in rows}
    if len(predictions) != len(expected) or {r['example_id'] for r in predictions} != set(expected):
        raise ValueError('Incomplete fixed probe')
    correct = 0
    easy = 0
    for prediction in predictions:
        row = expected[prediction['example_id']]
        matched = prediction['hypothesis'].strip().casefold() == row['answer'].strip().casefold()
        correct += matched
        if row['metadata']['condition'] != 'late512':
            easy += matched
    return {'correct': correct, 'n': len(rows), 'easy_correct': easy}


def should_continue(training_correct):
    return 9 < training_correct < 16


@app.function(image=image, gpu='A100-40GB', cpu=2, memory=32768, volumes=volumes,
              env={'WANDB_MODE': 'offline'}, secrets=[modal.Secret.from_name('taal-wandb')],
              timeout=3600, retries=0, max_containers=1, single_use_containers=True)
def run(request, checkpoint, metadata_sha256, dataset, manifest_sha256, device='cuda'):
    started = time.time()
    run_config, output = begin(request, 'hard-acquisition', 1)
    summary = {'complete': False, 'maximum_updates': 32, 'maximum_gpu_proxy_usd': 3}
    try:
        parent = initial_checkpoint_source(checkpoint, metadata_sha256, run_config.name)
        parent_weights = checkpoint_metadata(parent)['files']['model.safetensors']
        tokenizer = AutoTokenizer.from_pretrained(parent, local_files_only=True)
        rows = prepare_data(dataset, manifest_sha256, output / 'dataset', tokenizer, 'b',
                            metadata_sha256, include_audit=True, train_rows=16)
        recipe, initial = initialize_arm(parent, output / 'dataset', output, run_config.name,
            'inherited', 32, 16, 1152, 8, 16, learning_rate=.0001, probe_every=16,
            include_train_probe=True, selection_metric='val/probe_greedy_accuracy', selection_mode='max',
            include_likelihood_probe=False, retained_steps=(16, 32), train_probe_families=4)
        atomic_json(output / 'request.json', {'request': request, 'checkpoint': checkpoint,
            'metadata_sha256': metadata_sha256, 'dataset_digest': manifest_sha256,
            'parent_train_correct': 9, 'parent_train_n': 16, 'parent_val_correct': 30, 'parent_val_n': 32,
            'selection': 'Highest fixed training exact count; ties by validation count, then earlier step',
            'midpoint': 'Continue only if training improves above9 but is not yet16; otherwise stop',
            'optimizer': 'Fresh Adam at1e-4; complete optimizer/RNG/data state preserved across midpoint',
            'save_traces': True, 'final_evaluation_questions': 128})
        artifacts.commit()
        root = Path('checkpoints') / run_config.name
        candidates = []
        for attempt, step in enumerate((16, 32)):
            outcome = train_until_deadline(recipe, run_config.name, output, started + 2250,
                attempt, initial_checkpoint=initial, stop_after_step=16 if step == 16 else None)
            metadata = healthy_final(root / 'final', step)
            immutable = root / f'step-{step}-immutable'
            copy_checkpoint(root / 'final', immutable, sync_directory='/artifacts', modal_volume='taal-runs')
            scores = {split: probe_score(root / f'probes/step-{step}' / split, rows[split])
                      for split in ('train', 'val')}
            candidate = {'step': step, 'checkpoint': str(immutable),
                         'metadata_sha256': file_sha256(immutable / 'training_metadata.json'),
                         'scores': scores, 'progress': metadata['progress'], 'allocation': outcome}
            candidates.append(candidate)
            summary['candidates'] = candidates
            atomic_json(output / 'training-progress.json', summary)
            artifacts.commit()
            if step == 16 and not should_continue(scores['train']['correct']):
                summary['stop_reason'] = ('training_mastered' if scores['train']['correct'] == 16
                                          else 'no_training_accuracy_gain')
                break
        chosen = max(candidates, key=lambda c: (c['scores']['train']['correct'],
                                                c['scores']['val']['correct'], -c['step']))
        summary.update(training_complete=True, selected_step=chosen['step'],
                       final_step=candidates[-1]['step'], checkpoint=chosen['checkpoint'],
                       metadata_sha256=chosen['metadata_sha256'])
        atomic_json(output / 'training-progress.json', summary)
        artifacts.commit()
        shutil.copytree(root / 'probes', output / 'probes', dirs_exist_ok=True)
        cohorts = {'validation': rows['audit_val']}
        atomic_json(output / 'cohorts.json', cohorts)
        summary['audit'] = audit(Path(chosen['checkpoint']), cohorts, output / 'evaluation',
            started + 3450, run_config.source_sha256, device,
            [('reads-on', 'validation', 1.0, 16)], ())
        if (file_sha256(parent / 'training_metadata.json') != metadata_sha256
                or checkpoint_metadata(parent)['files']['model.safetensors'] != parent_weights):
            raise ValueError('Protected B16 changed')
        summary.update(complete=summary['audit']['complete'], parent_unchanged=True)
        shutil.rmtree(output / 'initial')
        return summary
    finally:
        finish(output, summary, started)
