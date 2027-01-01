"""One gentle continuation, gated at eight updates by generated retrieval."""

import json
import shutil
import time
from pathlib import Path

import modal
from transformers import AutoTokenizer

from evaluation.storage import atomic_json, file_sha256
from scripts.modal_batching_pilots import initial_checkpoint_source, train_until_deadline
from scripts.modal_matched_memory import healthy_final
from scripts.modal_ruler_initialization import initialize_arm
from scripts.modal_staged_pressure import begin, finish, prepare_data
from scripts.modal_training import artifacts, image, volumes
from training.checkpoint_storage import checkpoint_metadata, copy_checkpoint

app = modal.App('taal-targeted-refinement-dec03', include_source=False)


def midpoint_decision(predictions, rows, baseline):
    source = {r['example_id']: r for r in rows}
    if len(predictions) != len(source) or {r['example_id'] for r in predictions} != set(source):
        raise ValueError('Midpoint requires every fixed development question')
    counts = {'correct': 0, 'hard_correct': 0, 'easy_correct': 0}
    for prediction in predictions:
        row = source[prediction['example_id']]
        correct = prediction['hypothesis'].strip().casefold() == row['answer'].strip().casefold()
        counts['correct'] += correct
        counts['hard_correct' if row['metadata']['condition'] == 'late512' else 'easy_correct'] += correct
    counts['continue'] = (counts['correct'] > baseline['correct']
                          and counts['hard_correct'] > baseline['hard_correct']
                          and counts['easy_correct'] >= baseline['easy_correct'])
    return counts


@app.function(image=image, gpu='A100-40GB', cpu=2, memory=32768, volumes=volumes,
              env={'WANDB_MODE': 'offline'}, secrets=[modal.Secret.from_name('taal-wandb')],
              timeout=3600, retries=0, max_containers=1, single_use_containers=True)
def learn(request, checkpoint, metadata_sha256, dataset, manifest_sha256, baseline, device='cuda'):
    started = time.time()
    run, output = begin(request, 'targeted-train', 1)
    summary = {'complete': False, 'maximum_updates': 16, 'automatic_extension': False}
    try:
        parent = initial_checkpoint_source(checkpoint, metadata_sha256, run.name)
        parent_weights = checkpoint_metadata(parent)['files']['model.safetensors']
        tokenizer = AutoTokenizer.from_pretrained(parent, local_files_only=True)
        rows = prepare_data(dataset, manifest_sha256, output / 'dataset', tokenizer, 'b', metadata_sha256)
        recipe, initial = initialize_arm(parent, output / 'dataset', output, run.name,
            'inherited', 16, 128, 1152, 8, 16, learning_rate=.00003, probe_every=8,
            include_train_probe=False, selection_metric='val/probe_greedy_accuracy',
            selection_mode='max', include_likelihood_probe=False, retained_steps=(8, 16))
        atomic_json(output / 'request.json', {'request': request, 'checkpoint': checkpoint,
            'metadata_sha256': metadata_sha256, 'dataset_digest': manifest_sha256,
            'baseline': baseline, 'gate': 'strict hard and total improvement; no net easy regression',
            'save_traces': True, 'optimizer': 'fresh Adam initially; full-state resume across midpoint'})
        artifacts.commit()
        summary['first_segment'] = train_until_deadline(recipe, run.name, output,
            started + 3450, 0, initial_checkpoint=initial, stop_after_step=8)
        root = Path('checkpoints') / run.name
        healthy_final(root / 'final', 8)
        mid = root / 'step-8-immutable'
        copy_checkpoint(root / 'final', mid, sync_directory='/artifacts', modal_volume='taal-runs')
        path = root / 'probes/step-8/val/predictions.jsonl'
        predictions = [json.loads(line) for line in path.read_text().splitlines()]
        decision = midpoint_decision(predictions, rows['val'], baseline)
        summary['midpoint'] = decision
        atomic_json(output / 'midpoint-decision.json', decision)
        artifacts.commit()
        final_step = 8
        if decision['continue']:
            summary['second_segment'] = train_until_deadline(recipe, run.name, output,
                started + 3450, 1, initial_checkpoint=mid)
            final_step = 16
            healthy_final(root / 'final', final_step)
        chosen = root / 'best'
        step = checkpoint_metadata(chosen)['progress']['step']
        selected = root / f'selected-step-{step}-immutable'
        copy_checkpoint(chosen, selected, sync_directory='/artifacts', modal_volume='taal-runs')
        if (file_sha256(parent / 'training_metadata.json') != metadata_sha256
                or checkpoint_metadata(parent)['files']['model.safetensors'] != parent_weights):
            raise ValueError('Protected parent changed')
        summary.update(complete=True, stopped_for_no_gain=not decision['continue'],
            final_step=final_step, selected_step=step, checkpoint=str(selected),
            metadata_sha256=file_sha256(selected / 'training_metadata.json'), parent_unchanged=True,
            progress=checkpoint_metadata(root / 'final')['progress'])
        shutil.copytree(root / 'probes', output / 'probes', dirs_exist_ok=True)
        shutil.rmtree(output / 'initial')
        return summary
    finally:
        finish(output, summary, started)
