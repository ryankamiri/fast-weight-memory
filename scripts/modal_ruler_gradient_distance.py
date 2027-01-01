"""Bounded read-only CUDA diagnostic; importing/deploying does not launch a job."""

import copy
import json
from pathlib import Path
import time

import modal
import torch
from transformers import AutoTokenizer
import yaml

from evaluation.storage import atomic_json, file_sha256
from scripts.cloud_training import CloudRun
from scripts.modal_batching_pilots import initial_checkpoint_source
from scripts.modal_training import artifacts, executions, image, prepare_workspace, volumes
from scripts.ruler_gradient_distance import diagnose, distance_rows
from training.checkpoint_storage import checkpoint_metadata
from training.config import load_config
from training.train import configure_trainable_parameters, load_initial_checkpoint

app = modal.App('taal-ruler-gradient-distance', include_source=False)


@app.function(image=image, gpu='A100-40GB', cpu=2, memory=32768, volumes=volumes,
              timeout=1200, retries=0, max_containers=1, single_use_containers=True)
def inspect(request, checkpoint, metadata_sha256, dataset, manifest_sha256, device='cuda'):
    run = CloudRun(**request)
    if run.hours != 1 / 3 or run.attempts != 1:
        raise ValueError('This diagnostic permits one 20-minute allocation')
    if not executions.put('ruler-gradient-distance:' + run.name, modal.current_function_call_id(), skip_if_exists=True):
        raise ValueError('Already attempted')
    started = time.time()
    output = Path('output') / run.name
    summary = {'complete': False, 'hard_timeout_seconds': 1200, 'reservation_usd': 2,
               'automatic_extension': False, 'training_updates': 0}
    try:
        prepare_workspace(run)
        source = initial_checkpoint_source(checkpoint, metadata_sha256, run.name)
        metadata = checkpoint_metadata(source)
        if metadata['progress']['step'] != 1920:
            raise ValueError('Use the immutable word-trained step1920 parent')
        dataset = Path(dataset)
        if file_sha256(dataset / 'manifest.json') != manifest_sha256:
            raise ValueError('Dataset manifest changed')
        manifest = json.loads((dataset / 'manifest.json').read_text())
        if (manifest['design_version'] != 'ruler-numeric-counterbalanced-v1'
                or manifest['digit_width'] != 1
                or file_sha256(dataset / 'train.jsonl') != manifest['files']['train']['sha256']):
            raise ValueError('Expected the frozen one-digit acquisition dataset')
        rows = [json.loads(line) for line in (dataset / 'train.jsonl').read_text().splitlines()][:4]
        tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
        conditions = distance_rows(rows, manifest, tokenizer)
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(output / 'request.json', {
            'run': request, 'checkpoint': str(source), 'metadata_sha256': metadata_sha256,
            'dataset_manifest_sha256': manifest_sha256, 'example_ids': [row['example_id'] for row in rows],
            'conditioning': ['visible', 'just_evicted', 'far_evicted'],
            'hard_timeout_seconds': 1200, 'reservation_usd': 2,
            'no_training': True, 'no_generation': True, 'no_checkpoint_write': True})
        atomic_json(output / 'conditions.json', conditions)
        settings = copy.deepcopy(metadata['training_config'])
        settings['loss'].pop('objective', None)
        recipe = output / 'source-recipe.yaml'
        recipe.write_text(yaml.safe_dump(settings, sort_keys=False))
        config = load_config(recipe)
        if (config.model.execution_precision != 'fp32' or config.model.working_memory_size != 128
                or config.model.memory_chunk_size != 8 or config.training.trainable_parameters != 'taal_only'):
            raise ValueError('Expected FP32/C8/KV128 with frozen Qwen')
        model = load_initial_checkpoint(config, source).to(device)
        configure_trainable_parameters(model, 'taal_only')
        trainer_state = torch.load(source / 'trainer_state.pt', map_location='cpu', weights_only=False)
        artifacts.commit()
        summary['diagnostic'] = diagnose(model, tokenizer, config, trainer_state, conditions,
                                         output / 'diagnostic', deadline=started + 1140)
        # Revalidate every source file after the simulated optimizer steps.
        after = checkpoint_metadata(source)
        if after != metadata or file_sha256(source / 'training_metadata.json') != metadata_sha256:
            raise ValueError('Source checkpoint changed')
        summary['checkpoint_files_preserved'] = True
        summary['complete'] = summary['diagnostic']['complete']
        return summary
    finally:
        summary['wall_seconds'] = time.time() - started
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(output / 'summary.json', summary)
        artifacts.commit()
