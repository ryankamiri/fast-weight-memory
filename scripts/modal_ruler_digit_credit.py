"""Ten-minute read-only native-RULER digit-credit diagnostic; no automatic launch."""
import copy
import gc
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
from scripts.retrieval_parallel_audit import load_baseline
from scripts.ruler_digit_credit import inspect_model, select_examples
from training.checkpoint_storage import checkpoint_metadata
from training.config import load_config
from training.train import configure_trainable_parameters, load_initial_checkpoint
from utils.precision import precision_context

app = modal.App('taal-native-digit-credit', include_source=False)


@app.function(image=image, gpu='A100-40GB', cpu=2, memory=32768, volumes=volumes,
              timeout=600, retries=0, max_containers=1, single_use_containers=True)
def inspect(request, checkpoint, metadata_sha256, dataset, manifest_sha256, device='cuda'):
    run = CloudRun(**request)
    if run.hours != .25 or run.attempts != 1:
        raise ValueError('Use the minimum15-minute CloudRun envelope; diagnostic hard cap remains ten minutes')
    if not executions.put('native-digit-credit:' + run.name, modal.current_function_call_id(), skip_if_exists=True):
        raise ValueError('Already attempted')
    started = time.time(); output = Path('output') / run.name
    summary = {'complete': False, 'training_updates': 0, 'hard_timeout_seconds': 600,
               'reservation_usd': 1, 'automatic_extension': False, 'conditions': {}}
    try:
        prepare_workspace(run)
        source = initial_checkpoint_source(checkpoint, metadata_sha256, run.name)
        metadata = checkpoint_metadata(source)
        if metadata['progress']['step'] != 128 or metadata['progress']['examples_seen'] != 512:
            raise ValueError('Expected completed first-epoch native checkpoint')
        dataset = Path(dataset); manifest = json.loads((dataset / 'manifest.json').read_text())
        if file_sha256(dataset / 'manifest.json') != manifest_sha256:
            raise ValueError('Dataset manifest changed')
        rows = {}
        for split, count in [('train', 512), ('val', 128)]:
            path = dataset / (split + '.jsonl')
            if file_sha256(path) != manifest['files'][split]['sha256']:
                raise ValueError('Frozen data changed')
            rows[split] = [json.loads(line) for line in path.read_text().splitlines()]
            if len(rows[split]) != count:
                raise ValueError('Wrong native split size')
        tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
        selected = select_examples(rows['train'], rows['val'], tokenizer)
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(output / 'selected.json', selected)
        atomic_json(output / 'request.json', {'run': request, 'checkpoint': str(source), 'metadata_sha256': metadata_sha256,
            'dataset_manifest_sha256': manifest_sha256, 'condition_order': ['trained', 'full-attention', 'sliding-window'],
            'no_generation': True, 'no_training': True, 'sealed_test_opened': False,
            'format_confound': 'All models forced to space + seven digits + EOS; teacher-forced probabilities are not free-generation accuracy and canonical answer formatting may differ from bare-model outputs.',
            'rarity_limit': 'Token probabilities do not reveal pretraining counts or establish rarity.'})
        settings = copy.deepcopy(metadata['training_config']); settings['loss'].pop('objective', None)
        recipe = output / 'source-recipe.yaml';recipe.write_text(yaml.safe_dump(settings, sort_keys=False));config = load_config(recipe)
        if (config.model.execution_precision != 'fp32' or config.model.working_memory_size != 128
                or config.model.memory_chunk_size != 8 or config.training.trainable_parameters != 'taal_only'):
            raise ValueError('Expected actual FP32/C8/KV128 TaaL native recipe')
        for mode in ('trained', 'full-attention', 'sliding-window'):
            if time.time() >= started + 540:
                break
            trainer_state = None
            if mode == 'trained':
                model = load_initial_checkpoint(config, source).to(device)
                configure_trainable_parameters(model, 'taal_only')
                trainer_state = torch.load(source / 'trainer_state.pt', map_location='cpu', weights_only=False)
            else:
                model, baseline_tokenizer, provenance = load_baseline('u_full' if mode == 'full-attention' else 'u_sw128', torch.device(device), output / mode, parity_row=selected[0]['row'], precision='fp32')
                for item in selected:
                    text = item['row']['prompt']
                    if baseline_tokenizer.encode(text, add_special_tokens=False) != item['row']['prompt_input_ids']:
                        raise ValueError('Baseline tokenizer differs')
            with precision_context(torch.device(device), 'fp32'):
                result = inspect_model(model, tokenizer, selected, config, trainer_state, started + 555)
            summary['conditions'][mode] = result
            atomic_json(output / (mode + '.json'), result)
            artifacts.commit()
            del model, trainer_state
            gc.collect()
            if torch.device(device).type == 'cuda':
                torch.cuda.empty_cache()
        if checkpoint_metadata(source) != metadata or file_sha256(source / 'training_metadata.json') != metadata_sha256:
            raise ValueError('Source checkpoint changed')
        summary['checkpoint_files_preserved'] = True
        summary['complete'] = len(summary['conditions']) == 3 and all(x['complete'] for x in summary['conditions'].values())
        return summary
    finally:
        summary['wall_seconds'] = time.time() - started
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(output / 'summary.json', summary)
        artifacts.commit()
