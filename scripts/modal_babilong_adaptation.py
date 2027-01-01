"""Bounded qa1 adaptation with explicit inspected-development and fresh row holdouts."""
import copy
from dataclasses import replace
import json
from pathlib import Path
import shutil
import time

import modal
import torch
import yaml
from transformers import AutoTokenizer

from architectures.taal.qwen.configuration import TaalQwen3Config
from data.dataloader import create_dataloader
from evaluation.models import load_model
from evaluation.shared.backends import QwenBackend
from evaluation.shared.benchmarks import BabilongBenchmark
from evaluation.shared.contracts import Prompt
from evaluation.shared.runner import run as evaluate_examples
from evaluation.storage import atomic_json, ensure_manifest, file_sha256, read_results
from scripts.cloud_training import CloudRun
from scripts.modal_batching_pilots import initial_checkpoint_source, train_until_deadline, TimedAudit
from scripts.modal_training import artifacts, cache, executions, image, prepare_workspace, volumes
from scripts.retrieval_parallel_audit import load_baseline
from training.checkpoint_storage import checkpoint_metadata, copy_checkpoint
from training.config import load_config
from training.resume import recipe_identity
from utils.precision import precision_context

app = modal.App('taal-babilong-qa1-adaptation', include_source=False)


def initialize_stage(parent, dataset, output, name, parent_step=1408, target_step=1472, sequence_limit=1024, training_rows=32):
    metadata = checkpoint_metadata(parent)
    if metadata['progress']['step'] != parent_step:
        raise ValueError(f'Expected immutable step{parent_step}')
    settings = copy.deepcopy(metadata['training_config'])
    settings['loss'].pop('objective', None)
    original_recipe = output/'parent-recipe.yaml'
    original_recipe.write_text(yaml.safe_dump(settings, sort_keys=False))
    parent_state = torch.load(parent/'trainer_state.pt', map_location='cpu', weights_only=False)
    if parent_state['recipe'] != recipe_identity(load_config(original_recipe)):
        raise ValueError('Parent resume recipe differs from metadata')
    settings['data'].update(dataset_id=str(dataset), manifest_path=str(dataset/'manifest.json'),
        split_files={s:str(dataset/f'{s}.jsonl') for s in ['train','val']}, seq_len=sequence_limit, preserve_order=True)
    settings['training'].update(max_steps=target_step, eval_at_end=False)
    settings['wandb']['name'] = name
    recipe = output/'recipe.yaml'; recipe.write_text(yaml.safe_dump(settings, sort_keys=False))
    config = load_config(recipe)
    if (config.data.batch_size != 4 or config.model.memory_chunk_size != 8 or
        config.model.execution_precision != 'fp32' or config.optimizer.lr != .0003 or
        config.model.working_memory_size != 128 or config.training.trainable_parameters != 'taal_only' or
        config.loss.eos_weight != 1 or config.loss.prompt_weight != 0):
        raise ValueError('Unexpected frozen-host C8 B4 FP32 constant recipe')
    loader = create_dataloader(config.data, config.data.train, config.loss, True, config.training.seed)
    if len(loader.dataset.rows) != training_rows:
        raise ValueError(f'Expected{training_rows} training rows')
    initial = output/f'initial-step{parent_step}'
    copy_checkpoint(parent, initial)
    state = torch.load(initial/'trainer_state.pt', map_location='cpu', weights_only=False)
    state['recipe'] = recipe_identity(config)
    state['data'] = loader.dataset.state_dict(); state['loader_rng'] = loader.generator.get_state()
    state['progress']['epoch'] = 0; state['best_metric_value'] = None; state['saved_steps'] = []
    torch.save(state, initial/'trainer_state.pt')
    metadata['progress'] = state['progress']; metadata['training_config'] = config.to_dict()
    metadata['files']['trainer_state.pt'] = file_sha256(initial/'trainer_state.pt')
    atomic_json(initial/'training_metadata.json', metadata)
    checkpoint_metadata(initial)
    return recipe, initial


def audit(checkpoint, cohorts, destination, deadline, source_sha256, device, condition_cohorts=None, likelihood_cohorts=()):
    started = time.time(); stop = TimedAudit(deadline)
    benchmark = BabilongBenchmark('qa1')
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    suffix = tuple(tokenizer.encode('\nAnswer:', add_special_tokens=False))
    examples = {}
    for name, rows in cohorts.items():
        examples[name] = []
        for row in rows:
            example = benchmark.prepare(row, tokenizer)
            official = benchmark.prompts.get_formatted_input(row['input'], row['question'], **benchmark.prompts.DEFAULT_PROMPTS['qa1'])
            canonical = official + '\nAnswer:'
            if canonical != row['prompt']:
                raise ValueError('Canonical adapted prompt text differs')
            example = replace(example, prompt=Prompt(tuple(tokenizer.encode(canonical, add_special_tokens=False)), example.prompt.persistent_prefix_length))
            if list(example.prompt.token_ids) != row['prompt_input_ids']:
                raise ValueError(f'Training and evaluation prompt IDs disagree: {name}/{row["example_id"]}, {len(example.prompt.token_ids)} versus {len(row["prompt_input_ids"])}; first differences {[(i,a,b) for i,(a,b) in enumerate(zip(example.prompt.token_ids,row["prompt_input_ids"])) if a!=b][:4]}')
            examples[name].append(example)
    plan = condition_cohorts or {'trained':['train8','dev','fresh'],'reads-off':['dev'],'full-attention':['dev','fresh'],'sliding-window':['dev','fresh']}
    result = {'complete':False, 'conditions':{}, 'planned_generations':sum(len(cohorts[name]) for names in plan.values() for name in names)}
    metadata = checkpoint_metadata(checkpoint)
    for mode, names in plan.items():
        if stop.stopped(): break
        if mode in ['trained','reads-off']:
            config = TaalQwen3Config.from_pretrained(checkpoint, local_files_only=True)
            model = load_model(str(checkpoint), config, dtype=torch.float32).to(device).eval()
            provenance = {'checkpoint':str(checkpoint),'tokenizer':str(checkpoint),
                'checkpoint_sha256':metadata['files']['model.safetensors'],'source_sha256':source_sha256,'precision':'fp32'}
        else:
            model, active, provenance = load_baseline('u_full' if mode=='full-attention' else 'u_sw128',
                torch.device(device),destination/mode/'baseline',cohorts['dev'][0],'fp32')
            if active.encode('\nAnswer:', add_special_tokens=False) != list(suffix):
                raise ValueError('Baseline tokenizer differs')
        try:
            backend = QwenBackend(model, tokenizer, provenance, {'max_new_tokens':64,'do_sample':False},
                                  memory_read_scale=0.0 if mode=='reads-off' else 1.0)
            for name in names:
                if stop.stopped():break
                dest = destination/mode/name
                with precision_context(torch.device(device), 'fp32'):
                    precision = {'matmul_tf32':torch.backends.cuda.matmul.allow_tf32,
                        'cudnn_tf32':torch.backends.cudnn.allow_tf32,'matmul_precision':torch.get_float32_matmul_precision(),
                        'autocast':torch.is_autocast_enabled(torch.device(device).type)}
                    atomic_json(dest/'execution-precision.json',precision)
                    scores = evaluate_examples(backend, benchmark, examples[name], dest,
                        dataset_identity={'split':name,'protocol':'official-completion-plus-Answer-cue-canonical-tokenization-v2'},
                        seed=42,save_traces=True,should_stop=stop.stopped,generation_batch_size=4)
                predictions = read_results(dest/'predictions.jsonl','example_id')
                strata = {}
                row_by_id = {row['example_id']:row for row in cohorts[name]}
                for beyond in [False,True]:
                    selected = [e for e in examples[name] if row_by_id[e.example_id]['metadata']['beyond_kv128']==beyond and e.example_id in predictions]
                    strata['beyond_kv128' if beyond else 'inside_kv128'] = {'total':len(selected),'official_correct':sum(benchmark.score(e,predictions[e.example_id]['hypothesis'])['official_accuracy'] for e in selected)}
                result['conditions'][f'{mode}/{name}'] = {'complete':scores is not None,'completed':len(predictions),'scores':scores,'evidence_strata':strata}
                atomic_json(destination/'summary.json', result);artifacts.commit()
            if mode=='trained' and likelihood_cohorts:
                from scripts.varied_retrieval_early_audit import likelihood_summary
                from scripts.retrieval_exposure_audit import token_diagnostics
                result['likelihood'] = {}
                for name in likelihood_cohorts:
                    if stop.stopped(): break
                    path=destination/'likelihood'/name
                    complete=token_diagnostics(model,cohorts[name],path,'loss',stop)
                    records=read_results(path/'records.jsonl','example_id')
                    result['likelihood'][name]={'complete':complete,'records':len(records),'metrics':likelihood_summary(cohorts[name],records) if complete else None}
        finally:
            del model
            if torch.device(device).type=='cuda':torch.cuda.empty_cache()
    result['complete'] = len(result['conditions'])==sum(len(names) for names in plan.values()) and all(x['complete'] and x['completed']==len(cohorts[k.split('/')[1]]) for k,x in result['conditions'].items())
    if likelihood_cohorts:
        result['complete'] = result['complete'] and len(result.get('likelihood',{}))==len(likelihood_cohorts) and all(x['complete'] for x in result.get('likelihood',{}).values())
    result['wall_seconds'] = time.time()-started
    atomic_json(destination/'summary.json',result)
    return result


@app.function(image=image,gpu='A100-40GB',cpu=2,memory=32768,volumes=volumes,
              env={'WANDB_MODE':'offline'},secrets=[modal.Secret.from_name('taal-wandb')],
              timeout=4500,retries=0,single_use_containers=True,max_containers=1)
def learn(request,checkpoint,metadata_sha256,dataset,manifest_sha256,device='cuda'):
    run = CloudRun(**request)
    if run.hours != 1.25 or run.attempts != 1:raise ValueError('One75-minute allocation only')
    if not executions.put('babilong-adaptation:'+run.name,modal.current_function_call_id(),skip_if_exists=True):raise ValueError('Already attempted')
    started=time.time();output=Path('output')/run.name;summary={'complete':False,'automatic_extension':False}
    try:
        prepare_workspace(run);parent=initial_checkpoint_source(checkpoint,metadata_sha256,run.name)
        source=Path(dataset)
        if file_sha256(source/'manifest.json') != manifest_sha256:raise ValueError('Dataset receipt differs')
        manifest=json.loads((source/'manifest.json').read_text())
        if manifest['design_version'] != 'babilong-qa1-adaptation-v2':raise ValueError('Wrong dataset')
        for name, count in [('train',32),('val',16),('cohorts',32)]:
            path=source/(name+('.json' if name=='cohorts' else '.jsonl'))
            if manifest['files'][name] != {'rows':count,'sha256':file_sha256(path)}:
                raise ValueError('Dataset contents differ: '+name)
        output.mkdir(parents=True,exist_ok=True);shutil.copytree(source,output/'dataset')
        cohorts=json.loads((output/'dataset/cohorts.json').read_text())
        if set(cohorts)!={'dev','fresh'} or any(len(rows)!=16 for rows in cohorts.values()):raise ValueError('Expected16dev+16fresh')
        cohorts['train8']=[json.loads(line) for line in (output/'dataset/train.jsonl').read_text().splitlines()][:8]
        recipe,initial=initialize_stage(parent,output/'dataset',output,run.name)
        ensure_manifest(output/'request.json',{'run':request,'checkpoint':str(parent),'metadata_sha256':metadata_sha256,
            'dataset_manifest_sha256':manifest_sha256,'target_step':1472,'training_rows':32,'additional_updates':64,
            'training_cutoff_seconds':3000,'audit_cutoff_seconds':4440,'hard_seconds':4500,'reservation_usd':4.5,
            'save_traces':True,'baseline_scope':'Prior1408 first4dev0 used separate suffix-token concatenation; v2 retokenizes complete text. Not an exact initial baseline; fresh matched bare baselines measured here',
            'optimizer_policy':'PreserveAdam/scheduler/modelRNG; explicitdataset/loaderRNG/cursorreset'})
        artifacts.commit()
        if time.time() >= started+3000:
            summary['stop_reason']='Startup exceeded training cutoff'
            return summary
        training=train_until_deadline(recipe,run.name,output,started+3000,0,initial_checkpoint=initial,probe_policy='end-only')
        final=Path('checkpoints')/run.name/'final';progress=checkpoint_metadata(final)['progress']
        snapshot=final.parent/f'babilong-step{progress["step"]}'
        copy_checkpoint(final,snapshot,sync_directory='/artifacts',modal_volume='taal-runs')
        before=checkpoint_metadata(parent)['progress'];bad=any(progress[k]>before[k] for k in ['skipped_updates','nan_losses','nan_gradients','infinite_losses','infinite_gradients'])
        summary.update(training=training,progress=progress,checkpoint=str(snapshot),new_nonfinite_or_skipped_updates=bad)
        summary['audit']=audit(snapshot,cohorts,output/f'audit-step{progress["step"]}',started+4440,run.source_sha256,device)
        summary['complete']=progress['step']==1472 and summary['audit']['complete'] and not bad
        return summary
    finally:
        summary['wall_seconds']=time.time()-started;output.mkdir(parents=True,exist_ok=True);atomic_json(output/'summary.json',summary);artifacts.commit();cache.commit()
