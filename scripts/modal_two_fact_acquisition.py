"""One detached, one-hour B16 two-fact acquisition pilot with dependent audits."""
import copy
import gc
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import modal
import torch
import yaml
from transformers import AutoTokenizer
from evaluation.storage import atomic_json, file_sha256, read_results
from evaluation.models import load_model as load_eval_model
from evaluation.shared.backends import QwenBackend
from evaluation.shared.benchmarks import ControlledBenchmark
from evaluation.shared.runner import run as evaluate_examples
from architectures.taal.qwen.configuration import TaalQwen3Config
from scripts.modal_training import image as base_image, volumes, artifacts, ROOT
from scripts.modal_matched_memory import claim, persist_summary, HEALTH_FIELDS
from scripts.modal_batching_pilots import initial_checkpoint_source, TimedAudit
from scripts.modal_b16_matched_lora import parity
from scripts.modal_ruler_initialization import verify_backbone
from scripts.retrieval_exposure_audit import token_diagnostics
from scripts.varied_retrieval_early_audit import likelihood_summary
from scripts.two_fact_acquisition_data import validate_families
from data.dataloader import create_dataloader
from training.config import load_config
from training.train import load_model, configure_trainable_parameters
from training.optimization import build_optimizer
from training.engine import Progress, build_scheduler
from training.resume import TrainingState
from training.checkpoints import ModelCheckpoints
from training.checkpoint_storage import checkpoint_metadata, resume_checkpoint
from utils.seed import seed_everything
from utils.precision import precision_context

LOCAL = ROOT/'experiment_results/taal/75_b16_two_fact_acquisition_2026-12-10'
image = base_image.add_local_dir(LOCAL/'dataset','/pilot-data')
app = modal.App('taal-b16-two-fact-acquisition-dec10',include_source=False)


def settings_for(metadata, parent, dataset, name):
    s=copy.deepcopy(metadata['training_config'])
    s['loss'].pop('objective',None)
    s['loss']['reduction']='example_mean'
    s['model']['lora_rank']=0
    s['data'].update(dataset_id=str(dataset),manifest_path=str(dataset/'manifest.json'),
        split_files={k:str(dataset/f'{k}.jsonl') for k in ('train','val')},
        seq_len=512,batch_size=4,preserve_order=True)
    s['training'].update(max_steps=128,gradient_accumulation_steps=2,seed=42,
        trainable_parameters='taal_only',initialize_from_checkpoint=str(parent),initial_taal_gate=None,
        max_grad_norm=1.,eval_every_steps=32,eval_at_end=False,save_traces=True,
        early_stop_val_loss=None,early_stop_accuracy_metric=None)
    s['optimizer']['lr']=1e-4
    s['scheduler'].update(warmup_steps=0,schedule_steps=128,final_lr=1e-4)
    s['validation'].update(probe_families=4,train_probe_families=4,include_train_probe=True,
        include_likelihood_probe=False,probe_max_new_tokens=16,memory_read_scales=[1.])
    s['checkpoints'].update(output_dir='checkpoints',save_steps=[2,32,64,128],save_best=False,
        save_final=True,save_training_state=True,selection_metric='val/probe_greedy_accuracy',selection_mode='max')
    s['wandb']['name']=name
    return s


def initialize(recipe, name, output, tokenizer, device):
    config=load_config(recipe)
    seed_everything(42)
    model=load_model(config)
    params=configure_trainable_parameters(model,'taal_only')
    backbone=verify_backbone(model,Path(config.training.initialize_from_checkpoint))
    optimizer=build_optimizer(model,config)
    scheduler=build_scheduler(optimizer,config)
    loader=create_dataloader(config.data,config.data.train,config.loss,True,42)
    assert len(loader.dataset.rows)==32 and not optimizer.state
    batches=iter(loader)
    first,second=next(batches),next(batches)
    assert first['input_ids'].shape[0]==second['input_ids'].shape[0]==4
    model.to(device).eval()
    parity_receipt=parity(model,first['input_ids'][:2,:-2].to(device))
    model.cpu()
    checkpoints=ModelCheckpoints(config,name,TrainingState(optimizer,scheduler,loader),tokenizer)
    # Probe iteration must not consume training rows in the saved initial cursor.
    loader.dataset.set_epoch(0)
    checkpoints.directory=output/'initial'
    checkpoints.save(model,Progress(),'current',reason='B16 copy with fresh Adam and balanced two-fact data')
    result={'backbone':backbone,'parity':parity_receipt,'trainable_parameters':sum(p.numel() for p in params),
            'fresh_optimizer':len(optimizer.state)==0,'starting_step':0}
    atomic_json(output/'initialization.json',result)
    del model,params,optimizer,scheduler,loader,checkpoints
    gc.collect()
    if device=='cuda':torch.cuda.empty_cache()
    return output/'initial/current',result


def train_segment(recipe,name,output,deadline,attempt,initial,stop_step=None):
    source=resume_checkpoint(Path('checkpoints')/name) or initial
    command=[sys.executable,'-m','training.train','--config',str(recipe),'--resume',str(source),
        '--checkpoint-retention','snapshots','--recovery-every-steps','16','--recovery-every-seconds','120',
        '--checkpoint-modal-volume','taal-runs','--checkpoint-sync-dir','/artifacts','--probe-policy','recipe']
    if stop_step is not None:command+=['--stop-after-step',str(stop_step)]
    env=dict(os.environ,CHECKPOINT_RUN_ID=name,WANDB_MODE='offline',WANDB_DIR='/artifacts/wandb',
             FWM_TRAINING_METRICS=str(output/f'training-metrics-{attempt}.jsonl'))
    stopped=False
    with (output/f'training-{attempt}.log').open('w') as log:
        process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env)
        try:
            while process.poll() is None:
                if time.time()>=deadline:
                    stopped=True
                    process.send_signal(signal.SIGTERM)
                    try:process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        process.kill();process.wait()
                    break
                time.sleep(2)
        finally:
            if process.poll() is None:
                process.kill();process.wait()
    result={'returncode':process.returncode,'time_limited':stopped}
    atomic_json(output/f'training-exit-{attempt}.json',result)
    if process.returncode and not stopped:
        raise RuntimeError(f'Training failed. See training-{attempt}.log')
    return result


def strict_scores(predictions, rows):
    expected={r['example_id']:r for r in rows}
    matched={r['example_id']:r['hypothesis'].strip().casefold()==expected[r['example_id']]['answer'].casefold()
             for r in predictions}
    groups={r['group_id'] for r in rows}
    return {'correct':sum(matched.values()),'completed':len(matched),'planned':len(rows),
        'complete_families':sum(all(matched.get(r['example_id'],False) for r in rows if r['group_id']==g) for g in groups),
        'families':len(groups)}


def audit(checkpoint,cohorts,output,deadline,source_digest,device='cuda',likelihood=True):
    stop=TimedAudit(deadline)
    tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    config=TaalQwen3Config.from_pretrained(checkpoint,local_files_only=True)
    model=load_eval_model(str(checkpoint),config,dtype=torch.float32).to(device).eval()
    benchmark=ControlledBenchmark()
    result={'complete':False,'conditions':{},'likelihood':{}}
    try:
        for name,rows in cohorts.items():
            if stop.stopped():break
            backend=QwenBackend(model,tokenizer,{'checkpoint':str(checkpoint),'tokenizer':str(checkpoint),'source_sha256':source_digest,'precision':'fp32'},
                                {'max_new_tokens':16,'do_sample':False})
            destination=output/name
            with precision_context(torch.device(device),'fp32'):
                receipt=evaluate_examples(backend,benchmark,[benchmark.prepare(r,tokenizer) for r in rows],destination,
                    dataset_identity={'split':name,'protocol':'two-fact-counterbalanced-v1'},seed=42,
                    save_traces=True,should_stop=stop.stopped,generation_batch_size=4)
            predictions=read_results(destination/'predictions.jsonl','example_id')
            result['conditions'][name]=strict_scores(predictions.values(),rows)|{'complete':receipt is not None}
            atomic_json(output/'summary.json',result)
            artifacts.commit()
        if likelihood:
            for name in ('train','val'):
                if stop.stopped():break
                destination=output/'likelihood'/name
                with precision_context(torch.device(device),'fp32'):
                    complete=token_diagnostics(model,cohorts[name],destination,'loss',stop)
                records=read_results(destination/'records.jsonl','example_id')
                result['likelihood'][name]={'complete':complete,'rows':len(records),
                    'metrics':likelihood_summary(cohorts[name],records) if complete else None}
        result['complete']=len(result['conditions'])==len(cohorts) and all(
            c['complete'] and c['completed']==c['planned'] for c in result['conditions'].values())
        if likelihood:result['complete']=result['complete'] and all(result['likelihood'].get(n,{}).get('complete') for n in ('train','val'))
        return result
    finally:
        atomic_json(output/'summary.json',result)
        del model
        gc.collect()
        if device=='cuda':torch.cuda.empty_cache()
        artifacts.commit()


@app.function(image=image,gpu='A100-40GB',cpu=2,memory=32768,volumes=volumes,
              env={'WANDB_MODE':'offline'},secrets=[modal.Secret.from_name('taal-wandb')],
              timeout=3600,retries=0,max_containers=1,single_use_containers=True)
def run(request,checkpoint,digest,dataset_digest):
    started=time.time()
    allocation,output=claim(request,'two-fact-acquisition',1)
    summary={'complete':False,'max_gpu_seconds':3600,'max_updates':128,'automatic_extension':False}
    try:
        parent=initial_checkpoint_source(checkpoint,digest,allocation.name)
        parent_metadata=checkpoint_metadata(parent)
        parent_weight_hash=parent_metadata['files']['model.safetensors']
        tokenizer=AutoTokenizer.from_pretrained(parent,local_files_only=True)
        source=Path('/pilot-data')
        if file_sha256(source/'manifest.json')!=dataset_digest:raise ValueError('Pilot dataset changed')
        manifest=json.loads((source/'manifest.json').read_text())
        if manifest['tokenizer_backend']!=json.loads(tokenizer.backend_tokenizer.to_str()) or manifest['special_tokens']!=tokenizer.special_tokens_map:
            raise ValueError('Tokenizer mismatch')
        import shutil
        shutil.copytree(source,output/'dataset')
        cohorts={n:[json.loads(line) for line in (source/f'{n}.jsonl').read_text().splitlines()] for n in ('train','val')}
        for n,rows in cohorts.items():
            if file_sha256(source/f'{n}.jsonl')!=manifest['files'][n]['sha256']:raise ValueError('Split checksum changed')
            validate_families(rows,tokenizer)
        if file_sha256(source/'regression.json')!=manifest['regression_sha256']:raise ValueError('Regression checksum changed')
        cohorts['single-fact-regression']=json.loads((source/'regression.json').read_text())
        recipe=output/'recipe.yaml'
        recipe.write_text(yaml.safe_dump(settings_for(parent_metadata,parent,output/'dataset',allocation.name),sort_keys=False))
        atomic_json(output/'request.json',{'request':request,'parent':checkpoint,'parent_sha256':digest,
            'dataset_sha256':dataset_digest,'training_cutoff':2670,'final_audit_cutoff':3540,
            'smoke_cutoff':300,'selection':'last healthy checkpoint within cap, no test selection','save_traces':True})
        initial,summary['initialization']=initialize(recipe,allocation.name,output,tokenizer,'cuda')
        artifacts.commit()
        if time.time()>started+240:raise TimeoutError('Startup exceeded smoke allowance')
        smoke_started=time.time()
        summary['smoke']=train_segment(recipe,allocation.name,output,started+270,0,initial,2)
        root=Path('checkpoints')/allocation.name
        saved=resume_checkpoint(root)
        progress=checkpoint_metadata(saved)['progress']
        if progress['step']!=2 or any(progress[k] for k in HEALTH_FIELDS):raise ValueError('GPU smoke did not finish two healthy updates')
        summary['smoke']['seconds_per_update_with_startup']=(time.time()-smoke_started)/2
        if time.time()>started+300:raise TimeoutError('Smoke exceeded five minutes')
        summary['baseline']=audit(parent,cohorts,output/'baseline',min(time.time()+180,started+480),allocation.source_sha256,likelihood=False)
        training_deadline=min(started+2670,time.time()+2400)
        summary['timing_forecast']={'remaining_training_seconds':max(0,training_deadline-time.time()),
            'note':'128 is a maximum. Deadline can yield fewer updates. Startup is included in smoke timing.'}
        atomic_json(output/'progress.json',summary)
        artifacts.commit()
        print(json.dumps({'event':'smoke_passed_training_started','run':allocation.name,**summary['timing_forecast']}),flush=True)
        summary['training']=train_segment(recipe,allocation.name,output,training_deadline,1,initial)
        selected=resume_checkpoint(root)
        if selected is None:raise ValueError('No durable checkpoint after training')
        meta=checkpoint_metadata(selected)
        summary.update(checkpoint=str(selected),progress=meta['progress'],metadata_sha256=file_sha256(selected/'training_metadata.json'))
        if any(meta['progress'][k] for k in HEALTH_FIELDS):raise ValueError('Unhealthy training checkpoint')
        atomic_json(output/'progress.json',summary)
        artifacts.commit()
        summary['evaluation']=audit(selected,cohorts,output/'final-evaluation',started+3540,allocation.source_sha256)
        if file_sha256(parent/'model.safetensors')!=parent_weight_hash or file_sha256(parent/'training_metadata.json')!=digest:
            raise ValueError('Protected B16 changed')
        summary.update(complete=bool(summary['evaluation']['complete']),parent_unchanged=True,
                       training_target_reached=meta['progress']['step']==128)
        return summary
    except Exception as error:
        summary['error']=repr(error)
        raise
    finally:
        persist_summary(output,summary,started)
