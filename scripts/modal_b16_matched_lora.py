"""Matched B16 continuations with and without zero-initialized LoRA."""
import copy
import gc
import json
import time
from pathlib import Path
import modal
import torch
import yaml
from safetensors import safe_open
from transformers import AutoTokenizer
from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from evaluation.storage import atomic_json, file_sha256
from scripts.modal_training import image, volumes, artifacts
from scripts.modal_matched_memory import claim, checked_manifest, prepare_training_data, persist_summary, HEALTH_FIELDS, run_evaluation
from scripts.modal_batching_pilots import initial_checkpoint_source, train_until_deadline
from training.checkpoint_storage import checkpoint_metadata, copy_checkpoint
from training.config import load_config
from training.train import load_model, configure_trainable_parameters
from utils.seed import seed_everything

app=modal.App('taal-b16-matched-lora-dec07',include_source=False)
ARMS=('taal-only','plus-lora')


def settings_for(parent,dataset,name,arm,smoke=False):
    if arm not in ARMS:raise ValueError(arm)
    s=copy.deepcopy(checkpoint_metadata(parent)['training_config'])
    s['loss'].pop('objective',None)
    s['model'].update(lora_rank=8 if arm=='plus-lora' else 0,lora_alpha=16.)
    s['data'].update(dataset_id=str(dataset),manifest_path=str(dataset/'manifest.json'),
        split_files={k:str(dataset/f'{k}.jsonl') for k in ('train','val')},seq_len=1152,preserve_order=True,batch_size=4)
    steps=2 if smoke else 32
    s['training'].update(max_steps=steps,initialize_from_checkpoint=str(parent),initial_taal_gate=None,
        gradient_accumulation_steps=1,trainable_parameters='taal_lora' if arm=='plus-lora' else 'taal_only',
        early_stop_val_loss=None,early_stop_accuracy_metric=None,eval_every_steps=32,eval_at_end=not smoke,save_traces=True,seed=42)
    s['optimizer'].update(lr=1e-5,lora_lr_multiplier=1.)
    s['scheduler'].update(warmup_steps=0,schedule_steps=steps,final_lr=1e-5)
    s['validation'].update(probe_families=8,include_train_probe=True,probe_max_new_tokens=16,memory_read_scales=[1.])
    s['checkpoints'].update(output_dir='checkpoints',save_steps=[],save_best=True,save_final=True,save_training_state=True,
        selection_metric='val/probe_greedy_accuracy',selection_mode='max')
    s['wandb']['name']=name
    return s


def parity(model,ids):
    model.eval()
    with torch.inference_mode():
        full=model(ids).logits
        prefill=model.prefill(ids,execution_block_size=128).logits
        torch.testing.assert_close(full[:,-1],prefill[:,-1],atol=.015,rtol=.003)
        state=None
        parts=[]
        for i in range(min(24,ids.shape[1])):
            out=model(ids[:,i:i+1],state=state,use_cache=True)
            state=out.state
            parts.append(out.logits)
        cached=torch.cat(parts,1)
        torch.testing.assert_close(full[:,:cached.shape[1]],cached,atol=.015,rtol=.003)
        if not torch.equal(full[:,-1].argmax(-1),prefill[:,-1].argmax(-1)):
            raise ValueError('Full prompt prefill answer argmax mismatch')
        return {'prompt_tokens':ids.shape[1],'full_prefill_max_delta':float((full[:,-1]-prefill[:,-1]).abs().max()),
            'full_prefill_answer_argmax_equal':True,'cached24_max_delta':float((full[:,:cached.shape[1]]-cached).abs().max())}


def learning(request,checkpoint,digest,dataset,manifest_digest,arm,smoke=False):
    started=time.time()
    hours=.25 if smoke else .5
    allocation,output=claim(request,'b16-matched-smoke' if smoke else 'b16-matched-train',hours)
    summary={'complete':False,'arm':arm,'smoke':smoke}
    try:
        parent=initial_checkpoint_source(checkpoint,digest,allocation.name)
        original=checkpoint_metadata(parent)
        tokenizer=AutoTokenizer.from_pretrained(parent,local_files_only=True)
        manifest=checked_manifest(dataset,manifest_digest,tokenizer)
        rows=prepare_training_data(dataset,manifest,output)
        recipe=output/'recipe.yaml'
        recipe.write_text(yaml.safe_dump(settings_for(parent,output/'dataset',allocation.name,arm,smoke),sort_keys=False))
        config=load_config(recipe)
        seed_everything(42)
        model=load_model(config)
        params=configure_trainable_parameters(model,config.training.trainable_parameters)
        state=model.state_dict()
        with safe_open(parent/'model.safetensors',framework='pt',device='cpu') as saved:
            for key in saved.keys():
                if not torch.equal(state[key],saved.get_tensor(key)):raise ValueError('Parent weight changed: '+key)
        summary['all_parent_tensors_identical']=True
        summary['trainable_parameters']=sum(p.numel() for p in params)
        del state,params
        if smoke:
            model.cuda().eval()
            ids=torch.tensor([rows['train'][0]['prompt_input_ids']],device='cuda')
            summary['initial_parity']=parity(model,ids)
            with torch.inference_mode():reference=model(ids).logits.cpu()
            del model
            gc.collect();torch.cuda.empty_cache()
            baseline=TaalQwen3ForCausalLM.from_pretrained(parent,dtype=torch.float32,attn_implementation='sdpa').cuda().eval()
            with torch.inference_mode():actual=baseline(ids).logits.cpu()
            torch.testing.assert_close(actual,reference,atol=0,rtol=0)
            summary['initial_b16_logits_exact']=True
            del baseline,actual,reference,ids
        else:del model
        gc.collect();torch.cuda.empty_cache();artifacts.commit()
        cap=900 if smoke else 1800
        summary['training']=train_until_deadline(recipe,allocation.name,output,started+cap-120,0,probe_policy='recipe')
        final=Path('checkpoints')/allocation.name/'final'
        metadata=checkpoint_metadata(final)
        expected=2 if smoke else 32
        if metadata['progress']['step']!=expected or any(metadata['progress'][k] for k in HEALTH_FIELDS):
            raise ValueError('Incomplete or unhealthy matched training')
        trained=TaalQwen3ForCausalLM.from_pretrained(final,dtype=torch.float32,attn_implementation='sdpa').cuda().eval()
        summary['final_parity']=parity(trained,torch.tensor([rows['train'][0]['prompt_input_ids']],device='cuda'))
        if arm=='plus-lora':
            summary['lora_B_abs_sum']=sum(float(p.detach().abs().sum()) for n,p in trained.named_parameters() if n.endswith('lora_B'))
            if summary['lora_B_abs_sum']==0:raise ValueError('LoRA did not train')
        del trained;gc.collect();torch.cuda.empty_cache()
        if not smoke:
            selected=final.parent/'step-32-immutable'
            copy_checkpoint(final,selected,sync_directory='/artifacts',modal_volume='taal-runs')
            final=selected
        if file_sha256(parent/'training_metadata.json')!=digest or file_sha256(parent/'model.safetensors')!=original['files']['model.safetensors']:
            raise ValueError('Protected B16 changed')
        summary.update(complete=True,checkpoint=str(final),metadata_sha256=file_sha256(final/'training_metadata.json'),
            progress=metadata['progress'],parent_unchanged=True)
        return summary
    finally:persist_summary(output,summary,started)


@app.function(image=image,gpu='A100-40GB',cpu=2,memory=32768,volumes=volumes,
    secrets=[modal.Secret.from_name('taal-wandb')],env={'WANDB_MODE':'offline'},timeout=900,retries=0,max_containers=2,single_use_containers=True)
def smoke(request,checkpoint,digest,dataset,manifest_digest,arm):
    return learning(request,checkpoint,digest,dataset,manifest_digest,arm,True)


@app.function(image=image,gpu='A100-40GB',cpu=2,memory=32768,volumes=volumes,
    secrets=[modal.Secret.from_name('taal-wandb')],env={'WANDB_MODE':'offline'},timeout=1800,retries=0,max_containers=2,single_use_containers=True)
def learn(request,checkpoint,digest,dataset,manifest_digest,arm):
    return learning(request,checkpoint,digest,dataset,manifest_digest,arm)


@app.function(image=image,gpu='A100-40GB',cpu=2,memory=32768,volumes=volumes,timeout=900,retries=0,max_containers=4,single_use_containers=True)
def evaluate(request,checkpoint,digest,dataset,manifest_digest,shard):
    return run_evaluation(request,checkpoint,digest,dataset,manifest_digest,'taal',shard,'cuda',32)


@app.function(image=image,cpu=.25,memory=512,timeout=10800,retries=0,max_containers=1)
def workflow(request,checkpoint,digest,dataset,manifest_digest,spent_smoke_usd):
    calls=[]
    for arm in ARMS:
        r=request|{'name':f'b16-matched-{arm}-train-dec07','hours':.5}
        calls.append((arm,learn.spawn(r,checkpoint,digest,dataset,manifest_digest,arm)))
    trained={}
    for arm,call in calls:trained[arm]=call.get()
    if not all(r['complete'] for r in trained.values()):raise ValueError('Matched training incomplete')
    spent=spent_smoke_usd+sum(r['wall_seconds'] for r in trained.values())*3/3600
    results=[]
    # Paired waves preserve budget headroom and comparable coverage on both arms.
    for pair in range(4):
        if spent+3>11.60:
            return {'complete':False,'stop_reason':'budget_guard','training':trained,'evaluations':results,'proxy_usd':spent}
        pending=[]
        for arm in ARMS:
            for shard in (pair*2,pair*2+1):
                r=request|{'name':f'b16-matched-{arm}-eval{shard}-dec07','hours':.25}
                call=evaluate.spawn(r,trained[arm]['checkpoint'],trained[arm]['metadata_sha256'],dataset,manifest_digest,shard)
                pending.append((arm,shard,call))
                print(json.dumps({'event':'eval_submitted','arm':arm,'shard':shard,'call_id':call.object_id}),flush=True)
        failed=False
        for arm,shard,call in pending:
            try:
                result=call.get()
                spent+=result['wall_seconds']*3/3600
                results.append({'arm':arm,'shard':shard,'result':result})
                failed=failed or not result.get('complete')
            except Exception as error:
                spent+=.75
                results.append({'arm':arm,'shard':shard,'error':repr(error)})
                failed=True
        if failed:return {'complete':False,'training':trained,'evaluations':results,'proxy_usd':spent,'stop_reason':'evaluation_failure'}
    return {'complete':True,'training':trained,'evaluations':results,'proxy_usd':spent}
