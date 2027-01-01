"""Fresh LoRA plus TaaL pilot with bounded training and frozen-panel evaluation."""
import gc
import hashlib
from safetensors import safe_open
from data.dataloader import CausalLMCollator
import json
import time
from pathlib import Path
import modal
import torch
import yaml
from transformers import AutoTokenizer
from evaluation.storage import atomic_json, file_sha256
from scripts.modal_training import image, volumes, artifacts, cache
from scripts.modal_matched_memory import (claim, checked_manifest, prepare_training_data,
    recipe_settings, persist_summary, HEALTH_FIELDS, run_evaluation)
from scripts.modal_batching_pilots import initial_checkpoint_source, train_until_deadline
from training.train import load_model, configure_trainable_parameters, initialize_taal_gates
from training.config import load_config
from training.checkpoint_storage import checkpoint_metadata, copy_checkpoint
from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from utils.seed import seed_everything

app = modal.App('taal-fresh-lora-dec07', include_source=False)


def settings_for(parent, dataset, name, smoke):
    settings = recipe_settings(parent, dataset, name, 'taal',128)
    steps = 2 if smoke else 256
    settings['model'].update(lora_rank=8,lora_alpha=16.0,num_persistent_tokens=8)
    settings['training'].update(trainable_parameters='taal_lora',max_steps=steps,
        eval_every_steps=128,eval_at_end=not smoke)
    settings['optimizer']['lora_lr_multiplier']=0.1
    settings['scheduler']['schedule_steps']=steps
    settings['validation']['include_train_probe']=True
    settings['checkpoints'].update(selection_metric='val/probe_greedy_accuracy',selection_mode='max')
    return settings


def cuda_parity(checkpoint, ids):
    model = TaalQwen3ForCausalLM.from_pretrained(checkpoint,dtype=torch.float32,attn_implementation='sdpa').cuda().eval()
    assert model.config.lora_rank == 8
    with torch.inference_mode():
        full=model(ids).logits
        state=None; chunks=[]
        for i in range(ids.shape[1]):
            out=model(ids[:,i:i+1],state=state,use_cache=True)
            state=out.state;chunks.append(out.logits)
        streamed=torch.cat(chunks,1)
        torch.testing.assert_close(full,streamed,atol=0.015,rtol=0.003)
        if not torch.equal(full.argmax(-1),streamed.argmax(-1)):
            raise ValueError('CUDA cached/full argmax differs on smoke prompt')
    result={'max_abs_logit_delta':float((full-streamed).abs().max()),'argmax_agrees':True,
        'lora_nonzero':sum(float(p.detach().abs().sum()) for n,p in model.named_parameters() if n.endswith('lora_B'))}
    if result['lora_nonzero']==0: raise ValueError('LoRA did not update')
    del model;gc.collect();torch.cuda.empty_cache()
    return result


def run_learning(request,checkpoint,metadata_sha256,dataset,manifest_sha256,smoke=False):
    started=time.time(); hours=.25 if smoke else 4
    allocation,output=claim(request,'fresh-lora-smoke' if smoke else 'fresh-lora-train',hours)
    summary={'complete':False,'fresh':True,'smoke':smoke,'reservation_usd':hours*3}
    try:
        parent=initial_checkpoint_source(checkpoint,metadata_sha256,allocation.name)
        tokenizer=AutoTokenizer.from_pretrained(parent,local_files_only=True)
        manifest=checked_manifest(dataset,manifest_sha256,tokenizer)
        rows=prepare_training_data(dataset,manifest,output)
        recipe=output/'recipe.yaml'
        recipe.write_text(yaml.safe_dump(settings_for(parent,output/'dataset',allocation.name,smoke),sort_keys=False))
        config=load_config(recipe)
        seed_everything(config.training.seed)
        # Fresh pretrained host plus newly initialized memory and zero-output LoRA.
        model=load_model(config)
        initialize_taal_gates(model,config.training.initial_taal_gate)
        params=configure_trainable_parameters(model,'taal_lora')
        summary['trainable_parameters']=sum(p.numel() for p in params)
        summary['lora_parameters']=sum(p.numel() for n,p in model.named_parameters() if '.lora_' in n)
        assert all(p.requires_grad == ('.taal.' in n or '.lora_' in n) for n,p in model.named_parameters())
        assert all(torch.count_nonzero(p)==0 for n,p in model.named_parameters() if n.endswith('lora_B'))
        if not smoke:
            digest=hashlib.sha256()
            state=model.state_dict()
            with safe_open(parent/'model.safetensors',framework='pt',device='cpu') as saved:
                for key in sorted(saved.keys()):
                    if '.taal.' in key: continue
                    tensor=saved.get_tensor(key)
                    if not torch.equal(tensor,state[key]): raise ValueError('Frozen base changed: '+key)
                    digest.update(key.encode());digest.update(tensor.numpy().tobytes())
            summary['frozen_base_verified_sha256']=digest.hexdigest()
            del state,tensor
            model.cuda().train()
            batch=CausalLMCollator(tokenizer.pad_token_id)(sorted(rows['train'],key=lambda r:len(r['input_ids']),reverse=True)[:4])
            batch={k:v.cuda() for k,v in batch.items() if k!='sequence_lengths'}
            before=time.time()
            loss=model(**batch).loss
            loss.backward();torch.cuda.synchronize()
            if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in params):
                raise ValueError('Longest B4 training preflight is nonfinite')
            summary['longest_batch_preflight']={'shape':list(batch['input_ids'].shape),'seconds':time.time()-before,
                'loss':float(loss.detach()),'peak_allocated_bytes':torch.cuda.max_memory_allocated()}
            del batch,loss
        del model,params;gc.collect();torch.cuda.empty_cache()
        artifacts.commit()
        cap=900 if smoke else 14400
        summary['training']=train_until_deadline(recipe,allocation.name,output,started+cap-240,0,
            probe_policy='recipe')
        final=Path('checkpoints')/allocation.name/'final'
        metadata=checkpoint_metadata(final)
        if any(metadata['progress'][k] for k in HEALTH_FIELDS): raise ValueError('Unhealthy training')
        step=metadata['progress']['step']
        if smoke and step!=2: raise ValueError('Smoke incomplete')
        if not smoke and step<1: raise ValueError('No optimizer updates')
        if smoke:
            summary['parity']=cuda_parity(final,torch.tensor([rows['train'][0]['prompt_input_ids'][:24]],device='cuda'))
        if not smoke:
            best=final.parent/'best'
            if (best/'training_metadata.json').exists():
                final=best
                metadata=checkpoint_metadata(final)
            selected=final.parent/'selected-dev-immutable'
            copy_checkpoint(final,selected,sync_directory='/artifacts',modal_volume='taal-runs')
            final=selected
            summary['selection']='best development exact accuracy, final if no completed dev probe'
        summary.update(checkpoint=str(final),metadata_sha256=file_sha256(final/'training_metadata.json'),
            progress=metadata['progress'],complete=True)
        return summary
    finally:
        persist_summary(output,summary,started);cache.commit()


@app.function(image=image,gpu='A100-40GB',cpu=2,memory=32768,volumes=volumes,
    timeout=900,retries=0,max_containers=4,single_use_containers=True)
def evaluate(request,checkpoint,metadata_sha256,dataset,manifest_sha256,shard,steps):
    return run_evaluation(request,checkpoint,metadata_sha256,dataset,manifest_sha256,'taal',shard,'cuda',steps)


@app.function(image=image,gpu='A100-40GB',cpu=2,memory=32768,volumes=volumes,
    secrets=[modal.Secret.from_name('taal-wandb')],env={'WANDB_MODE':'offline'},
    timeout=900,retries=0,max_containers=1,single_use_containers=True)
def smoke(request,checkpoint,metadata_sha256,dataset,manifest_sha256):
    return run_learning(request,checkpoint,metadata_sha256,dataset,manifest_sha256,True)


@app.function(image=image,gpu='A100-40GB',cpu=2,memory=32768,volumes=volumes,
    secrets=[modal.Secret.from_name('taal-wandb')],env={'WANDB_MODE':'offline'},
    timeout=14400,retries=0,max_containers=1,single_use_containers=True)
def learn(request,checkpoint,metadata_sha256,dataset,manifest_sha256):
    return run_learning(request,checkpoint,metadata_sha256,dataset,manifest_sha256,False)


@app.function(image=image,cpu=.25,memory=512,timeout=21600,retries=0,max_containers=1)
def workflow(request,checkpoint,metadata_sha256,dataset,manifest_sha256):
    training=learn.remote(request,checkpoint,metadata_sha256,dataset,manifest_sha256)
    if not training.get('complete'):
        raise ValueError('Training did not produce a healthy checkpoint')
    steps=training['progress']['step']
    calls=[]
    for shard in range(8):
        eval_request=request|{'name':f'fresh-lora-r8-taal-eval-shard{shard}-dec07','hours':.25}
        call=evaluate.spawn(eval_request,training['checkpoint'],training['metadata_sha256'],
            dataset,manifest_sha256,shard,steps)
        calls.append(call)
        print(json.dumps({'event':'evaluation_submitted','shard':shard,'call_id':call.object_id}),flush=True)
    results=[]
    for shard,call in enumerate(calls):
        try: results.append({'shard':shard,'result':call.get()})
        except Exception as error: results.append({'shard':shard,'error':repr(error)})
    return {'complete':all(r.get('result',{}).get('complete') for r in results),
        'training':training,'evaluations':results,'budget_ceiling_usd':20}
