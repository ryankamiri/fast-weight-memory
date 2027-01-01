"""Matched bounded pilots isolating auxiliary selection loss and attention visibility."""
import gc
import json
from pathlib import Path
import time
import modal
from jaxtyping import Float
import torch
import torch.nn.functional as F
import yaml
from transformers import AutoTokenizer
from evaluation.storage import atomic_json, file_sha256
from scripts.modal_training import image as base_image, volumes, artifacts, ROOT
from scripts.modal_matched_memory import claim, persist_summary
from scripts.modal_batching_pilots import initial_checkpoint_source
from scripts.modal_two_fact_acquisition import settings_for, audit
from scripts.two_fact_acquisition_data import validate_families
from scripts.modal_b16_matched_lora import parity
from scripts.modal_ruler_initialization import verify_backbone
from training.train import load_model, configure_trainable_parameters
from training.config import load_config
from training.optimization import build_optimizer
from training.checkpoint_storage import checkpoint_metadata
from utils.seed import seed_everything

DATA=ROOT/'experiment_results/taal/75_b16_two_fact_acquisition_2026-12-10/dataset'
ARMS={'nll-evicted':(0.,128),'selection-evicted':(1.,128),'nll-visible':(0.,512)}
app=modal.App('taal-b16-selection-loss-dec10',include_source=False)
image=base_image.add_local_dir(DATA,'/pilot-data')


def pilot_settings(metadata, parent, data, name):
    settings = settings_for(metadata, parent, data, name)
    settings['training'].update(max_steps=64, eval_every_steps=64)
    settings['scheduler']['schedule_steps'] = 64
    settings['checkpoints']['save_steps'] = [2, 32, 64]
    return settings


def recipe_dict(config):
    settings = config.to_dict()
    settings['loss'].pop('objective', None)
    return settings


def objective(logits, targets, competitors, weight):
    """Two logits positions predict one answer token and EOS. No prompt supervision."""
    if logits.ndim!=3 or logits.shape[:2]!=targets.shape or targets.shape[1]!=2:
        raise ValueError('Expected answer and EOS positions')
    if torch.any(targets[:,0]==competitors):raise ValueError('Competing value equals target')
    nll: Float[torch.Tensor, ""] = F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1)
    )
    scores=logits[:,0,:].float().gather(1,torch.stack([targets[:,0],competitors],dim=1))
    selection: Float[torch.Tensor, ""] = F.cross_entropy(
        scores, torch.zeros(len(targets), dtype=torch.long, device=logits.device)
    )
    return nll+weight*selection,nll,selection


def training_update(model, optimizer, parameters, rows, weight, device):
    if len(rows)!=8:raise ValueError('One complete eight-example family per update')
    model.train();optimizer.zero_grad(set_to_none=True)
    metrics={'nll':0.,'selection_nll':0.,'objective':0.}
    for start in (0,4):
        batch=rows[start:start+4]
        ids=torch.tensor([r['input_ids'] for r in batch],device=device)
        targets=ids[:,-2:]
        # Adjacent rows share facts and assignment and query opposite keys.
        for i in (0,2):
            a,b=batch[i:i+2]
            q=a['metadata']['query_start_token']
            if a['prompt_input_ids'][:q]!=b['prompt_input_ids'][:q]:
                raise ValueError('Query pair does not share fact context')
        competitors=targets[torch.tensor([1,0,3,2],device=device),0]
        out=model(input_ids=ids[:,:-1],state=None,use_cache=False,logits_to_keep=2)
        loss,nll,select=objective(out.logits,targets,competitors,weight)
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite objective')
        (loss/2).backward()
        for k,v in zip(metrics,(nll,select,loss)):metrics[k]+=float(v.detach())/2
        del out,loss,nll,select
    norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
    optimizer.step()
    metrics['preclip_gradient_norm']=float(norm)
    return metrics


def save_checkpoint(model,tokenizer,optimizer,config,destination,step):
    destination.mkdir(parents=True,exist_ok=False)
    model.save_pretrained(destination,safe_serialization=True)
    tokenizer.save_pretrained(destination)
    torch.save({'optimizer':optimizer.state_dict(),'step':step,'next_family':step%4,
                'torch_rng':torch.get_rng_state()},destination/'optimizer.pt')
    atomic_json(destination/'training_metadata.json',{'progress':{'step':step,'examples_seen':step*8},
        'training_config':config.to_dict(),'files':{p.name:file_sha256(p) for p in destination.iterdir() if p.is_file()}})


@app.function(image=image,gpu='A100-40GB',cpu=2,memory=32768,volumes=volumes,
              timeout=2700,retries=0,max_containers=3,single_use_containers=True)
def run(request,parent_path,parent_digest,dataset_digest,arm):
    started=time.time()
    if arm not in ARMS:raise ValueError('Unknown arm')
    allocation,output=claim(request,'selection-loss',0.75)
    weight,window=ARMS[arm]
    summary={'complete':False,'arm':arm,'max_steps':64,'max_gpu_seconds':2700,'selection_weight':weight,'kv_window':window}
    try:
        parent=initial_checkpoint_source(parent_path,parent_digest,allocation.name)
        metadata=checkpoint_metadata(parent)
        parent_hash=file_sha256(parent/'model.safetensors')
        tokenizer=AutoTokenizer.from_pretrained(parent,local_files_only=True)
        data=Path('/pilot-data');manifest=json.loads((data/'manifest.json').read_text())
        if file_sha256(data/'manifest.json')!=dataset_digest:raise ValueError('Dataset changed')
        if manifest['tokenizer_backend']!=json.loads(tokenizer.backend_tokenizer.to_str()):raise ValueError('Tokenizer mismatch')
        cohorts={s:[json.loads(x) for x in (data/f'{s}.jsonl').read_text().splitlines()] for s in ('train','val')}
        for split,rows in cohorts.items():
            if file_sha256(data/f'{split}.jsonl')!=manifest['files'][split]['sha256']:raise ValueError('Split changed')
            validate_families(rows,tokenizer)
        if file_sha256(data/'regression.json')!=manifest['regression_sha256']:raise ValueError('Regression changed')
        cohorts['single-fact-regression']=json.loads((data/'regression.json').read_text())
        settings=pilot_settings(metadata,parent,data,allocation.name)
        recipe=output/'recipe.yaml';recipe.write_text(yaml.safe_dump(settings))
        config=load_config(recipe);seed_everything(42)
        model=load_model(config)
        # Explicit intervention after exact parent loading. Only cache window changes.
        model.config.working_memory_size=window
        model.model.config.working_memory_size=window
        config.model.working_memory_size=window
        recipe.write_text(yaml.safe_dump(recipe_dict(config)))
        load_config(recipe)
        parameters=configure_trainable_parameters(model,'taal_only')
        summary['backbone']=verify_backbone(model,parent)
        optimizer=build_optimizer(model,config)
        model.to('cuda').eval()
        ids=torch.tensor([r['prompt_input_ids'] for r in cohorts['train'][:2]],device='cuda')
        summary['parity']=parity(model,ids)
        summary['trainable_parameters']=sum(p.numel() for p in parameters)
        atomic_json(output/'design.json',{'arm':arm,'selection_weight':weight,'objective':'answer+EOS mean NLL plus weight times two-candidate answer NLL',
            'parent_sha256':parent_digest,'dataset_sha256':dataset_digest,'source_sha256':allocation.source_sha256,
            'window':window,'steps':64,'batch':8,'microbatch':4,'seed':42,'training_cutoff_seconds':1950,
            'evaluation_cutoff_seconds':2640,'save_traces':True})
        step=0
        with (output/'training.jsonl').open('w') as log:
            while step<64 and time.time()<started+1950:
                tick=time.time();rows=cohorts['train'][(step%4)*8:(step%4+1)*8]
                metrics=training_update(model,optimizer,parameters,rows,weight,'cuda');step+=1
                log.write(json.dumps({'step':step,'examples_seen':step*8,'update_seconds':time.time()-tick,**metrics})+'\n');log.flush()
                if step in (2,32):
                    save_checkpoint(model,tokenizer,optimizer,config,Path('checkpoints')/allocation.name/f'step-{step}',step)
                    artifacts.commit()
                    print(json.dumps({'event':'smoke_passed' if step==2 else 'checkpoint','arm':arm,'step':step,**metrics}),flush=True)
                if step in (2,4) or step%8==0:
                    atomic_json(output/'live-progress.json',{'status':'training','arm':arm,'step':step,'examples_seen':step*8,
                        'updated_unix':time.time(),'elapsed_seconds':time.time()-started,'parity':summary['parity'],**metrics})
                    artifacts.commit()
        final=Path('checkpoints')/allocation.name/'final'
        save_checkpoint(model,tokenizer,optimizer,config,final,step)
        summary.update(steps=step,checkpoint=str(final),training_target_reached=step==64)
        del model,optimizer,parameters;gc.collect();torch.cuda.empty_cache();artifacts.commit()
        summary['evaluation']=audit(final,cohorts,output/'final-evaluation',started+2640,allocation.source_sha256)
        if file_sha256(parent/'model.safetensors')!=parent_hash or file_sha256(parent/'training_metadata.json')!=parent_digest:
            raise ValueError('Protected parent changed')
        summary.update(parent_unchanged=True,complete=summary['evaluation']['complete'])
        return summary
    except Exception as error:
        summary['error']=repr(error);raise
    finally:persist_summary(output,summary,started)
