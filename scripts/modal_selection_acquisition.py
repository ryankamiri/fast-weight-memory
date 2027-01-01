"""Bounded matched fresh/B16 selection acquisition and native-vector diagnostic."""
import json
from pathlib import Path
import time
import modal
import torch
from transformers import AutoTokenizer
from evaluation.models import load_model
from evaluation.storage import atomic_json,file_sha256
from evaluation.legacy.taal.selection_acquisition import initialize_arm,update,evaluate,NativeFeatures,fit_query_reader
from evaluation.legacy.taal.independent_reader import state_gram,fit_reader
from evaluation.legacy.taal.key_cross_reader import validate_crossed
from scripts.modal_fixed_readout import validate
from scripts.modal_independent_reader import checked_data
from scripts.modal_binding_lora import verify_inference_checkpoint,diagnostic_config
from scripts.modal_ruler_initialization import verify_backbone
from scripts.modal_matched_memory import claim,persist_summary
from scripts.modal_training import image as base_image,ROOT,artifacts,volumes

LOCAL=ROOT/'experiment_results/taal/83_fresh_matched_selection_2026-12-11'
image=base_image.add_local_dir(ROOT/'experiment_results/taal/81_fixed_memory_readout_2026-12-11/dataset','/acquisition-data').add_local_dir(ROOT/'experiment_results/taal/80_crossed_key_reader_2026-12-11/dataset','/diagnostic-data')
app=modal.App('taal-fresh-matched-selection-dec11',include_source=False)


def recipe(arm):
    if arm not in ('fresh','b16'):raise ValueError(arm)
    return {'arm':arm,'steps':128,'lr':3e-4,'betas':[.9,.95],'weight_decay':0.,'clip_norm':1.,
            'family_batch':8,'microbatch':4,'seed':42,'objective':'first-answer-token NLL',
            'qwen':'frozen','lora':False,'chunk':8,'persistent_tokens':8,'kv_window':128,
            'fresh_effective_gate':.05 if arm=='fresh' else None,'training_cutoff_seconds':2850,
            'hard_timeout_seconds':3600,'milestones':[0,32,64,96,128],'automatic_extension':False}


def checkpoint(model,tokenizer,optimizer,output,step,design):
    dest=output/f'step-{step}';dest.mkdir(exist_ok=False)
    model.save_pretrained(dest,safe_serialization=True);tokenizer.save_pretrained(dest)
    torch.save({'optimizer':optimizer.state_dict(),'step':step,'rng':torch.get_rng_state()},dest/'optimizer.pt')
    atomic_json(dest/'training_metadata.json',{'progress':{'step':step,'examples_seen':step*8},'design':design,
        'files':{p.name:file_sha256(p) for p in dest.iterdir() if p.is_file()}})
    return str(dest)


@app.function(image=image,gpu='A100-40GB',cpu=2,memory=32768,volumes=volumes,
              timeout=3600,retries=0,max_containers=2,single_use_containers=True)
def train(request,parent,dataset_digest,arm):
    started=time.time(); allocation,output=claim(request,'selection-acquisition',1.)
    summary={'complete':False,'arm':arm}; design=recipe(arm)
    def progress(record):
        summary.update(record);atomic_json(output/'live-progress.json',summary);artifacts.commit();print(json.dumps(record),flush=True)
    try:
        path=Path(parent['path']);verify_inference_checkpoint(path,parent['sha256'])
        parent_weight_sha=file_sha256(path/'model.safetensors')
        contexts=checked_data(path,dataset_digest,Path('/acquisition-data'),validate)
        torch.manual_seed(design['seed'])
        model=load_model(str(path),diagnostic_config(path,128),dtype=torch.float32)
        assert model.config.memory_chunk_size==8 and model.config.num_persistent_tokens==8
        assert not model.config.lora_rank
        parameters=initialize_arm(model,arm)
        backbone=verify_backbone(model,path)
        optimizer=torch.optim.AdamW(parameters,lr=design['lr'],betas=tuple(design['betas']),weight_decay=0.)
        design.update(parent=parent,parent_weight_sha256=parent_weight_sha,dataset_sha256=dataset_digest,
                      source_sha256=allocation.source_sha256,backbone=backbone,
                      trainable_parameters=sum(p.numel() for p in parameters),fresh_optimizer=not optimizer.state)
        atomic_json(output/'design.json',design);atomic_json(output/'contexts.json',contexts)
        tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
        model.cuda().eval()
        milestones=[{'step':0,**{s:evaluate(model,contexts,s) for s in ('train','val')}}]
        atomic_json(output/'milestones.json',milestones)
        progress({'phase':'baseline','step':0,'train_correct':milestones[0]['train']['correct']})
        groups={}
        for i,c in enumerate(contexts):
            if c['split']=='train':groups.setdefault(c['family'],[]).extend([(i,0),(i,1)])
        families=list(groups.values()); assert all(len(f)==8 for f in families)
        history=[];step=0
        with (output/'training.jsonl').open('w') as log:
            for step in range(1,design['steps']+1):
                if time.time()>started+design['training_cutoff_seconds']:step-=1;break
                before=next(p for n,p in model.named_parameters() if n.endswith('taal.residual_gate')).detach().clone()
                tick=time.time();metrics=update(model,optimizer,parameters,contexts,families[(step-1)%len(families)])
                after=next(p for n,p in model.named_parameters() if n.endswith('taal.residual_gate')).detach()
                record={'step':step,'examples_seen':8*step,'update_seconds':time.time()-tick,'gate_delta':float((after-before).abs()),**metrics}
                history.append(record);log.write(json.dumps(record)+'\n');log.flush()
                if step in (1,2,4) or step%8==0:progress({'phase':'training',**record})
                if step in design['milestones'] or step==design['steps']:
                    scores={s:evaluate(model,contexts,s) for s in ('train','val')}
                    milestones.append({'step':step,**scores});atomic_json(output/'milestones.json',milestones)
                    checkpoint(model,tokenizer,optimizer,output,step,design)
                    progress({'phase':'milestone','step':step,'train_correct':scores['train']['correct'],'train_pairs':scores['train']['both_keys'],'val_correct':scores['val']['correct']})
        if not history:raise RuntimeError('No successful update')
        if not (output/f'step-{step}').exists():checkpoint(model,tokenizer,optimizer,output,step,design)
        progress({'phase':'final-evaluation','step':step})
        final={s:evaluate(model,contexts,s) for s in ('train','val','test')}
        # Compact answer-driving native-vector traces for the complete held-out panel.
        trace=[]
        with torch.no_grad():
            for i,c in enumerate(contexts):
                if c['split']!='test':continue
                with NativeFeatures(model) as capture:
                    from evaluation.legacy.taal.selection_acquisition import logits_for
                    logits_for(model,contexts,[(i,0),(i,1)])
                trace.append({'id':c['id'],'features':capture.stacked()})
        torch.save(trace,output/'answer-driving-traces.pt')
        verify_backbone(model,path);verify_inference_checkpoint(path,parent['sha256'])
        assert file_sha256(path/'model.safetensors')==parent_weight_sha
        atomic_json(output/'results.json',{'design':design,'milestones':milestones,'final':final,'steps':step})
        summary.update(complete=True,phase='completed',steps=step,target_reached=step==128,parent_unchanged=True,
                       train_correct=final['train']['correct'],train_pairs=final['train']['both_keys'],test_correct=final['test']['correct'])
        return summary
    except Exception as error:summary['error']=repr(error);raise
    finally:persist_summary(output,summary,started)


@app.function(image=image,gpu='A100-40GB',cpu=2,memory=32768,volumes=volumes,
              timeout=1200,retries=0,max_containers=1,single_use_containers=True)
def diagnose(request,parent,dataset_digest):
    started=time.time();allocation,output=claim(request,'native-vector-diagnostic',1/3)
    summary={'complete':False}
    def progress(record):
        summary.update(record);atomic_json(output/'live-progress.json',summary);artifacts.commit();print(json.dumps(record),flush=True)
    try:
        path=Path(parent['path']);verify_inference_checkpoint(path,parent['sha256'])
        contexts=checked_data(path,dataset_digest,Path('/diagnostic-data'),validate_crossed)
        reference=Path('output/crossed-key-same-vs-new-reader-dec11')
        assert json.loads((reference/'contexts.json').read_text())==contexts
        assert json.loads((reference/'design.json').read_text())['parent']==parent
        assert (reference/'late-kernel.pt').exists()
        model=load_model(str(path),diagnostic_config(path,128),dtype=torch.float32).cuda().eval()
        atomic_json(output/'design.json',{'parent':parent,'dataset_sha256':dataset_digest,'source_sha256':allocation.source_sha256,
                    'features':'all-layer answer-driving native reads, gated projection, incoming hidden control',
                    'probe':'one head with no explicit A/B selector, train-only normalization and validation selection',
                    'limits':'probe decodability is not causal utility, differing feature dimension and conditioning'})
        features={};native=[];items=[(i,j) for i in range(len(contexts)) for j in (0,1)]
        from evaluation.legacy.taal.selection_acquisition import logits_for
        with torch.no_grad():
            for start in range(0,len(items),4):
                if time.time()>started+1080:raise TimeoutError('Diagnostic work cap reached')
                batch=items[start:start+4]
                with NativeFeatures(model) as capture:logits=logits_for(model,contexts,batch)
                for kind,x in capture.stacked().items():
                    if not torch.isfinite(x).all():raise FloatingPointError(kind)
                    features.setdefault(kind,[]).append(x)
                native.extend(logits.argmax(-1).cpu().tolist())
                if start==0 or (start+len(batch))%32==0:progress({'phase':'extracting-native-vectors','questions_complete':start+len(batch),'questions_total':len(items)})
        features={k:torch.cat(v) for k,v in features.items()};torch.save(features,output/'native-features.pt')
        train_idx=[2*i+j for i,c in enumerate(contexts) if c['split']=='train' for j in (0,1)]
        result={}
        for kind,x in features.items():
            gram,scales=state_gram(x,train_idx,'cuda');torch.save({'gram':gram,'scales':scales},output/f'{kind}-kernel.pt')
            result[kind]=fit_query_reader(gram,contexts)
            progress({'phase':'fitting-readers','feature':kind,'test_correct':result[kind]['splits']['test']['correct']})
        reference=Path('output/crossed-key-same-vs-new-reader-dec11')
        original_contexts=json.loads((reference/'contexts.json').read_text())
        assert original_contexts==contexts
        reference_design=json.loads((reference/'design.json').read_text())
        assert reference_design['parent']==parent
        kernel_path=reference/'late-kernel.pt'; weight_kernel=torch.load(kernel_path,weights_only=True)['gram']
        result['weight_reference']=fit_reader(weight_kernel,torch.tensor([c['labels'] for c in contexts]),contexts)
        result['weight_reference_sha256']=file_sha256(kernel_path)
        result['native_tokens']=native
        atomic_json(output/'results.json',result);atomic_json(output/'contexts.json',contexts)
        verify_inference_checkpoint(path,parent['sha256'])
        summary.update(complete=True,phase='completed',parent_unchanged=True)
        return summary
    except Exception as error:summary['error']=repr(error);raise
    finally:persist_summary(output,summary,started)
