"""Frozen-reader margin replay and matched B16 partner coverage experiments."""
import json
from pathlib import Path
import time
from collections import Counter
import modal
from jaxtyping import Float, Int
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer
from evaluation.models import load_model
from evaluation.storage import atomic_json,file_sha256
from evaluation.legacy.taal.explicit_selector import configure, logits
from evaluation.legacy.taal.fixed_readout import bank_digest
from evaluation.legacy.taal.selection_acquisition import initialize_arm, update, NativeFeatures, logits_for
from evaluation.legacy.taal.independent_reader import prediction_metrics
from scripts.modal_fixed_readout import validate
from scripts.modal_independent_reader import checked_data
from scripts.modal_binding_lora import verify_inference_checkpoint, diagnostic_config
from scripts.modal_ruler_initialization import verify_backbone
from scripts.modal_matched_memory import claim,persist_summary
from scripts.modal_selection_acquisition import image,checkpoint,recipe as prior_recipe
from scripts.modal_training import artifacts,volumes

app=modal.App('taal-pair-coverage-dec11',include_source=False)
B16='2f995707a5e0a1f0f27731ec1024f5f00cbb7e26ba48aa770e2f053e7b31100c'


def panel(small,wide,arm):
    validate(small)
    if arm not in ('sparse','rotating'):
        raise ValueError(arm)
    rows=[c for c in wide if c['key_set']==0]
    assert [c for c in rows if c in small]==small
    assert [c for c in rows if c['split']!='train']==[c for c in small if c['split']!='train']
    cs=small if arm=='sparse' else rows
    train=[c for c in cs if c['split']=='train']
    assert len(train)==(16 if arm=='sparse' else 64)
    assert not {tuple(c['value_pair']) for c in train}&{tuple(c['value_pair']) for c in cs if c['split']!='train'}
    assert Counter(w for c in train for w in c['labels'])=={i:len(train)//4 for i in range(8)}
    for c in cs:
        assert len(c['prefix_ids'])==216 and max(e for _,e in c['fact_spans'])<=56
        for j,q in enumerate(c['questions']):
            assert q['query_index']==j and q['answer_id']==c['prefix_ids'][c['fact_spans'][j][0]]
    return cs


def measure(cs,split,forward):
    idx=[i for i,c in enumerate(cs) if c['split']==split]
    items=[(i,j) for i in idx for j in (0,1)]
    labels: Int[torch.Tensor, "B S"] = torch.tensor([c['labels'] for c in cs])
    pred: Int[torch.Tensor, "B S"] = torch.full_like(labels,-1)
    tokens=[]
    with torch.no_grad():
        for start in range(0,len(items),4):
            batch=items[start:start+4]
            scores: Float[torch.Tensor, "B vocab_size"] = forward(batch).float()
            assert torch.isfinite(scores).all()
            for (i,j),s in zip(batch,scores):
                q=cs[i]['questions']
                t,o=q[j]['answer_id'],q[1-j]['answer_id']
                token=int(s.argmax())
                pred[i,j]=int(labels[i,j]) if token==t else int(labels[i,1-j]) if token==o else -1
                tokens.append(dict(id=cs[i]['id'],query=j,token=token,target=t,other=o,
                    target_logit=float(s[t]),other_logit=float(s[o]),margin=float(s[t]-s[o]),
                    nll=float(-s.log_softmax(0)[t])))
    paired=[(tokens[i]['margin'],tokens[i+1]['margin']) for i in range(0,len(tokens),2)]
    return prediction_metrics(pred,labels,cs,idx)|dict(tokens=tokens,
        answer_nll=sum(t['nll'] for t in tokens)/len(tokens),
        positive=sum(a+b>0 for a,b in paired), ties=sum(a+b==0 for a,b in paired),
        assignment=sum(abs(a+b) for a,b in paired)/(2*len(paired)),
        preference=sum(abs(a-b) for a,b in paired)/(2*len(paired)))


@app.function(image=image,gpu='A100-40GB',cpu=2,memory=32768,volumes=volumes,timeout=900,retries=0)
def replay(request,parent,digest):
    start=time.time()
    allocation,out=claim(request,'pair-margin',.25)
    path=Path(parent['path'])
    verify_inference_checkpoint(path,parent['sha256'])
    cs=checked_data(path,digest,Path('/acquisition-data'),validate)
    base=Path('output/fixed-memory-native-readout-repair-dec11')
    bank=torch.load(base/'fixed-prefix-states.pt',map_location='cpu',weights_only=False)
    sha=bank_digest(bank)
    assert sha==json.loads((base/'design.json').read_text())['bank_sha256']
    summary={}
    for arm in ('natural','explicit'):
        src=Path('output')/f'fixed-memory-{arm}-selector-dec11'
        old=json.loads((src/'results.json').read_text())
        design=json.loads((src/'design.json').read_text())
        assert design['bank_sha256']==sha and design['parent']==parent and design['dataset_sha256']==digest
        assert json.loads((src/'contexts.json').read_text())==cs
        model=load_model(str(path),diagnostic_config(path,128),dtype=torch.float32).cuda().eval()
        names=configure(model,arm)
        tensors=load_file(src/'reader-final.safetensors')
        assert set(names)==set(tensors)==set(old['training']['trainable_names'])
        model.load_state_dict(tensors,strict=False)
        results={}
        for split in ('train','val','test'):
            for flip in ([False,True] if arm=='explicit' else [False]):
                key=split+('_selector_flipped' if flip else '')
                z=measure(cs,split,lambda items:logits(model,bank,cs,items,arm,flip))
                if key in old['final']:
                    v=old['final'][key]
                    assert all(all(t[k]==u[k] for k in ('id','query','target','token')) for t,u in zip(z['tokens'],v['tokens'],strict=True))
                    assert abs(v['answer_nll']-z['answer_nll'])<1e-4
                results[key]=z
                summary[arm+'_'+key]={k:z[k] for k in ('positive','contexts','assignment','preference','correct','both_keys','ties')}
        atomic_json(out/(arm+'.json'),dict(results=results,design=design,reader_sha=file_sha256(src/'reader-final.safetensors'),source=allocation.source_sha256))
        del model
        artifacts.commit()
    assert bank_digest(bank)==sha
    persist_summary(out,summary,start)
    return summary

from evaluation.legacy.taal.key_cross_reader import validate_crossed


def recipe(arm):
    assert arm in ('rotating','sparse')
    return prior_recipe('b16')|dict(arm=arm,steps=512,training_cutoff_seconds=6500,hard_timeout_seconds=7200,
                                    milestones=[0,32,64,128,256,384,512])


@app.function(image=image,gpu='A100-40GB',cpu=2,memory=32768,volumes=volumes,
              timeout=7200,retries=0,max_containers=2,single_use_containers=True)
def train(request,parent,dataset_digest,wide_digest,arm):
    started=time.time(); allocation,output=claim(request,'pair-coverage',2.)
    summary={'complete':False,'arm':arm}; design=recipe(arm)
    def progress(record):
        summary.update(record);atomic_json(output/'live-progress.json',summary);artifacts.commit();print(json.dumps(record),flush=True)
    try:
        path=Path(parent['path']);verify_inference_checkpoint(path,parent['sha256'])
        parent_weight_sha=file_sha256(path/'model.safetensors')
        assert parent_weight_sha==B16
        small=checked_data(path,dataset_digest,Path('/acquisition-data'),validate)
        wide=checked_data(path,wide_digest,Path('/diagnostic-data'),validate_crossed)
        contexts=panel(small,wide,arm)
        design['wide_digest']=wide_digest
        def evaluate(model,rows,split):
            model.eval()
            return measure(rows,split,lambda items:logits_for(model,rows,items))
        torch.manual_seed(design['seed'])
        model=load_model(str(path),diagnostic_config(path,128),dtype=torch.float32)
        assert model.config.memory_chunk_size==8 and model.config.num_persistent_tokens==8
        assert not model.config.lora_rank
        parameters=initialize_arm(model,"b16")
        backbone=verify_backbone(model,path)
        optimizer=torch.optim.AdamW(parameters,lr=design['lr'],betas=tuple(design['betas']),weight_decay=0.)
        design.update(parent=parent,parent_weight_sha256=parent_weight_sha,dataset_sha256=dataset_digest,
                      source_sha256=allocation.source_sha256,backbone=backbone,
                      trainable_parameters=sum(p.numel() for p in parameters),fresh_optimizer=not optimizer.state)
        atomic_json(output/'design.json',design);atomic_json(output/'contexts.json',contexts)
        tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
        model.cuda().eval()
        def panels():
            return {'common':evaluate(model,small,'train'),**{s:evaluate(model,contexts,s) for s in ('train','val')}}
        milestones=[{'step':0,**panels()}]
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
                    scores=panels()
                    milestones.append({'step':step,**scores});atomic_json(output/'milestones.json',milestones)
                    if step in (128,256,512):checkpoint(model,tokenizer,optimizer,output,step,design)
                    progress({'phase':'milestone','step':step,'train_correct':scores['train']['correct'],'train_pairs':scores['train']['both_keys'],'val_correct':scores['val']['correct']})
        if not history:raise RuntimeError('No successful update')
        if not (output/f'step-{step}').exists():checkpoint(model,tokenizer,optimizer,output,step,design)
        progress({'phase':'final-evaluation','step':step})
        final=panels()|{'test':evaluate(model,contexts,'test')}
        # Compact answer-driving native-vector traces for the complete held-out panel.
        trace=[]
        with torch.no_grad():
            for i,c in enumerate(contexts):
                if c['split']!='test':continue
                with NativeFeatures(model) as capture:
                    logits_for(model,contexts,[(i,0),(i,1)])
                trace.append({'id':c['id'],'features':capture.stacked()})
        torch.save(trace,output/'answer-driving-traces.pt')
        verify_backbone(model,path);verify_inference_checkpoint(path,parent['sha256'])
        assert file_sha256(path/'model.safetensors')==parent_weight_sha
        atomic_json(output/'results.json',{'design':design,'milestones':milestones,'final':final,'steps':step})
        summary.update(complete=True,phase='completed',steps=step,target_reached=step==design['steps'],parent_unchanged=True,
                       train_correct=final['train']['correct'],train_pairs=final['train']['both_keys'],test_correct=final['test']['correct'])
        return summary
    except Exception as error:summary['error']=repr(error);raise
    finally:persist_summary(output,summary,started)
