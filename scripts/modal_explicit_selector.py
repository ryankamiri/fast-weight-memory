"""Matched bounded oracle-selector versus natural-query repair."""
import json,time
from pathlib import Path
import modal
from jaxtyping import Float, Int
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from evaluation.models import load_model
from evaluation.storage import atomic_json,file_sha256
from evaluation.legacy.taal.explicit_selector import configure,logits
from evaluation.legacy.taal.fixed_readout import bank_digest
from evaluation.legacy.taal.independent_reader import prediction_metrics
from scripts.modal_fixed_readout import validate
from scripts.modal_independent_reader import checked_data
from scripts.modal_binding_lora import verify_inference_checkpoint,diagnostic_config,verify_parent_tensors
from scripts.modal_matched_memory import claim,persist_summary
from scripts.modal_training import image as base_image,ROOT,artifacts,volumes

image=base_image.add_local_dir(ROOT/'experiment_results/taal/81_fixed_memory_readout_2026-12-11/dataset','/reader-data')
app=modal.App('taal-explicit-selector-dec11',include_source=False)


def recipe(arm):
    if arm not in ('natural','explicit'):raise ValueError(arm)
    return {'arm':arm,'steps':128,'lr':3e-4,'betas':[.9,.95],'clip':1.,'weight_decay':0.,'batch':8,'microbatch':4,
            'train_cutoff':600,'hard_cap':900,'objective':'first-answer-token NLL','selector':'two learned addresses per layer' if arm=='explicit' else 'native query construction'}


def evaluate(model,bank,cs,split,arm,flip=False,scale=1.):
    idx=[i for i,c in enumerate(cs) if c['split']==split];items=[(i,j) for i in idx for j in (0,1)]
    labels: Int[torch.Tensor, "B S"] = torch.tensor([c["labels"] for c in cs])
    pred: Int[torch.Tensor, "B S"] = torch.full_like(labels, -1)
    losses = []
    tokens = []
    with torch.no_grad():
        for start in range(0,len(items),4):
            batch=items[start:start+4];scores: Float[torch.Tensor, "B vocab_size"] = logits(model,bank,cs,batch,arm,flip,scale)
            targets: Int[torch.Tensor, "B"] = torch.tensor(
                [cs[i]["questions"][j]["answer_id"] for i, j in batch], device=scores.device
            )
            losses.extend(F.cross_entropy(scores.float(),targets,reduction='none').cpu().tolist())
            for (i,j),token in zip(batch,scores.argmax(-1).cpu().tolist()):
                mapping={q['answer_id']:cs[i]['labels'][k] for k,q in enumerate(cs[i]['questions'])}
                pred[i,j]=mapping.get(token,-1);tokens.append({'id':cs[i]['id'],'query':j,'token':token,'target':cs[i]['questions'][j]['answer_id']})
    return prediction_metrics(pred,labels,cs,idx)|{'answer_nll':sum(losses)/len(losses),'tokens':tokens,'opposite_query_correct':int((pred[idx]==labels[idx].flip(-1)).sum())}


def train_loop(model,bank,cs,arm,output,progress,deadline,max_steps=128):
    design=recipe(arm);names=configure(model,arm);params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=design['lr'],betas=tuple(design['betas']),weight_decay=0.)
    baseline={s:evaluate(model,bank,cs,s,arm) for s in ('train','val')};atomic_json(output/'baseline.json',baseline)
    groups={}
    for i,c in enumerate(cs):
        if c['split']=='train':groups.setdefault(c['family'],[]).extend([(i,0),(i,1)])
    groups=list(groups.values());history=[];milestones=[]
    for step in range(1,max_steps+1):
        if time.time()>deadline:break
        batch=groups[(step-1)%len(groups)];opt.zero_grad();total=0.
        before=params[-1].detach().clone()
        for start in range(0,len(batch),4):
            items=batch[start:start+4];scores: Float[torch.Tensor, "B vocab_size"] = logits(model,bank,cs,items,arm)
            targets: Int[torch.Tensor, "B"] = torch.tensor(
                [cs[i]["questions"][j]["answer_id"] for i, j in items], device=scores.device
            )
            loss: Float[torch.Tensor, ""] = F.cross_entropy(scores.float(),targets)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
            (loss*len(items)/len(batch)).backward();total+=float(loss.detach())*len(items)/len(batch)
        norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        record={'step':step,'answer_nll':total,'preclip_gradient_norm':float(norm),'parameter_delta':float((params[-1].detach()-before).norm()),'presentations':step*len(batch)}
        history.append(record)
        if step in (1,2,4) or step%16==0:
            atomic_json(output/'training-history.json',history);progress({'phase':'training',**record})
        if step in (16,32,64,96,128) or step==max_steps:
            m={'step':step,**{s:evaluate(model,bank,cs,s,arm) for s in ('train','val')}};milestones.append(m)
            atomic_json(output/'milestones.json',milestones);progress({'phase':'milestone','step':step,'train_correct':m['train']['correct'],'train_pairs':m['train']['both_keys']})
    if not history:raise RuntimeError('No updates')
    save_file({n:p.detach().cpu().contiguous() for n,p in model.named_parameters() if p.requires_grad},str(output/'reader-final.safetensors'))
    atomic_json(output/'training-history.json',history)
    return {'baseline':baseline,'milestones':milestones,'steps':history[-1]['step'],'trainable_names':names,'trainable_parameters':sum(p.numel() for p in params)}


@app.function(image=image,gpu='A100-40GB',cpu=2,memory=32768,volumes=volumes,timeout=900,retries=0,max_containers=2,single_use_containers=True)
def run(request,parent,data_digest,arm):
    started=time.time();allocation,output=claim(request,'explicit-selector',.25);summary={'complete':False,'arm':arm}
    def progress(record):
        summary.update(record);atomic_json(output/'live-progress.json',summary);artifacts.commit();print(json.dumps(record),flush=True)
    try:
        path=Path(parent['path']);verify_inference_checkpoint(path,parent['sha256'])
        cs=checked_data(path,data_digest,validator=validate)
        previous=Path('output/fixed-memory-native-readout-repair-dec11');old=json.loads((previous/'design.json').read_text())
        assert old['parent']==parent and old['dataset_sha256']==data_digest
        assert json.loads((previous/'contexts.json').read_text())==cs
        bank=torch.load(previous/'fixed-prefix-states.pt',map_location='cpu',weights_only=False)
        digest=bank_digest(bank);assert digest==old['bank_sha256']
        model=load_model(str(path),diagnostic_config(path,128),dtype=torch.float32).cuda().eval()
        design=recipe(arm)|{'parent':parent,'source_sha256':allocation.source_sha256,'dataset_sha256':data_digest,'bank_sha256':digest,
                          'read_scope':'all question positions, fixed fast weights and recipient prefix KV, reset per query'}
        atomic_json(output/'design.json',design);atomic_json(output/'contexts.json',cs)
        progress({'phase':'verified-fixed-bank','histories':len(bank)})
        training=train_loop(model,bank,cs,arm,output,progress,started+600)
        progress({'phase':'final-evaluation','step':training['steps']})
        final={s:evaluate(model,bank,cs,s,arm) for s in ('train','val','test')}
        final['test_reads_off']=evaluate(model,bank,cs,'test',arm,scale=0.)
        if arm=='explicit':final['test_selector_flipped']=evaluate(model,bank,cs,'test',arm,flip=True)
        assert bank_digest(bank)==digest
        verify_parent_tensors(model,path,frozen_only=True);verify_inference_checkpoint(path,parent['sha256'])
        atomic_json(output/'results.json',{'training':training,'final':final,'bank_unchanged':True,'parent_unchanged':True})
        summary.update(complete=True,phase='completed',steps=training['steps'],train_correct=final['train']['correct'],test_correct=final['test']['correct'],parent_unchanged=True,bank_unchanged=True)
        return summary
    except Exception as e:summary['error']=repr(e);raise
    finally:persist_summary(output,summary,started)
