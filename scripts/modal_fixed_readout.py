"""Bounded native readout-only repair using frozen pre-question snapshots."""
import json
from pathlib import Path
import time
import modal
from jaxtyping import Float
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from evaluation.models import load_model
from evaluation.storage import atomic_json,file_sha256
from evaluation.legacy.taal.fixed_readout import configure_reader,cpu_snapshot,pack_states,query_logits,bank_digest
from evaluation.legacy.taal.independent_reader import prediction_metrics
from scripts.modal_independent_reader import checked_data
from scripts.modal_binding_lora import verify_inference_checkpoint,diagnostic_config,verify_parent_tensors
from scripts.modal_matched_memory import claim,persist_summary
from scripts.modal_training import image as base_image,ROOT,volumes,artifacts

DATA=ROOT/'experiment_results/taal/81_fixed_memory_readout_2026-12-11/dataset'
image=base_image.add_local_dir(DATA,'/reader-data')
app=modal.App('taal-fixed-memory-readout-dec11',include_source=False)


def validate(contexts):
    assert {s:sum(c['split']==s for c in contexts) for s in ('train','val','test')}=={'train':16,'val':16,'test':32}
    assert {c['key_set'] for c in contexts}=={0}
    pairs={s:{tuple(c['value_pair']) for c in contexts if c['split']==s} for s in ('train','val','test')}
    assert not(pairs['train']&pairs['val'] or pairs['train']&pairs['test'] or pairs['val']&pairs['test'])
    for family in {c['family'] for c in contexts}:
        rows=[c for c in contexts if c['family']==family]
        assert {(c['assignment_index'],tuple(c['fact_order'])) for c in rows}=={(a,o) for a in (0,1) for o in ((0,1),(1,0))}


def evaluate(model,bank,contexts,split,scale=1.,swap=False):
    idx=[i for i,c in enumerate(contexts) if c['split']==split]
    items=[(i,j) for i in idx for j in (0,1)]
    labels=torch.tensor([c['labels'] for c in contexts]);pred=torch.full_like(labels,-1)
    losses=[];tokens=[]
    device=next(model.parameters()).device
    with torch.no_grad():
        for start in range(0,len(items),4):
            batch=items[start:start+4]
            logits=query_logits(model,bank,contexts,batch,scale,swap)
            target=torch.tensor([contexts[i]['questions'][j]['answer_id'] for i,j in batch],device=device)
            losses.extend(F.cross_entropy(logits.float(),target,reduction='none').cpu().tolist())
            guessed=logits.argmax(-1).cpu().tolist()
            for (i,j),token in zip(batch,guessed):
                mapping={q['answer_id']:contexts[i]['labels'][slot] for slot,q in enumerate(contexts[i]['questions'])}
                pred[i,j]=mapping.get(token,-1)
                tokens.append({'id':contexts[i]['id'],'query':j,'predicted_token':token,'target_token':contexts[i]['questions'][j]['answer_id']})
    report=prediction_metrics(pred,labels,contexts,idx)
    report.update(answer_nll=sum(losses)/len(losses),tokens=tokens)
    if swap:report['donor_correct']=int((pred[idx]==labels[idx].flip(-1)).sum())
    return report


def train_reader(model,bank,contexts,output,progress,deadline,max_steps=128):
    names=configure_reader(model)
    parameters=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(parameters,lr=3e-4,betas=(.9,.95),weight_decay=0.)
    groups={}
    for i,c in enumerate(contexts):
        if c['split']=='train':groups.setdefault(c['family'],[]).extend([(i,0),(i,1)])
    families=list(groups.values());history=[];milestones=[];perfect=0;stop='max_steps'
    device=next(model.parameters()).device
    for step in range(1,max_steps+1):
        if time.time()>deadline:stop='training_time_cap';break
        items=families[(step-1)%len(families)]
        optimizer.zero_grad();total=0.
        for start in range(0,len(items),4):
            batch=items[start:start+4]
            target=torch.tensor([contexts[i]['questions'][j]['answer_id'] for i,j in batch],device=device)
            logits=query_logits(model,bank,contexts,batch)
            loss: Float[torch.Tensor, ""] = F.cross_entropy(logits.float(),target)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
            (loss*len(batch)/len(items)).backward();total+=float(loss.detach())*len(batch)/len(items)
        norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
        optimizer.step()
        record={'step':step,'answer_nll':total,'preclip_gradient_norm':float(norm),'question_presentations':step*len(items)}
        history.append(record)
        if step in (1,2,4) or step%16==0:
            atomic_json(output/'training-history.json',history);progress({'phase':'training',**record})
        if step in (16,32,64,96,128) or step==max_steps:
            entry={'step':step,'train':evaluate(model,bank,contexts,'train'),'val':evaluate(model,bank,contexts,'val')}
            milestones.append(entry);atomic_json(output/'milestones.json',milestones)
            progress({'phase':'milestone','step':step,'train_correct':entry['train']['correct'],'train_questions':entry['train']['questions'],'val_correct':entry['val']['correct']})
            perfect=perfect+1 if entry['train']['correct']==entry['train']['questions'] else 0
            if perfect==2:stop='two_perfect_train_checks';break
    if not history:raise RuntimeError('No optimizer update completed')
    save_file({n:p.detach().cpu().contiguous() for n,p in model.named_parameters() if p.requires_grad},str(output/'readout-final.safetensors'))
    atomic_json(output/'training-history.json',history)
    return {'steps':history[-1]['step'],'stop_reason':stop,'trainable_names':names,'trainable_parameters':sum(p.numel() for p in parameters),'milestones':milestones}


@app.function(image=image,gpu='A100-40GB',cpu=2,memory=32768,volumes=volumes,
              timeout=900,retries=0,max_containers=1,single_use_containers=True)
def repair(request,parent,dataset_digest):
    started=time.time();allocation,output=claim(request,'fixed-readout',.25)
    summary={'complete':False,'max_gpu_seconds':900}
    def progress(record):
        summary.update(record);atomic_json(output/'live-progress.json',summary);artifacts.commit();print(json.dumps(record),flush=True)
    try:
        path=Path(parent['path']);verify_inference_checkpoint(path,parent['sha256'])
        contexts=checked_data(path,dataset_digest,validator=validate)
        model=load_model(str(path),diagnostic_config(path,128),dtype=torch.float32).cuda().eval()
        for p in model.parameters():p.requires_grad_(False)
        bank=[]
        for i,c in enumerate(contexts):
            ids=torch.tensor([c['prefix_ids']],device='cuda')
            bank.append(cpu_snapshot(model.prefill(ids).state))
            if (i+1)%16==0:progress({'phase':'snapshotting','contexts_complete':i+1,'contexts_total':len(contexts)})
        digest=bank_digest(bank)
        torch.save(bank,output/'fixed-prefix-states.pt')
        # Confirm splitting prefill introduces neither a new persistent prefix nor a scoring shift.
        with torch.no_grad():
            q=contexts[0]['questions'][0];ids=torch.tensor([q['prompt_input_ids']],device='cuda')
            full=model.prefill(ids).logits[:,-1]
            state=pack_states([bank[0]],'cuda');suffix=ids[:,len(contexts[0]['prefix_ids']):]
            split=model(suffix,state=state,use_cache=True,prepend_memory_tokens=False,logits_to_keep=1).logits[:,-1]
            torch.testing.assert_close(full,split,atol=1e-4,rtol=1e-4)
            parity=float((full-split).abs().max())
        baseline={s:evaluate(model,bank,contexts,s) for s in ('train','val','test')}
        atomic_json(output/'baseline.json',baseline)
        atomic_json(output/'design.json',{'parent':parent,'source_sha256':allocation.source_sha256,'dataset_sha256':dataset_digest,
            'bank_sha256':digest,'native_split_max_logit_delta':parity,'max_steps':128,'lr':3e-4,'batch_questions':8,'microbatch':4,
            'objective':'full-vocabulary first-answer-token NLL','fixed':'prefix KV and fast weights reset each query, no question-time writes',
            'scope':'readout repair under fixed-state execution, not end-to-end generation'})
        progress({'phase':'baseline','train_correct':baseline['train']['correct'],'test_correct':baseline['test']['correct']})
        training=train_reader(model,bank,contexts,output,progress,started+600)
        final={s:evaluate(model,bank,contexts,s) for s in ('train','val','test')}
        final['test_reads_off']=evaluate(model,bank,contexts,'test',scale=0.)
        final['test_swapped_weights']=evaluate(model,bank,contexts,'test',swap=True)
        if bank_digest(bank)!=digest:raise ValueError('Snapshot bank mutated')
        verify_parent_tensors(model,path,frozen_only=True);verify_inference_checkpoint(path,parent['sha256'])
        result={'baseline':baseline,'training':training,'final':final,'bank_unchanged':True,'frozen_parameters_unchanged':True}
        atomic_json(output/'results.json',result);atomic_json(output/'contexts.json',contexts)
        atomic_json(output/'artifact-manifest.json',{p.name:file_sha256(p) for p in output.iterdir() if p.is_file()})
        summary.update(complete=True,steps=training['steps'],stop_reason=training['stop_reason'],train_correct=final['train']['correct'],
                       val_correct=final['val']['correct'],test_correct=final['test']['correct'],bank_unchanged=True,parent_unchanged=True)
        return summary
    except Exception as error:summary['error']=repr(error);raise
    finally:persist_summary(output,summary,started)
