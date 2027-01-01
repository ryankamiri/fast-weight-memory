"""Fixed-checkpoint gold/EOS parity across actual training and inference paths."""
import hashlib
import json
from pathlib import Path
import time
import modal
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from architectures.taal.qwen.configuration import TaalQwen3Config
from data.dataloader import CausalLMCollator
from evaluation.models import load_model
from evaluation.storage import atomic_json,file_sha256
from scripts.cloud_training import CloudRun
from scripts.modal_batching_pilots import initial_checkpoint_source
from scripts.modal_training import artifacts,executions,image,prepare_workspace,volumes
from training.checkpoint_storage import checkpoint_metadata
from training.config import CausalLMLossConfig
from training.engine import forward_batch
from training.train import configure_trainable_parameters
from utils.precision import precision_context

app=modal.App('taal-babilong-fixed-eos-parity',include_source=False)

def token_metrics(logits,targets):
    scores=logits.detach().float();values,ids=scores.topk(min(5,scores.shape[-1]),dim=-1)
    return {'expected_token_ids':targets.tolist(),'predicted_token_ids':scores.argmax(-1).tolist(),
        'token_nll':F.cross_entropy(scores,targets,reduction='none').tolist(),
        'top5_ids':ids.tolist(),'top5_logits':values.tolist(),'gold_logits':scores.gather(-1,targets[:,None]).flatten().tolist(),
        'target_ranks':((scores > scores.gather(-1,targets[:,None])).sum(-1)+1).tolist(),
        'target_probabilities':scores.softmax(-1).gather(-1,targets[:,None]).flatten().tolist(),
        'finite':bool(torch.isfinite(scores).all())}

def diagnose(model,tokenizer,rows,output,deadline,save_logits=False):
    output.mkdir(parents=True,exist_ok=True);device=next(model.parameters()).device
    collate=CausalLMCollator(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id);records=[];loss=CausalLMLossConfig(reduction='example_mean',eos_weight=1.0)
    configure_trainable_parameters(model,'taal_only');model.gradient_checkpointing_enable()
    initial={name:p.detach().clone()for name,p in model.named_parameters()if p.requires_grad}
    def persist_logits(item, logits):
        if save_logits:
            name=hashlib.sha256(item['example_id'].encode()).hexdigest()[:24]+'.pt'
            path=output/'logits'/item['mode']/name
            path.parent.mkdir(parents=True,exist_ok=True)
            torch.save(logits.detach().float().cpu(),path)
            item.update(logits_path=str(path.relative_to(output)),logits_sha256=file_sha256(path))
    for mode,size in [('train-b4',4),('eval-b1',1),('eval-b4',4),('cached-gold-b1',1)]:
        model.train(mode=='train-b4')
        for start in range(0,len(rows),size):
            if time.time()>=deadline:return {'complete':False,'records':len(records)}
            batch_started=time.perf_counter()
            selected=rows[start:start+size];batch={k:v.to(device)for k,v in collate(selected).items()}
            with precision_context(device,'fp32'),torch.set_grad_enabled(mode=='train-b4'):
                flags={'tf32_matmul':torch.backends.cuda.matmul.allow_tf32,'tf32_cudnn':torch.backends.cudnn.allow_tf32,'dtype':str(next(model.parameters()).dtype),'grad_enabled':torch.is_grad_enabled()}
                if mode=='cached-gold-b1':
                    row=selected[0];prompt=torch.tensor([row['prompt_input_ids']],device=device);targets=torch.tensor(row['input_ids'][len(row['prompt_input_ids']):],device=device)
                    result=model.prefill(prompt);logits=[result.logits[0,-1]]
                    for token in targets[:-1]:
                        result=model(token.reshape(1,1),state=result.state,use_cache=True,logits_to_keep=1);logits.append(result.logits[0,-1])
                    item=token_metrics(torch.stack(logits),targets);item.update(mode=mode,example_id=row['example_id'],padding=0,precision=flags);persist_logits(item,torch.stack(logits));records.append(item)
                else:
                    captured=[]
                    handle=model.model.register_forward_hook(lambda module,args,result:captured.append(result.last_hidden_state))
                    try:result=forward_batch(model,batch,loss)
                    finally:handle.remove()
                    if len(captured)!=1:raise ValueError('Expected one backbone forward')
                    explicit=[]
                    for index,row in enumerate(selected):
                        labels=batch['labels'][index,1:];positions=(labels!=-100).nonzero().flatten();targets=labels[positions]
                        logits=model.lm_head(captured[0][index,positions]);item=token_metrics(logits,targets);explicit.append(sum(item['token_nll'])/len(item['token_nll']))
                        item.update(mode=mode,example_id=row['example_id'],padding=batch['input_ids'].shape[1]-len(row['input_ids']),precision=flags);persist_logits(item,logits);records.append(item)
                    for item in records[-len(selected):]:item.update(batch_model_loss=float(result.loss.detach()),batch_explicit_loss=sum(explicit)/len(explicit),loss_backend='Liger fused CE'if device.type=='cuda'else'CPU explicit CE')
                    del captured,result
            if device.type=='cuda':torch.cuda.synchronize(device)
            for item in records[-len(selected):]:item['batch_wall_seconds']=time.perf_counter()-batch_started
            atomic_json(output/'records.json',records);artifacts.commit()
    unchanged=all(torch.equal(initial[name],p.detach())for name,p in model.named_parameters()if name in initial)
    if not unchanged:raise ValueError('Diagnostic changed parameters')
    return {'complete':len(records)==4*len(rows),'records':len(records),'parameters_unchanged':unchanged,'optimizer_updates':0}

@app.function(image=image,gpu='A100-40GB',cpu=2,memory=32768,volumes=volumes,timeout=900,retries=0,single_use_containers=True,max_containers=1)
def evaluate(request,checkpoint,metadata_sha256,dataset,manifest_sha256,device='cuda'):
    run=CloudRun(**request)
    if run.hours!=.25 or run.attempts!=1:raise ValueError('One15minute allocation only')
    if not executions.put('babi-eos-parity:'+run.name,modal.current_function_call_id(),skip_if_exists=True):raise ValueError('Already attempted')
    started=time.time();output=Path('output')/run.name;summary={'complete':False}
    try:
        prepare_workspace(run);parent=initial_checkpoint_source(checkpoint,metadata_sha256,run.name);metadata=checkpoint_metadata(parent)
        config=TaalQwen3Config.from_pretrained(parent,local_files_only=True)
        if metadata['progress']['step']!=2048 or config.memory_chunk_size!=8 or config.execution_precision!='fp32' or config.working_memory_size!=128 or config.attention_dropout!=0:raise ValueError('Expected2048 C8 FP32')
        source=Path(dataset)
        if file_sha256(source/'manifest.json')!=manifest_sha256:raise ValueError('Manifest changed')
        manifest=json.loads((source/'manifest.json').read_text())
        if file_sha256(source/'train.jsonl')!=manifest['files']['train']['sha256']:raise ValueError('Training rows changed')
        rows=[json.loads(l)for l in(source/'train.jsonl').read_text().splitlines()][:8]
        if len(rows)!=8:raise ValueError('Expected first8 training rows')
        tokenizer=AutoTokenizer.from_pretrained(parent,local_files_only=True)
        for row in rows:
            if tokenizer.encode(row['prompt'],add_special_tokens=False)!=row['prompt_input_ids'] or row['labels'][-1]!=tokenizer.eos_token_id:raise ValueError('Prompt/EOS mismatch')
        output.mkdir(parents=True,exist_ok=True);atomic_json(output/'request.json',{'run':request,'checkpoint':str(parent),'metadata_sha256':metadata_sha256,'manifest_sha256':manifest_sha256,'rows':[r['example_id']for r in rows],'soft_seconds':780,'hard_seconds':900,'reservation_usd':1,'no_optimizer_updates':True})
        model=load_model(str(parent),config,dtype=torch.float32).to(device)
        summary.update(diagnose(model,tokenizer,rows,output,started+780))
        return summary
    finally:
        summary['wall_seconds']=time.time()-started;atomic_json(output/'summary.json',summary);artifacts.commit()
