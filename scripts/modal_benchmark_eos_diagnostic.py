"""Matched original versus explicit answer-cue benchmark initiation diagnostic."""
from dataclasses import replace
import json
import hashlib
from pathlib import Path
import time

import modal
import torch
from transformers import AutoTokenizer

from architectures.taal.qwen.configuration import TaalQwen3Config
from evaluation.models import load_model
from evaluation.shared.backends import QwenBackend
from evaluation.shared.benchmarks import make_benchmark
from evaluation.shared.contracts import Prompt
from evaluation.shared.runner import run as evaluate_examples
from evaluation.storage import atomic_json,ensure_manifest,read_results
from scripts.cloud_training import CloudRun
from scripts.modal_batching_pilots import initial_checkpoint_source,TimedAudit
from scripts.modal_external_retrieval_panel import stage_panel
from scripts.modal_training import artifacts,cache,executions,image,prepare_workspace,volumes
from scripts.retrieval_parallel_audit import load_baseline
from training.checkpoint_storage import checkpoint_metadata

app=modal.App('taal-benchmark-answer-cue-diagnostic',include_source=False)


def prepared_conditions(benchmark,rows,tokenizer):
    originals=[benchmark.prepare(row,tokenizer)for row in rows[:4]]
    suffix=tuple(tokenizer.encode('\nAnswer:',add_special_tokens=False))
    adapted=[replace(e,prompt=Prompt(e.prompt.token_ids+suffix,e.prompt.persistent_prefix_length),
                     metadata=e.metadata|{'prompt_adaptation':'Append tokenized newline Answer:; separate adapted protocol'})for e in originals]
    return {'original':originals,'answer_cue':adapted}


def distribution(logits,token_id):
    scores=logits.float();return {'token_id':token_id,'rank':int((scores>scores[token_id]).sum())+1,
        'log_probability':float(scores.log_softmax(-1)[token_id]),'logit':float(scores[token_id])}


class InitiationBackend(QwenBackend):
    def generate(self,example_id,prompt,output,seed,save_traces):
        captured=[]
        def capture(module,args,result):
            if not captured:captured.append(result[0,-1].detach().float().cpu())
        handle=self.model.lm_head.register_forward_hook(capture)
        try:prediction=super().generate(example_id,prompt,output,seed,save_traces)
        finally:handle.remove()
        if len(captured)!=1:raise ValueError('Missing first generation logits')
        self.first_logits[example_id]=captured[0]
        if prediction.generated_token_ids[0]!=int(captured[0].argmax()):
            raise ValueError('Captured logits do not predict actual first generated token')
        return prediction


@app.function(image=image,gpu='A100-40GB',cpu=2,memory=32768,volumes=volumes,
              timeout=1200,retries=0,single_use_containers=True,max_containers=1)
def evaluate(request,checkpoint,metadata_sha256,dataset,manifest_sha256,device='cuda'):
    run=CloudRun(**request)
    if run.hours!=1/3 or run.attempts!=1:raise ValueError('One20-minute allocation only')
    if not executions.put('benchmark-eos:'+run.name,modal.current_function_call_id(),skip_if_exists=True):
        raise ValueError('Already attempted')
    started=time.time();output=Path('output')/run.name;summary={'complete':False,'conditions':{},'planned_generations':32}
    try:
        prepare_workspace(run);parent=initial_checkpoint_source(checkpoint,metadata_sha256,run.name)
        metadata=checkpoint_metadata(parent);config=TaalQwen3Config.from_pretrained(parent,local_files_only=True)
        if metadata['progress']['step']!=1408 or config.execution_precision!='fp32' or config.memory_chunk_size!=8 or config.working_memory_size!=128:
            raise ValueError('Expected1408 FP32 C8 KV128')
        output.mkdir(parents=True,exist_ok=True);panels,manifest=stage_panel(dataset,output/'dataset',manifest_sha256)
        tokenizer=AutoTokenizer.from_pretrained(parent,local_files_only=True)
        benchmarks={name:make_benchmark({'name':name,'task':manifest['panels'][name]['task']})for name in panels}
        conditions={name:prepared_conditions(benchmarks[name],rows,tokenizer)for name,rows in panels.items()}
        maximum=max(len(e.prompt.token_ids)+manifest['panels'][name]['max_new_tokens']for name,groups in conditions.items()for examples in groups.values()for e in examples)
        full_window=max(4096,maximum)
        ensure_manifest(output/'request.json',{'run':request,'checkpoint':str(parent),'metadata_sha256':metadata_sha256,
            'panel_manifest_sha256':manifest_sha256,'selection':'First4rows each frozen16-row panel; no success selection',
            'adaptation':'Original prompt token IDs unchanged; adapted appends encode(newline Answer:) without retokenizing prefix',
            'full_attention_window':full_window,'trained_window':128,'planned_generations':32,'save_traces':True,
            'gold_probe':'Both bare and leading-space gold strings; first-token ranks are not whole-answer probability or credit',
            'hard_seconds':1200,'reservation_usd':1.5})
        stop=TimedAudit(started+1140)
        for mode in ['full-attention','trained']:
            parity_requests=[]
            if stop.stopped():break
            if mode=='trained':
                model=load_model(str(parent),config,dtype=torch.float32).to(device).eval()
                provenance={'checkpoint':str(parent),'tokenizer':str(parent),'checkpoint_sha256':metadata['files']['model.safetensors'],
                    'metadata_sha256':metadata_sha256,'source_sha256':run.source_sha256,'precision':'fp32'}
            else:
                model,baseline_tokenizer,provenance=load_baseline('u_full',torch.device(device),output/'full-attention/baseline',
                    {'prompt_input_ids':list(conditions['ruler']['original'][0].prompt.token_ids)},'fp32')
                if baseline_tokenizer.encode('\nAnswer:',add_special_tokens=False)!=tokenizer.encode('\nAnswer:',add_special_tokens=False):raise ValueError('Tokenizer differs')
                model.config.teacher_window_size=full_window;model.config.student_window_size=full_window
                provenance=provenance|{'attention_window':full_window}
            try:
                for name,groups in conditions.items():
                    for condition,examples in groups.items():
                        if stop.stopped():break
                        if mode=='full-attention' and any(len(e.prompt.token_ids)+manifest['panels'][name]['max_new_tokens']>model.config.teacher_window_size for e in examples):raise ValueError('Full context would evict')
                        backend=InitiationBackend(model,tokenizer,provenance,{'max_new_tokens':manifest['panels'][name]['max_new_tokens'],'do_sample':False})
                        backend.first_logits={}
                        dest=output/mode/name/condition
                        result=evaluate_examples(backend,benchmarks[name],examples,dest,
                            dataset_identity={'sha256':manifest['files'][name]['sha256'],'revision':manifest['panels'][name]['revision'],'split':'frozen-first4'},
                            seed=42,save_traces=True,should_stop=stop.stopped,generation_batch_size=1)
                        diagnostic=[]
                        for e in examples:
                            if e.example_id not in backend.first_logits:continue
                            logits=backend.first_logits[e.example_id];eos=distribution(logits,tokenizer.eos_token_id)
                            row={'example_id':e.example_id,'top1':int(logits.argmax()),'eos':eos,'gold_variants':[]}
                            for answer in e.references:
                                for form in [answer,' '+answer]:
                                    ids=tokenizer.encode(form,add_special_tokens=False)
                                    row['gold_variants'].append({'text':form,'token_ids':ids,'first':distribution(logits,ids[0]),
                                        'gold_minus_eos_logit':float(logits[ids[0]]-logits[tokenizer.eos_token_id])})
                            diagnostic.append(row)
                        atomic_json(dest/'first-token-diagnostics.json',diagnostic)
                        if mode=='trained' and condition=='original' and examples[0].example_id in backend.first_logits:
                            parity_requests.append((dest,examples[0],backend.first_logits[examples[0].example_id]))
                        preds=read_results(dest/'predictions.jsonl','example_id')
                        summary['conditions'][f'{mode}/{name}/{condition}']={'complete':result is not None,'completed':len(preds),'scores':result}
                        atomic_json(output/'summary.json',summary);artifacts.commit()
                for dest,e,cached in parity_requests:
                    probe={'example_id':e.example_id,'prompt_ids_sha256':hashlib.sha256(json.dumps(list(e.prompt.token_ids)).encode()).hexdigest(),
                        'checkpoint_metadata_sha256':metadata_sha256,'execution_precision':config.execution_precision,
                        'full_forward_mode':'train mode, no_grad, use_cache=False, logits_to_keep=1; no optimizer/backward',
                        'cached_mode':'Actual eval-mode generation prefill, default execution_block_size=KV128',
                        'attention_dropout':getattr(config,'attention_dropout',None)}
                    if stop.stopped():
                        probe['status']='not_run_deadline'
                    else:
                        try:
                            if getattr(config,'attention_dropout',0)!=0:raise ValueError('Nonzero dropout prevents same-token comparison')
                            ids=torch.tensor([e.prompt.token_ids],device=device)
                            model.train()
                            with torch.no_grad():full=model(ids,use_cache=False,logits_to_keep=1).logits[0,-1].float().cpu()
                            model.eval()
                            if not bool(torch.isfinite(full).all() and torch.isfinite(cached).all()):
                                probe.update(status='nonfinite',full_finite=bool(torch.isfinite(full).all()),cached_finite=bool(torch.isfinite(cached).all()))
                            else:
                                gold=tokenizer.encode(' '+e.references[0],add_special_tokens=False)[0];eos_id=tokenizer.eos_token_id
                                probe.update(status='completed',tokens=len(e.prompt.token_ids),max_abs=float((full-cached).abs().max()),
                                    mean_abs=float((full-cached).abs().mean()),cached_top1=int(cached.argmax()),full_top1=int(full.argmax()),
                                    cached_eos=distribution(cached,eos_id),full_eos=distribution(full,eos_id),
                                    cached_gold=distribution(cached,gold),full_gold=distribution(full,gold),
                                    cached_gold_minus_eos=float(cached[gold]-cached[eos_id]),full_gold_minus_eos=float(full[gold]-full[eos_id]))
                        except Exception as error:
                            model.eval();probe.update(status='error',error_type=type(error).__name__,error=str(error))
                    atomic_json(dest/'same-token-full-vs-cached.json',probe)
                    artifacts.commit()
            finally:
                del model
                if torch.device(device).type=='cuda':torch.cuda.empty_cache()
        summary['complete']=len(summary['conditions'])==8 and all(r['complete'] and r['completed']==4 for r in summary['conditions'].values())
        return summary
    finally:
        summary['wall_seconds']=time.time()-started;output.mkdir(parents=True,exist_ok=True);atomic_json(output/'summary.json',summary);artifacts.commit();cache.commit()
