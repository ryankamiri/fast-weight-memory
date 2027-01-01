"""Bounded independent reader of frozen pre-question fast weights."""
import json
import math
from pathlib import Path
import time
import modal
from jaxtyping import Float, Int
import torch
from evaluation.storage import atomic_json,file_sha256
from evaluation.models import load_model
from evaluation.legacy.taal.independent_reader import capture_features,state_gram,fit_reader,prediction_metrics,validate_design
from scripts.modal_binding_lora import verify_inference_checkpoint,diagnostic_config
from scripts.modal_training import image as base_image,ROOT,artifacts,volumes
from scripts.modal_matched_memory import claim,persist_summary

DATA=ROOT/'experiment_results/taal/79_independent_reader_2026-12-11/dataset'
image=base_image.add_local_dir(DATA,'/reader-data')
app=modal.App('taal-independent-reader-dec11',include_source=False)


def checked_data(parent,digest,data=Path('/reader-data'),validator=validate_design):
    if file_sha256(data/'manifest.json')!=digest:raise ValueError('Manifest changed')
    manifest=json.loads((data/'manifest.json').read_text())
    if file_sha256(data/'contexts.json')!=manifest['contexts_sha256']:raise ValueError('Dataset changed')
    for name,sha in manifest['tokenizer_files'].items():
        if file_sha256(parent/name)!=sha:raise ValueError('Tokenizer changed: '+name)
    contexts=json.loads((data/'contexts.json').read_text())
    validator(contexts)
    return contexts


def run_probe(model,contexts,output,progress,deadline):
    device=next(model.parameters()).device
    def check():
        if time.time()>deadline:raise TimeoutError('Diagnostic cap reached')
    groups={}
    for i,c in enumerate(contexts):
        key=(len(c['prefix_ids']),math.ceil((max(b for a,b in c['fact_spans'])+8)/8)*8)
        groups.setdefault(key,[]).append(i)
    features: dict[str, Float[torch.Tensor, "N L P"]] = {}
    done=0
    for indices in groups.values():
        for start in range(0,len(indices),4):
            check()
            idx=indices[start:start+4]
            batch=capture_features(model,[contexts[i] for i in idx])
            for stage,x in batch.items():
                if not torch.isfinite(x).all():raise FloatingPointError('Nonfinite features')
                if stage not in features:features[stage]=torch.empty((len(contexts),*x.shape[1:]),dtype=x.dtype)
                features[stage][idx]=x
            done+=len(idx)
            progress({'phase':'extracting','contexts_complete':done,'contexts_total':len(contexts)})
    torch.save(features,output/'fast-weight-features.pt')
    labels: Int[torch.Tensor, "N 2"] = torch.tensor([c['labels'] for c in contexts])
    train=[i for i,c in enumerate(contexts) if c['split']=='train']
    test=[i for i,c in enumerate(contexts) if c['split']=='test']
    result={'readers':{},'feature_shapes':{s:list(x.shape) for s,x in features.items()}}
    for stage,x in features.items():
        check()
        gram: Float[torch.Tensor, "N N"]
        gram,scales=state_gram(x,train,device)
        torch.save({'gram':gram,'layer_scales':scales},output/f'{stage}-kernel.pt')
        result['readers'][stage]=fit_reader(gram,labels,contexts)
        progress({'phase':'reader-fit','stage':stage,'test':result['readers'][stage]['splits']['test']})
    oracle: Float[torch.Tensor, "N 1 16"] = (
        torch.nn.functional.one_hot(labels, 8).double().flatten(1).unsqueeze(1)
    )
    gram,_=state_gram(oracle,train)
    result['oracle_binding']=fit_reader(gram,labels,contexts)
    candidate: Int[torch.Tensor, "N 2"] = torch.tensor([c['value_pair'] for c in contexts])
    result['candidate_set_only']=prediction_metrics(candidate,labels,contexts,test)
    result['no_state']=prediction_metrics(torch.zeros_like(labels),labels,contexts,test)
    native: Int[torch.Tensor, "N 2"] = torch.full_like(labels,-1)
    native_tokens=[]
    questions=[(i,j,q) for i in test for j,q in enumerate(contexts[i]['questions'])]
    groups={}
    for row in questions:groups.setdefault(len(row[2]['prompt_input_ids']),[]).append(row)
    done=0
    for rows in groups.values():
        for start in range(0,len(rows),4):
            check()
            batch=rows[start:start+4]
            ids: Int[torch.Tensor, "B S"] = torch.tensor(
                [q["prompt_input_ids"] for i, j, q in batch], device=device
            )
            with torch.inference_mode():pred=model.prefill(ids).logits[:,-1].argmax(-1).cpu().tolist()
            for (i,j,q),token in zip(batch,pred):
                mapping={r['answer_id']:contexts[i]['labels'][k] for k,r in enumerate(contexts[i]['questions'])}
                native[i,j]=mapping.get(token,-1)
                native_tokens.append({'context_id':contexts[i]['id'],'query_index':j,'predicted_token':token,'target_token':q['answer_id']})
            done+=len(batch)
            progress({'phase':'native-evaluation','questions_complete':done,'questions_total':len(questions)})
    result['native']=prediction_metrics(native,labels,contexts,test)
    result['native_tokens']=native_tokens
    atomic_json(output/'results.json',result)
    atomic_json(output/'contexts.json',contexts)
    return result


@app.function(image=image,gpu='A100-40GB',cpu=2,memory=32768,volumes=volumes,
              timeout=900,retries=0,max_containers=1,single_use_containers=True)
def diagnose(request,parent,dataset_digest):
    started=time.time()
    allocation,output=claim(request,'independent-reader',.25)
    summary={'complete':False,'max_gpu_seconds':900,'no_model_training':True}
    try:
        path=Path(parent['path'])
        verify_inference_checkpoint(path,parent['sha256'])
        contexts=checked_data(path,dataset_digest)
        atomic_json(output/'design.json',{'parent':parent,'source_sha256':allocation.source_sha256,
            'dataset_manifest_sha256':dataset_digest,'reader':'kernel ridge, validation-selected linear or RBF',
            'features':'committed fast MLP weights only, no query, KV, convolution or momentum',
            'split':'disjoint unordered value pairs and record names, both assignments and fact orders',
            'query':'privileged A/B semantic selector','scoring':'first answer-token argmax'})
        model=load_model(str(path),diagnostic_config(path,128),dtype=torch.float32).cuda().eval()
        def progress(record):
            summary.update(record)
            atomic_json(output/'live-progress.json',summary)
            artifacts.commit()
            print(json.dumps(record),flush=True)
        result=run_probe(model,contexts,output,progress,started+840)
        verify_inference_checkpoint(path,parent['sha256'])
        summary.update(complete=True,parent_unchanged=True,native=result['native'],
                       reader_test={s:r['splits']['test'] for s,r in result['readers'].items()})
        atomic_json(output/'artifact-manifest.json',{p.name:file_sha256(p) for p in output.iterdir() if p.is_file()})
        return summary
    except Exception as error:
        summary['error']=repr(error)
        raise
    finally:persist_summary(output,summary,started)
