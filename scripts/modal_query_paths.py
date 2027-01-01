"""Read-only conversational retrieval and paired gradient diagnostics."""
import json
import time
from pathlib import Path
import modal
import torch
from transformers import AutoTokenizer
from evaluation.models import load_model
from evaluation.storage import atomic_json, file_sha256
from evaluation.legacy.taal.selection_acquisition import initialize_arm, logits_for, NativeFeatures
from scripts.modal_pair_coverage import image, volumes, claim, artifacts, persist_summary, measure
from scripts.modal_binding_lora import diagnostic_config, verify_inference_checkpoint

app = modal.App('taal-query-train-grad-dec11', include_source=False)


@app.function(image=image, cpu=1, timeout=120, retries=0)
def preflight():
    from scripts.cloud_training import source_fingerprint
    from scripts.modal_training import ROOT
    return source_fingerprint(ROOT)


def group(name):
    if 'query_' in name:
        return 'query'
    if 'projection_out' in name:
        return 'output'
    if 'residual_gate' in name:
        return 'gate'
    if 'memory_mlp' in name:
        return 'mlp'
    if 'neural_memory' in name:
        return 'writer'
    return 'input_and_persistent'


def compare(names, ga, gb):
    # Sum squared norms and inner products before computing module ratios.
    sums = {}
    for name, a, b in zip(names, ga, gb, strict=True):
        stats = torch.stack([a.square().sum(), b.square().sum(), (a*b).sum(), (a+b).square().sum()])
        g = group(name)
        sums[g] = sums.get(g, 0) + stats
    sums['all'] = sum(sums.values())
    result = {}
    for k, stats in sums.items():
        u, v, dot, w = stats.tolist()
        a, b = u**.5, v**.5
        result[k] = dict(a=a,b=b,cos=dot/(a*b) if a*b else None,
                         ratio=w**.5/(a+b) if a+b else None)
    return result


def gradients(model, c):
    model.train()
    params = {k:v for k,v in model.named_parameters() if v.requires_grad}
    scores = logits_for(model,[c],[(0,0),(0,1)]).float()
    answers = [q['answer_id'] for q in c['questions']]
    pair = scores[:,answers]
    losses = {'total':scores.logsumexp(1)-pair.diagonal(),
              'selection':pair.logsumexp(1)-pair.diagonal()}
    result = {}
    for j in (0,1):
        grads = {k:torch.autograd.grad(v[j],tuple(params.values()),retain_graph=True,
                                      materialize_grads=True) for k,v in losses.items()}
        grads['mass'] = [a-b for a,b in zip(grads['total'],grads['selection'])]
        if j==0:
            first = grads
        else:
            result = {k:compare(params,first[k],grads[k]) for k in grads}
    model.eval()
    for k in ('writer','mlp','query','output'):
        assert min(result['total'][k]['a'], result['total'][k]['b'])>0, k
    return dict(id=c['id'],metrics=result)


@torch.no_grad()
def independent(model, cs, capture=False):
    features = []
    def forward(items):
        if not capture:
            return logits_for(model,cs,items)
        with NativeFeatures(model) as probe:
            out = logits_for(model,cs,items)
        features.append(probe.stacked())
        return out
    metrics = measure(cs,'test',forward)
    if capture:
        features = {k:torch.cat([v[k] for v in features]) for k in features[0]}
    return metrics,features


@torch.no_grad()
def dialogue(model, cs, tok, announce):
    dev = next(model.parameters()).device
    enc = lambda s: tok.encode(s,add_special_tokens=False)
    join = enc(',')
    period = enc('.')
    out = []
    for mode in ('sequential','joint'):
        todo = [(c,i,j,gold) for c in cs for i in (0,1) for j in (0,1)
                for gold in (False,True) if (mode=='sequential' and (not gold or i!=j))
                or (mode=='joint' and i!=j and not gold)]
        for start in range(0,len(todo),4):
            batch = todo[start:start+4]
            first,rest,targets = [],[],[]
            for c,i,j,gold in batch:
                a,b = [c['questions'][k] for k in (i,j)]
                p = c['prefix_ids']
                targets.append([a['answer_id'],b['answer_id']])
                if mode=='sequential':
                    first.append(a['prompt_input_ids'])
                    rest.append(period+b['prompt_input_ids'][len(p):])
                else:
                    x,y = c['key_names'][i],c['key_names'][j]
                    first.append(p+enc(f'\nWhat are the special magic words for {x} and {y}, in that order? The two words, separated by a comma, are'))
                    rest.append(join)
            pred = model.prefill(torch.tensor(first,device=dev))
            t1 = pred.logits[:,-1].argmax(-1).tolist()
            follow = [[targets[k][0] if row[3] else t1[k]]+rest[k] for k,row in enumerate(batch)]
            nxt = model.prefill(torch.tensor(follow,device=dev),state=pred.state,prepend_memory_tokens=False)
            t2 = nxt.logits[:,-1].argmax(-1).tolist()
            for k,(c,i,j,gold) in enumerate(batch):
                out.append(dict(id=c['id'],mode=mode,order=[i,j],gold=gold,target=targets[k],
                                tokens=[t1[k],t2[k]],feedback=follow[k][0],suffix=first[k][len(c['prefix_ids']):],
                                continuation=follow[k],decoded=[tok.decode([t]) for t in (t1[k],t2[k])]))
            if start%32==0:
                announce(mode,len(out))
    return out


@app.function(image=image,gpu='A100-40GB',cpu=2,memory=32768,volumes=volumes,
              timeout=900,retries=0,max_containers=2,single_use_containers=True)
def diagnose(request, parents, branch):
    start = time.time()
    run, dest = claim(request,'query-paths',.25)
    summary = dict(complete=False,branch=branch,source=run.source_sha256)
    def progress(phase,count):
        summary.update(phase=phase,count=count)
        atomic_json(dest/'progress.json',summary)
        artifacts.commit()
        print(json.dumps(summary),flush=True)
    try:
        assert branch in ('dialogue','mechanism')
        for arm in ('sparse','rotating'):
            summary['arm'] = arm
            spec = parents[arm]
            src = Path(spec['path'])
            path = src/'step-512'
            meta = verify_inference_checkpoint(path,spec['meta'])
            assert meta['progress']['step']==512 and meta['design']['arm']==arm
            for name in ('contexts','results'):
                assert file_sha256(src/(name+'.json'))==spec[name]
            cs = json.loads((src/'contexts.json').read_text())
            ref = json.loads((src/'results.json').read_text())
            assert meta['design']==ref['design']
            test = [c for c in cs if c['split']=='test']
            sample = [c for c in cs if c['id'] in spec['sample']]
            assert len(test)==32 and len(sample)==8
            tok = AutoTokenizer.from_pretrained(path,local_files_only=True)
            for window in ([128] if branch=='dialogue' else [128,512]):
                model = load_model(str(path),diagnostic_config(path,window),dtype=torch.float32)
                initialize_arm(model,'b16')
                model.cuda().eval()
                tag = f'{arm}-{window}'
                scores,features = independent(model,test,branch=='mechanism')
                if window==128:
                    assert [(t['id'],t['token']) for t in scores['tokens']]==[(t['id'],t['token']) for t in ref['final']['test']['tokens']]
                atomic_json(dest/(tag+'-independent.json'),scores)
                progress(tag+'-independent',len(scores['tokens']))
                if branch=='dialogue':
                    rows = dialogue(model,test,tok,progress)
                    atomic_json(dest/(tag+'-dialogue.json'),rows)
                else:
                    torch.save(features,dest/(tag+'-features.pt'))
                    rows = []
                    for c in sample:
                        rows.append(gradients(model,c))
                        atomic_json(dest/(tag+'-gradients.json'),rows)
                        if len(rows) in (1,4,8):
                            progress(tag+'-gradients',len(rows))
                del model
                torch.cuda.empty_cache()
        summary.update(complete=True,phase='completed')
        return summary
    except Exception as exc:
        summary['error']=repr(exc)
        raise
    finally:
        persist_summary(dest,summary,start)
