"""Fixed exposure A/J pilots. Each checkpoint belongs to a separate fresh adapter."""
import json
import time
from pathlib import Path

import modal
import torch
from scripts.legacy.qwen_pilots import modal_gated_hybrid as g

p = g.p
NAME = 'taal-paired-aj-116'
LOCAL = p.ROOT / 'experiment_results/taal/116_paired_aj'
app = modal.App(NAME, include_source=False)
CYCLES = [[0,1,3,4,6,7],[0,1,3,2,5,4],[3,5,1,0,2,4],[4,1,5,2,0,3]]
# Use distinct training edge sets.
PASSES = [216,80,56,56,48,32]
RATES = [1,3,6]
TIMEOUT = 1550
RATE = .00066972

def schedule(seed):
    return [(n,j) for n,count in enumerate(PASSES,1) for offset in range(0,count,4)
            for j in g.batches(seed,n,offset)]

def settings(arm,graph,seed,rate):
    assert arm in ('A','J') and rate in RATES and graph in range(4)
    assert seed in ((316,) if graph==0 else (416,516))
    cfg = dict(g.config(arm,42),seed=seed)
    return dict(config=cfg,graph=graph,cycle=CYCLES[graph],lr=rate/10000,
                name=f"{'confirm' if graph else 'tune'}-{arm}-cycle{graph}-s{seed}-lr{rate}e-4",
                passes=PASSES,order=p.digest(schedule(seed)),host=p.HOST)

def panel(tok,path,graph):
    data=p.panel(tok,path,CYCLES[graph])
    if graph==0:
        novel={tok.encode(' '+w,add_special_tokens=False).ids[0] for w in p.WORDS[6:]}
        for split in ['held','keys']:
            rows=data[split]
            data[split]=[r for i,r in enumerate(rows) if r[1] in novel or rows[i^1][1] in novel]
    return data

def fit(model,data,contract,out,commit,deadline=float('inf'),pause=None,plan=None):
    cfg=contract['config']
    plan=schedule(cfg['seed']) if plan is None else plan
    assert p.digest(plan)==contract['order']
    mem=p.build(model,cfg)
    opt=torch.optim.AdamW(mem.parameters(),lr=contract['lr'],betas=(.9,.95),weight_decay=0.)
    panels=p.tensors(data,next(model.parameters()).device)
    last=out/'latest.pt'
    state=dict(contract=contract,steps=[],probes=[],elapsed=0.,params=sum(t.numel() for t in mem.parameters()))
    if last.exists():
        state=g.restore(last,mem,opt,contract)
    start=time.monotonic()
    base=state['elapsed']
    for i in range(len(state['steps']),len(plan)):
        n,j=plan[i]
        stats=p.update(model,mem,opt,tuple(t[8*j:8*j+8] for t in panels['train']))
        k=i+1
        state['steps'].append(dict(stats,pair=j,stage=n))
        end=k==len(plan) or plan[k][0]!=n
        if not (end or k==1 or k%40==0 or k==pause or time.monotonic()>deadline):
            continue
        row=dict(step=k,stage=n,train=p.evaluate(model,mem,tuple(t[:8*n] for t in panels['train'])))
        if end:
            for s in ('held','keys'):
                row[s]=p.evaluate(model,mem,panels[s])
        state['elapsed']=row['elapsed']=base+time.monotonic()-start
        state['probes'].append(row)
        g.save(last,mem,opt,state)
        if end:
            g.save(out/f'stage-{n}.pt',mem,opt,state)
        p.atomic_json(out/'progress.json',state)
        commit()
        print(contract['name'],k,stats['nll'],min(stats['delta']),row['train']['both'],round(row['elapsed']),flush=True)
        if k==pause or time.monotonic()>deadline:
            break
    return state

@app.function(image=p.image,cpu=2,memory=16384,gpu='A100-40GB',volumes={'/artifacts':p.artifacts},
              timeout=TIMEOUT,retries=0,max_containers=9,single_use_containers=True)
def train(source,arm,graph,seed,rate,expected):
    start=time.monotonic()
    assert source==p.source_fingerprint(p.ROOT)
    contract=dict(settings(arm,graph,seed,rate),source=source,data=expected)
    out=Path('/artifacts/output')/NAME/contract['name']
    out.mkdir(parents=True,exist_ok=True)
    result=out/'result.json'
    if result.exists():
        done=json.loads(result.read_text())
        assert done['contract']==contract
        return done
    b=p.base
    b.verify_inference_checkpoint(b.PARENT,p.HOST)
    tok=b.Tokenizer.from_file(str(b.PARENT/'tokenizer.json'))
    data=panel(tok,Path('/pilot-template.json'),graph)
    assert p.digest(data)==expected
    model=b.load_model(str(b.PARENT),b.diagnostic_config(b.PARENT,128),dtype=torch.float32)
    verified=b.verify_backbone(model,b.PARENT)
    assert verified['sha256']=='9f883b8d09685779813d0974e45fb20f4df4d0e36589dfc58ef38b3be57fcd57'
    state=fit(model.cuda(),data,contract,out,p.artifacts.commit,start+1500)
    assert b.verify_backbone(model,b.PARENT)==verified
    state.update(seconds=time.monotonic()-start,backbone=verified,peak=torch.cuda.max_memory_allocated(),
                 files={f.name:p.file_sha256(f) for f in out.glob('*.pt')})
    if len(state['steps'])==1200:
        p.atomic_json(result,state)
    p.artifacts.commit()
    return state
