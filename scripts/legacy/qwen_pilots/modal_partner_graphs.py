"""Equal exposure test of two edge swaps, with D tuned on report 116 data."""
from itertools import combinations
import json
import time
from pathlib import Path

import modal
import torch
from scripts.legacy.qwen_pilots import modal_paired_aj as prev

p, g = prev.p, prev.g
NAME = "taal-partner-graphs-117"
LOCAL = p.ROOT / "experiment_results/taal/117_partner_graphs"
app = modal.App(NAME, include_source=False)
TIMEOUT, RATE, RATES = prev.TIMEOUT, prev.RATE, prev.RATES
ORDER = [0,1,6,2,5,3,7,4]
RING = [sorted(x) for x in zip(ORDER,ORDER[1:]+ORDER[:1])]
EDGES = {1:RING+[[0,2],[3,6],[4,5],[1,7]], 2:RING+[[0,6],[2,3],[4,5],[1,7]]}
HELD = [list(e) for e in combinations(range(8),2) if all(list(e) not in v for v in EDGES.values())]
STAGES = [(1,200),(2,80),(4,40),(6,28),(8,16),(12,32)]
SEEDS = (617,717)

def schedule(seed):
    if seed == 316:
        return prev.schedule(seed)
    assert seed in SEEDS
    return [(n,j) for n,count in STAGES for offset in range(0,count,4)
            for j in g.batches(seed,n,offset)]

def settings(arm,graph,seed,rate):
    assert arm in ('A','D','J') and rate in RATES
    cfg=dict(g.config(arm,42),seed=seed)
    if graph==0:
        assert arm=='D' and seed==316
        return dict(prev.settings('A',0,316,rate), config=cfg, name=f'tune-D-s316-lr{rate}e-4')
    assert graph in EDGES and seed in SEEDS
    assert arm=='D' or rate=={'A':3,'J':6}[arm]
    tag='bipartite' if graph==1 else 'triangles'
    return dict(config=cfg,graph=graph,edges=EDGES[graph],held=HELD,lr=rate/10000,
                name=f'confirm-{arm}-{tag}-s{seed}-lr{rate}e-4',
                order=p.digest(schedule(seed)),host=p.HOST)

def panel(tok,path,graph):
    if graph==0:
        return prev.panel(tok,path,0)
    p.base.suite.check_training([[p.WORDS[i],p.WORDS[j]] for i,j in EDGES[graph]])
    templates=json.loads(p.base.suite.checked(path,'template'))[:4]
    data={}
    for split,pairs in [('train',EDGES[graph]),('held',HELD),('keys',HELD)]:
        rows=[]
        for a,b in pairs:
            for c in templates:
                values=[p.WORDS[a],p.WORDS[b]]
                if c['assignment_index']:values.reverse()
                for j,q in enumerate(c['questions']):
                    ids=q['prompt_input_ids'].copy()
                    for w,(pos,end) in zip(values,c['fact_spans'],strict=True):
                        ids[pos],=tok.encode(' '+w,add_special_tokens=False).ids
                        assert 216-end>128
                    if split=='keys':
                        for pos in (31,48,229,246):ids[pos]+=2
                    text=tok.decode(ids)
                    key="RECORDPROBE00"+("CD" if split=="keys" else "AB")[j]
                    assert len(ids)==253 and text.count(key)==3 and f"{key} is: {values[j]}." in text
                    assert tok.encode(text,add_special_tokens=False).ids==ids
                    rows.append((ids,ids[c['fact_spans'][j][0]]))
        data[split]=rows
    assert len({tuple(x) for rows in data.values() for x,_ in rows})==320
    return data

def fit(model,data,contract,out,commit,deadline=float('inf'),pause=None,plan=None):
    plan=schedule(contract['config']['seed']) if plan is None else plan
    return prev.fit(model,data,contract,out,commit,deadline,pause,plan)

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
