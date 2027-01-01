"""Matched shared-prefix architecture and partner experiment."""
import json
import shutil
import time
from pathlib import Path
import modal
import torch
from scripts.legacy.qwen_pilots import modal_paired_aj as old

p, g = old.p, old.g
NAME = 'taal-replication-122'
DIR = p.ROOT/'experiment_results/taal/122_replication'
app = modal.App(NAME,include_source=False)
SEEDS = [1221,1222,1223]
FORK = 768
PLAN = [(n,j) for n,count in [(1,216),(2,80),(3,56),(4,56),(6,72)]
        for i in range(0,count,4) for j in g.batches(1200,n,i)]
assert len(PLAN)==1200 and PLAN[FORK][0]==6

def panels(tok,path,perm):
    assert sorted(perm)==list(range(6))
    def panel(cycle,order):
        data=p.panel(tok,path,[perm[i] for i in cycle])
        data['train']=[x for j in order for x in data['train'][8*j:8*j+8]]
        return data
    a=panel([0,1,2,3,4,5],[1,3,4,5,0,2])
    b=panel([0,5,4,3,1,2],[4,2,1,0,5,3])
    # Align assignment order on common edges even when cycle direction reverses.
    for i in range(0,32,8):
        left,right=a['train'][i:i+8],b['train'][i:i+8]
        assert sorted(left)==sorted(right)
        b['train'][i:i+8]=left
    for split in ['held','keys']:
        common=[row for row in a[split] if row in b[split]]
        assert len(common)==56
        a[split]=b[split]=common
    assert sorted(y for _,y in a['train'])==sorted(y for _,y in b['train'])
    return dict(original=a,rewired=b)

def config(arm,seed,rate,source,data,perm):
    assert arm in ('A','J') and seed in SEEDS and rate in (3,6)
    plan=[(n,j) for n,count in [(1,216),(2,80),(3,56),(4,56),(6,72)]
          for i in range(0,count,4) for j in g.batches(seed,n,i)]
    return dict(name=f'{arm}-s{seed}-map'+''.join(map(str,perm)),perm=perm,source=source,data=p.digest(data),
                config=dict(g.config(arm,42),seed=seed),lr=rate/10000,order=p.digest(plan),host=p.HOST),plan

from scripts.legacy.qwen_pilots.modal_workshop_forks import forks

@app.function(image=p.image,cpu=2,memory=16384,gpu='A100-40GB',volumes={'/artifacts':p.artifacts},
              timeout=2050,retries=0,max_containers=10,single_use_containers=True)
def train(expected):
    arm,seed,rate,perm=expected["name"][0],expected["config"]["seed"],6,expected["perm"]
    start=time.monotonic()
    b=p.base
    b.verify_inference_checkpoint(b.PARENT,p.HOST)
    tok=b.Tokenizer.from_file(str(b.PARENT/'tokenizer.json'))
    data=panels(tok,Path('/pilot-template.json'),perm)
    c,plan=config(arm,seed,rate,p.source_fingerprint(p.ROOT),data,perm)
    assert c==expected
    out=Path('/artifacts/output')/NAME/c['name']
    out.mkdir(parents=True,exist_ok=True)
    model=b.load_model(str(b.PARENT),b.diagnostic_config(b.PARENT,128),dtype=torch.float32)
    verified=b.verify_backbone(model,b.PARENT)
    assert verified['verified_equal']
    result=forks(model.cuda(),data,c,plan,out,p.artifacts.commit)
    assert b.verify_backbone(model,b.PARENT)==verified
    result.update(seconds=time.monotonic()-start,backbone=verified,peak=torch.cuda.max_memory_allocated())
    p.atomic_json(out/'result.json',result)
    p.artifacts.commit()
    return result
