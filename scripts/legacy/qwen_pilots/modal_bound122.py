"""Exploratory direct-path cap on existing weights. KV route stays on."""
from pathlib import Path
import time,modal,torch
from scripts.legacy.qwen_pilots import modal_j_transfer as tr
from scripts.legacy.qwen_pilots.modal_workshop_screen import decode
p=tr.p
NAME='taal-bound-122'
app=modal.App(NAME,include_source=False)

@torch.no_grad()
def probe(model,mem,panels,rows,tok,cap):
    result={}
    for k in ['intact','capped']:
        if k=='capped':
            for m in mem.values():m.direct_cap=cap
        rec=result[k]={s:p.evaluate(model,mem,b) for s,b in panels.items()}
        for s,b in rows.items():
            rec[s]=decode(model,mem,'J',b,tok)
            print(k,s,sum(x['correct'] for x in rec[s]),flush=True)
    for m in mem.values():del m.direct_cap
    return result

@app.function(image=p.image,cpu=2,memory=16384,gpu='A100-40GB',volumes={'/artifacts':p.artifacts},
              timeout=400,retries=0,max_containers=2,single_use_containers=True)
def bound(c):
    start=time.monotonic()
    assert c['source']==p.source_fingerprint(p.ROOT)
    model,tok=tr.host()
    data=tr.prev.panels(tok,Path('/pilot-template.json'),c['seed'])
    assert p.digest(data)==c['ref']['contract']['data']
    mem,opt=tr.restore(model,c['ref'])
    batch=p.tensors(data['original'],'cuda')
    r=dict(contract=c,probe=probe(model,mem,batch,c['rows'],tok,c['cap']),seconds=time.monotonic()-start)
    out=Path('/artifacts/output')/NAME/c['name']
    out.mkdir(parents=True,exist_ok=True)
    p.atomic_json(out/'result.json',r)
    p.artifacts.commit()
    return r
