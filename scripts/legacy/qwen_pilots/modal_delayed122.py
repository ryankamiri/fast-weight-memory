"""Exploratory delayed transfer after memorization from one J checkpoint."""
import json,time,torch,modal
from pathlib import Path
from scripts.legacy.qwen_pilots import modal_j_transfer as tr
p=tr.p
NAME='taal-delayed-122'
app=modal.App(NAME,include_source=False)

def fit(model,mem,opt,panels,c,out,commit,steps=1200,interval=60,offset=1200):
    path=out/'latest.pt'
    state=dict(contract=c,steps=[],curve=[])
    if path.exists():
        ck=torch.load(path,map_location='cpu',weights_only=True)
        state=ck['state']
        assert state['contract']==c
        mem.load_state_dict(ck['memory'])
        opt.load_state_dict(ck['optimizer'])
        torch.set_rng_state(ck['cpu_rng'])
        if ck['cuda_rng'] is not None:torch.cuda.set_rng_state(ck['cuda_rng'])
    for group in opt.param_groups:
        assert group['lr']==.0006
        group['weight_decay']=c['wd']
    def probe(step):
        scores={k:p.evaluate(model,mem,v) for k,v in panels.items()}
        norm=float(torch.stack([v.detach().square().sum() for v in mem.parameters()]).sum().sqrt())
        print(c['name'],step+offset,norm,{k:v['both'] for k,v in scores.items()},flush=True)
        state['curve'].append(dict(step=step,norm=norm,scores=scores))
        tr.g.save(path,mem,opt,state)
        p.atomic_json(out/'progress.json',state)
        commit()
    if not state['curve']:probe(0)
    for i,(_,j) in enumerate(tr.schedule(c['seed'],'replay',0,steps)):
        if i<len(state['steps']):continue
        stats=p.update(model,mem,opt,tuple(t[8*j:8*j+8] for t in panels['original']))
        state['steps'].append(dict(stats,pair=j))
        assert all(int(v['step'])==offset+i+1 for v in opt.state.values())
        if i==0 or (i+1)%interval==0:probe(i+1)
    return state

@app.function(image=p.image,cpu=2,memory=16384,gpu='A100-40GB',volumes={'/artifacts':p.artifacts},
              timeout=1450,retries=0,max_containers=2,single_use_containers=True)
def delay(c):
    start=time.monotonic()
    assert c['source']==p.source_fingerprint(p.ROOT)
    model,tok=tr.host()
    data=tr.design(tok,Path('/pilot-template.json'),c['seed'])
    assert p.digest(data)==c['digest']
    panels=p.tensors({k:data[k] for k in ['original','held','keys','long']},'cuda')
    mem,opt=tr.restore(model,c['ref'])
    out=Path('/artifacts/output')/NAME/c['name']
    out.mkdir(parents=True,exist_ok=True)
    r=fit(model,mem,opt,panels,c,out,p.artifacts.commit)
    r.update(seconds=time.monotonic()-start,sha=p.file_sha256(out/'latest.pt'))
    assert p.base.verify_backbone(model,p.base.PARENT)['verified_equal']
    p.atomic_json(out/'result.json',r)
    p.artifacts.commit()
    return r
