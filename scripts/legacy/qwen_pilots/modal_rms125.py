"""Matched normalized dual training and a longer virtual KV continuation."""
import time
from pathlib import Path
import modal
import torch
from scripts.legacy.qwen_pilots import modal_kv124 as kv

old,p=kv.old,kv.p
NAME='taal-rms-and-long-kv-125'
DIR=kv.DIR.parent/'125_rms_long'
app=modal.App(NAME,include_source=False)

def schedule(arm,seed):
    plan=old.schedule(seed)
    if arm=='D':
        plan+=[(12,j) for offset in range(32,132,4) for j in old.g.batches(seed,12,offset)]
    return plan

def contract(ref,src):
    base=ref['contract']
    arm=base['config']['arm']
    seed=base['config']['seed']
    assert arm in ('D','J') and seed in old.SEEDS and base['graph']==1
    assert all(base[k]==v for k,v in old.settings(arm,1,seed,6 if arm=='J' else 1).items())
    plan=schedule(arm,seed)
    assert len(plan)==(2400 if arm=='D' else 1200)
    tag='long-virtual-D' if arm=='D' else 'rms-direct-J'
    return dict(base,name=f'{tag}-s{seed}',source=src,order=p.digest(plan),
                config=dict(base['config'],direct_rms=arm=='J'),
                parent=ref['sha'] if arm=='D' else None)

def fork(model,path,ref,c,out,expected_steps=1200):
    assert p.file_sha256(path)==c['parent']==ref['sha']
    mem=p.build(model,c['config'])
    opt=torch.optim.AdamW(mem.parameters(),lr=c['lr'])
    state=old.g.restore(path,mem,opt,ref['contract'])
    assert opt.param_groups[0]['lr']==c['lr'] and len(state['steps'])==expected_steps
    assert not any(m.additive or m.direct_rms for m in mem.values())
    state['contract']=c
    old.g.save(out/'latest.pt',mem,opt,state)
    print(c['name'],'restored AdamW',len(state['steps']),flush=True)

@app.function(image=p.image,cpu=2,memory=16384,gpu='A100-40GB',volumes={'/artifacts':p.artifacts},
              timeout=1900,retries=0,max_containers=4,single_use_containers=True)
def train(job):
    start=time.monotonic()
    c=job['contract']
    assert c==contract(job['ref'],p.source_fingerprint(p.ROOT))
    assert job['hash']==p.digest(job['rows'])
    arm=c['config']['arm']
    plan=schedule(arm,c['config']['seed'])
    model,tok=kv.s.tr.host()
    data=old.panel(tok,Path('/pilot-template.json'),1)
    assert p.digest(data)==c['data']
    out=Path('/artifacts/output')/NAME/c['name']
    out.mkdir(parents=True,exist_ok=True)
    last=out/'latest.pt'
    if arm=='D' and not last.exists():
        path=Path('/artifacts/output')/old.NAME/job['ref']['contract']['name']/'latest.pt'
        fork(model,path,job['ref'],c,out)
    state=old.fit(model,data,c,out,p.artifacts.commit,start+1610,plan=plan)
    assert len(state['steps'])==len(plan)
    mem=p.build(model,c['config'])
    opt=torch.optim.AdamW(mem.parameters(),lr=c['lr'])
    saved=old.g.restore(last,mem,opt,c)
    assert len(saved['steps'])==len(plan) and all(m.direct_rms==(arm=='J') for m in mem.values())
    mem.eval()
    data['extended']=kv.s.tr.shifted(data['held'],extra=128)
    result=kv.score(model,mem,tok,p.tensors(data,'cuda'),job['rows'],arm)
    for k in ['train','held','keys']:
        assert result['pair'][k]['pred']==state['probes'][-1][k]['pred']
    assert p.base.verify_backbone(model,p.base.PARENT)['verified_equal']
    obj=dict(job=p.digest(job),results=result,seconds=time.monotonic()-start,sha=p.file_sha256(last),state=state)
    p.atomic_json(out/'result.json',obj)
    p.artifacts.commit()
    return obj
