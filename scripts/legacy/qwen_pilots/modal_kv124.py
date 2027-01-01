"""Read-only native KV-only D versus dual J on report 123 inputs."""
from pathlib import Path
import time
import modal
import torch
from scripts.legacy.qwen_pilots import modal_partner_graphs as old, modal_stability123 as s

p=old.p
NAME='taal-kv-only-124'
app=modal.App(NAME,include_source=False)
DIR=old.LOCAL.parent/'124_kv_only'

@torch.no_grad()
def score(model,mem,tok,panels,rows,arm,lengths=s.LENGTHS):
    assert all(m.kv and m.additive==(arm=='J') for m in mem.values()) and len(mem)
    device=next(model.parameters()).device
    result=dict(pair={k:p.evaluate(model,mem,v) for k,v in panels.items()},numbers={},parity={})
    for n in lengths:
        primary=n in [lengths[-3],lengths[-1]]
        if primary:
            x=torch.tensor([x for x,y in rows['near'+str(n)][:2]],device=device)
            result['parity'][n]=s.parity(model,mem,x)
        for loc in (['near','far'] if primary else ['near']):
            key=loc+str(n)
            ans=s.decode(model,mem,arm,rows[key],tok)
            result['numbers'][key]=ans
            print(arm,key,sum(a['correct'] for a in ans),len(ans),flush=True)
    return result

@app.function(image=p.image,cpu=2,memory=16384,gpu='A100-40GB',volumes={'/artifacts':p.artifacts},
              timeout=550,retries=0,max_containers=4,single_use_containers=True)
def screen(c):
    start=time.monotonic()
    assert c['source']==p.source_fingerprint(p.ROOT) and c['hash']==p.digest(c['rows'])
    model,tok=s.tr.host()
    data=old.panel(tok,Path('/pilot-template.json'),c['graph'])
    sha=p.digest(data)
    data['extended']=s.tr.shifted(data['held'],extra=128)
    panels=p.tensors(data,'cuda')
    result={}
    for arm in ['D','J']:
        ref=c[arm]
        contract=ref['contract']
        path=Path('/artifacts/output')/old.NAME/contract['name']/'latest.pt'
        assert sha==contract['data'] and p.file_sha256(path)==ref['sha']
        mem=p.build(model,contract['config'])
        opt=torch.optim.AdamW(mem.parameters(),lr=contract['lr'])
        st=old.g.restore(path,mem,opt,contract)
        assert len(st['steps'])==1200 and opt.param_groups[0]['lr']==contract['lr']
        mem.eval()
        result[arm]=score(model,mem,tok,panels,c['rows'],arm)
        print(contract['name'],{k:v['both'] for k,v in result[arm]['pair'].items()},flush=True)
    assert p.base.verify_backbone(model,p.base.PARENT)['verified_equal']
    return dict(contract=p.digest(c),results=result,seconds=time.monotonic()-start)
