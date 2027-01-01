"""Three independent decoder-only fits sharing identical frozen neural features."""
from scripts import modal_invariance201 as parent
from scripts.modal_invariance201 import diag,base,first,prev,a,s,h,m,torch,json,time,digest,Path,modal,F,forward
import copy
NAME='taal-202-frozen-order-loss'
ROOT=a.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
image=parent.image
arms=['usual','mean','worst']

def check(c):
    parent.check(c['refjob'])
    assert c['source']==digest(__file__) and c['app']==NAME and c['name']=='frozen-order-loss'
    assert c['arms']==arms and c['weight']==.5 and c['steps']==192
    assert all(c[k]==c['refjob'][k] for k in ('data','pilot','parent'))

def work(model,c,ds,ck,pilot,p,commit):
    mem,r,adapter,state=diag.setup(model,c,ck,pilot)
    adapter.eval().requires_grad_(False)
    assert not any(t.requires_grad for t in mem.parameters())
    init=state['head'].to(model.device)
    dest=p/'heads.pt'
    data=torch.load(dest,map_location="cpu",weights_only=True)
    assert data["contract"]==c["training"]
    logs=data["logs"]
    weights=data["heads"].to(model.device)
    assert len(logs)==c["steps"]
    steps=[int(opt['state'][0]['step']) for opt in data['opts']]
    assert len(set(steps))==1
    offset=steps[0]-len(logs)
    vocab=mem[0].copy_path.vocab
    results={}
    with torch.no_grad():
        allheads=torch.cat([init[None],weights],0)
        for k in ('held','solo','mixed','original','dev','three','names'):
            rows=ds['tests'][k]
            it=(forward(model,mem,r,adapter,rows[i:i+4],True) for i in range(0,len(rows),4))
            def first_only():
                for x,z,y in it:
                    z[:,0]=0
                    yield x,z,y
            results[k]=first.measure(allheads,allheads,first_only(),vocab)
            print('evaluated',k,len(results[k]),flush=True)
    assert digest(ck)==c['parent']['parent']['ref']['sha'] and digest(pilot)==c['pilot']
    return dict(contract=c,offset=offset,logs=logs,results=results,checkpoint=digest(dest))
@app.function(image=image,**dict(m.opts,max_containers=1,timeout=650))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    assert digest('/data201.json')==c['data']
    ds=json.loads(Path('/data201.json').read_bytes())
    ref=c['parent']['parent']['ref']
    p=ROOT/c['name']
    assert (p/"heads.pt").exists()
    obj=work(a.b.load(ref['origin']['origin']['recipe']),c,ds,prev.ROOT/ref['origin']['name']/'step576.pt',base.ROOT/c['parent']['name']/'step1664.pt',p,s.base.artifacts.commit)
    obj['seconds']=time.monotonic()-start
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
