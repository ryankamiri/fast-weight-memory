"""Preserve step 864 and all optimizer moments while resolving late acquisition."""
from scripts import modal_joint206 as base
from scripts.modal_joint206 import a,par,prev,torch,json,time,digest,Path,modal,s
NAME='taal-207-late-acquisition'
ROOT=base.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
def check(c):
    old=c['previous']
    base.check(old)
    assert c['source']==digest(__file__) and c['app']==NAME and len(c['resume'])==64
    assert c['name']=='extend-'+old['name'] and c['steps']==1296
    assert all(c[k]==old[k] for k in ('parent','pilot','data','arm','task'))
def work(model,c,ds,ck,pilot,p,commit):
    if not (p/'resume.pt').exists():
        src=base.ROOT/c['previous']['name']/'resume.pt'
        assert digest(src)==c['resume']
        obj=torch.load(src,map_location='cpu',weights_only=True)
        assert obj['contract']==c['previous'] and len(obj['logs'])==c['previous']['steps']
        obj['contract']=c
        torch.save(obj,p/'resume.pt')
    return base.work(model,c,ds,ck,pilot,p,commit)
@app.function(image=base.image,**dict(base.m.opts,gpu="A100",max_containers=3,timeout=1800))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    assert digest('/joint206.json')==c['data']
    ds=json.loads(Path('/joint206.json').read_bytes())
    ref=c['parent']['parent']['parent']['ref']
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=True)
    if (p/'result.json').exists():
        result=json.loads((p/'result.json').read_bytes())
        assert result['contract']==c
        return result
    obj=work(a.b.load(ref['origin']['origin']['recipe']),c,ds,prev.ROOT/ref['origin']['name']/'step576.pt',par.ROOT/'order-reversal'/'step1856.pt',p,s.base.artifacts.commit)
    obj['seconds']=time.monotonic()-start
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
