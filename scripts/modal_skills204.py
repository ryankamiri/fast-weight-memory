"""Continue only unresolved cells. Replay fixed-length answers with early stopping masked."""
from scripts import modal_skills203 as base
from scripts.modal_skills203 import a,par,prev,torch,json,time,digest,Path,modal,s,patch
NAME='taal-204-neural-skills-replay'
ROOT=base.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
def check(c):
    base.check(c['original'])
    assert c['source']==digest(__file__) and c['app']==NAME and c['task']==c['original']['task']
    assert c['kind'] in ('long','mask','split')
    assert c['data']==c['original']['data'] and c['name']==c['kind']+'-'+c['original']['name']
    assert len(c['resume'])==64
def work(model,c,ds,ck,pilot,p,commit):
    old=c['original']
    task=old['task']
    mask=c['kind']=='mask'
    path=p/'resume.pt'
    if c['kind']=='split':
        assert task=='A4'
        for rows in ds[task].values():
            for b in rows:
                x=b['ctx']
                b['ctx']=x[:256]+ds['filler'][256:]+ds['filler'][:256]+x[256:]
    elif not path.exists():
        src=base.ROOT/old['name']/'resume.pt'
        assert digest(src)==c['resume']
        obj=torch.load(src,map_location='cpu',weights_only=True)
        assert obj['contract']==old and (not mask or len(obj['logs'])==c['steps'])
        obj['contract']=c
        torch.save(obj,path)
    orig=a.logits
    def logits(model,mem,r,st,q,prior,last):
        scores=orig(model,mem,r,st,q,prior,last)
        if mask:
            width=len(ds[task]['train'][0]['rows'][0]['y'])-1
            start=prior.size(1)+1-last
            scores[:,:max(0,width-start),r['eos']]=-1e5
            if r['eos']==151645:scores[:,:max(0,width-start),151643]=-1e5
        return scores
    with patch.object(a,'logits',logits):
        return base.work(model,c,ds,ck,pilot,p,commit)
@app.function(image=base.image,**dict(base.m.opts,max_containers=6,timeout=1600))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    assert digest('/skills203.json')==c['data']
    ds=json.loads(Path('/skills203.json').read_bytes())
    ref=c['parent']['parent']['parent']['ref']
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=True)
    obj=work(a.b.load(ref['origin']['origin']['recipe']),c,ds,prev.ROOT/ref['origin']['name']/'step576.pt',par.ROOT/'order-reversal'/'step1856.pt',p,s.base.artifacts.commit)
    obj['seconds']=time.monotonic()-start
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
