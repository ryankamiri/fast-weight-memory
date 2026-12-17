"""Single high-memory transfer of the 222 task vocabulary condition."""
from scripts import modal_length222 as base
from scripts.modal_length222 import fit, prev,a,s,m,time,digest,Path,modal,json,T,image,work,choices
NAME='taal-222-length-transfer'
app=modal.App(NAME,include_source=False)
ROOT=fit.ROOT.parent/NAME
def check(c):
    assert c['source']==digest(__file__) and c['app']==NAME
    assert c['name']=='task-extended-80gb' and c['arm']=='task-extended'
    assert c['original']==digest(base.__file__)
    base.check(dict(c,name=c['arm'],app=base.NAME,source=c['original']))
@app.function(image=image,**dict(m.opts,gpu="A100-80GB",max_containers=1,timeout=7200))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    assert digest('/stream222.json')==c['data']
    ds=json.loads(Path('/stream222.json').read_bytes())
    ref=fit.origin(c)
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=True)
    if (p/'result.json').exists():
        result=json.loads((p/'result.json').read_bytes())
        assert result['contract']==c
        return result
    root=ROOT.parent/c['parent']['app']
    print('validated data',c['name'],flush=True)
    obj=work(a.b.load(ref['origin']['origin']['recipe']),c,ds,prev.ROOT/ref['origin']['name']/'step576.pt',root/c['parent']['name']/'resume.pt',p,s.base.artifacts.commit)
    obj['seconds']=time.monotonic()-start
    assert len(obj['logs'])==c['steps']
    if c['steps']:
        assert (p/'step432.pt').exists() and digest(p/'resume.pt')==obj['sha']
        obj['mid_sha']=digest(p/'step432.pt')
    json.dumps(obj,allow_nan=False)
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
