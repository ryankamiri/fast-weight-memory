"""Cross noun sampling with length exposure, using F's existing training and checkpoint code."""
from scripts import modal_binding218 as fit
from scripts.modal_binding218 import prev,a,s,m,time,digest,Path,modal,json
from unittest.mock import patch
NAME='taal-222-word-length'
T=fit.T.parent/'222_length'
ROOT=fit.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
image=fit.parent.image.add_local_file(T/'stream.json','/stream222.json')
choices={f'{dist}-{suffix}':f'{dist}-{suffix}' for dist in ('broad','task','contrast') for suffix in ('short','extended')}
def check(c):
    from scripts import modal_stress220, modal_diversity216, modal_nouns217
    assert c['source']==digest(__file__) and c['app']==NAME and c['fit']==digest(fit.__file__)
    par=c['parent']
    src={k.NAME:k for k in [modal_stress220,fit,modal_diversity216,modal_nouns217]}[par['app']]
    src.check(par)
    assert par['arm'] in ('essay','mixed') if src==modal_stress220 else True
    assert c['steps']==864 and c['offset']==par['offset']+par['steps']
    assert c['name']==choices[c['arm']]
def select(ds,i,stage,arm):
    b=ds['train'][i]
    dist,schedule=arm.split('-')
    ext=schedule=='extended' and bool(b['ext'])
    ctx=b['ext' if ext else 'ctx'].copy()
    shift=b['pad'] if ext else 0
    facts=b['options'][dist]
    for pos,record in zip(b['pos'],facts,strict=True):
        start=pos+shift
        ctx[start:start+len(record['part'])]=record['part']
    return dict(ctx=ctx,rows=[item['row'] for item in facts],count=len(facts))
def work(model,c,ds,ck,pilot,p,commit):
    with patch.object(fit,'select',select):
        return fit.work(model,c,ds,ck,pilot,p,commit)
@app.function(image=image,**dict(m.opts,gpu="A100",max_containers=6,timeout=7200))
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
