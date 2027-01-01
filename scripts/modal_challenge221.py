"""Test the two 218 checkpoints on identical passages with a single adjective edit."""
from scripts import modal_binding218 as fit, modal_nouns217 as nm
from scripts.modal_nouns217 import a,s,m,time,digest,Path,modal,json
NAME='taal-221-adjective-challenge'
T=nm.T.parent/'221_extrapolation'
ROOT=nm.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
image=nm.parent.image.add_local_file(T/'stream.json','/stream221.json')
def check(c):
    assert c['source']==digest(__file__) and c['app']==NAME and c['steps']==0
    assert c['neural']==digest(nm.__file__) and c['offset']==15896
    assert c['arm']=='eval' and c['kind']=='F'
    assert c['parent']['arm'] in ('all','shared')
    assert c['name']=={'shared':'length-transfer','all':'ordinary-transfer'}[c['parent']['arm']]
    fit.check(c['parent'])
def work(model,c,stream,folder,ck,pilot):
    ds=dict(final=stream,probe=[],diag=dict(all=[]))
    return nm.work(model,c,ds,ck,pilot,folder,lambda:None)
@app.function(image=image,**dict(m.opts,gpu='A100',max_containers=2,timeout=3600))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    assert digest('/stream221.json')==c['data']
    ds=json.loads(Path('/stream221.json').read_bytes())
    folder=ROOT/c['name']
    folder.mkdir(parents=True,exist_ok=True)
    f=folder/'result.json'
    if f.exists():
        result=json.loads(f.read_bytes())
        assert result['contract']==c
        return result
    print('validated frozen eval',c['name'],flush=True)
    ref=nm.origin(c)
    ck=nm.prev.ROOT/ref['origin']['name']/'step576.pt'
    result=work(a.b.load(ref['origin']['origin']['recipe']),c,ds,folder,ck,fit.ROOT/c['parent']['name']/'resume.pt')
    result['seconds']=time.monotonic()-start
    assert not result['logs'] and result['sha']==c['pilot']
    f.write_text(json.dumps(result,allow_nan=False))
    s.base.artifacts.commit()
    print('finished',c['name'],result['seconds'],flush=True)
    return result
