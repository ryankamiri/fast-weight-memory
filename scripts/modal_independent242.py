"""Frozen comparisons only. Length development and confirmation are disjoint."""
from scripts import modal_controls219 as ctrl, modal_nouns217 as nm
from scripts.modal_nouns217 import a,h,s,m,torch,json,time,digest,Path,modal
NAME='taal-242-independent-controls'
T=nm.T.parent/'223_confirmation'
ROOT=nm.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
image=nm.parent.image.add_local_file(T/'stream.json','/stream223.json')
def check(c):
    assert c['source']==digest(__file__) and c['app']==NAME
    assert c['controls']==digest(ctrl.__file__) and c['neural']==digest(nm.__file__) and c['steps']==0
    assert c['scope'] in ['dev4','locked']
    if c['kind']=='F':
        assert c['parent']['steps']+c['parent']['offset']==c['offset']
        assert c['arm']==('D' if c['scope']=='locked' else 'eval')
        assert c['parent']['name'] not in ['f-kv-without-vocab','f-vocab-without-kv']
        assert nm.origin(c)
    elif c['kind']=='copy':
        assert c['parent']['name'] in ('copy-essay','copy-mixed','ordered-copy')
        assert c['recipe']['path']=='copy'
    else:
        assert c['kind'] in ['full-attention','rolling-512'] and c['kind']==c['name']
        ctrl.check(c['parent'])
def data(ds,c):
    if c['scope']=='dev4':return dict(final=ds['dev4'],probe=[],diag=dict(all=[]))
    if c['kind']=='F':
        return dict(final={k:ds['all'].get(k,v) for k,v in ds['final'].items()},probe=[],diag=ds['diag'])
    assert c['kind']!='F'
    return dict(final={k:[dict(b,rows=[r]) for b in group for r in b['rows']] for k,group in ds['all'].items()})
def work(model,c,stream,folder,ck=None,pilot=None):
    ds=data(stream,c)
    if c['kind']=='F':
        return nm.work(model,c,ds,ck,pilot,folder,lambda:None)
    mem=None
    if c['kind']=='copy':
        r=c['recipe']
        mem,opt,_=a.setup(model,r)
        assert digest(pilot)==c['pilot']
        par=dict(c['parent'],recipe=r)
        logs,_=h.restore(pilot,par,mem,opt)
        assert len(logs)==par['steps']
        del opt
        print('verified copy checkpoint',len(logs),flush=True)
    out=ctrl.evaluate(model,c,ds,mem)
    for k,g in ds['final'].items():
        assert len(g)%4==0
        for i in reversed(range(4)):
            assert ctrl.generate(model,c['recipe'],c['name'],g[i],mem)['ids']==out[k][i]['ids']
    return dict(contract=c,logs=[],out=out,sha=c.get('pilot'),device=torch.cuda.get_device_name() if model.device.type=='cuda' else 'cpu',dtype=str(model.dtype))
@app.function(image=image,**dict(m.opts,gpu='A100-80GB',max_containers=3,timeout=800))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    assert digest('/stream223.json')==c['data']
    ds=json.loads(Path('/stream223.json').read_bytes())
    folder=ROOT/c['name']
    folder.mkdir(parents=True,exist_ok=True)
    f=folder/'result.json'
    if f.exists():
        result=json.loads(f.read_bytes())
        assert result['contract']==c
        return result
    par=c['parent']
    source=ROOT.parent/par['app']/par['name']
    print('validated frozen eval',c['name'],c['scope'],flush=True)
    if c['kind']=='F':
        ref=nm.origin(c)
        ck=nm.prev.ROOT/ref['origin']['name']/'step576.pt'
        result=work(a.b.load(ref['origin']['origin']['recipe']),c,ds,folder,ck,source/'resume.pt')
    else:
        result=work(a.b.load(c['recipe']),c,ds,folder,pilot=source/f"step{par['steps']}.pt")
    result['seconds']=time.monotonic()-start
    assert not result['logs'] and result['sha']==c.get('pilot')
    f.write_text(json.dumps(result,allow_nan=False))
    s.base.artifacts.commit()
    print('finished',c['name'],result['seconds'],flush=True)
    return result
