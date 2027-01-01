"""Group 4. Assignment-disjoint readers and single-cue interventions."""
from scripts import modal_eval245 as e
from scripts.modal_eval245 import modal,torch,Path,json,digest,a,time,s,m,source
NAME='taal-246-disjoint-reader'
ROOT=e.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
image=source.parent.image.add_local_file(e.T/'held.json','/held246.json')
def check(c):
    assert c['app']==NAME and c['source']==digest(__file__) and c['dependency']==digest(e.__file__)
    assert c['panel'] in ('held','cues') and c['label'] in ('reference','joint')
    assert c['name']==f"{c['bench']}-{c['label']}-{c['panel']}-0"
    assert c['bench'] in ('story','word')
def score(model,c,inputs,state,ck):
    rows=e.run_panel(model,c,inputs,state,ck)
    stats=e.probe(rows,inputs) if c['panel']=='held' else None
    return rows,stats
@app.function(image=image,**dict(m.opts,gpu='A100-80GB',max_containers=10,timeout=2350))
def run(c):
    start=time.monotonic()
    check(c)
    s.base.artifacts.reload()
    path=Path('/held246.json')
    assert digest(path)==c['data']
    inputs=json.loads(path.read_bytes())[c['bench']+c['panel']]
    par=c['parent']
    parent=ROOT.parent/par['app']/par['name']
    assert digest(parent/'resume.pt')==c['sha']
    state=torch.load(parent/'resume.pt',map_location='cpu',weights_only=True)
    state.pop('opt',None)
    ck=None
    if c['format']=='archive' and not c['fresh']:
        ck=source.prev.ROOT/source.origin(par)['origin']['name']/'step576.pt'
    print('verified inputs',c['name'],len(inputs),flush=True)
    model=a.b.load(c['recipe'])
    rows,stats=score(model,c,inputs,state,ck)
    result=dict(contract=c,out=rows,probe=stats,seconds=time.monotonic()-start,device=torch.cuda.get_device_name(),dtype=str(model.dtype))
    folder=ROOT/c['name']
    folder.mkdir(exist_ok=True,parents=True)
    (folder/'result.json').write_text(json.dumps(result,allow_nan=False))
    s.base.artifacts.commit()
    return result
