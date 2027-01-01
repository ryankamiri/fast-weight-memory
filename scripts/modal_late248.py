"""Group 4. Probe retrieval at 16K, keeping the same assignment split."""
from scripts import modal_eval245 as e
from scripts.modal_eval245 import modal,torch,Path,json,digest,a,time,s,m,source
NAME='taal-248-long-access'
ROOT=e.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
image=source.parent.image.add_local_file(e.T/'held.json','/held246.json').add_local_file(e.T/'suffix.json','/suffix.json')
def check(c):
    assert c['app']==NAME and c['source']==digest(__file__) and c['dependency']==digest(e.__file__)
    assert c['part'] in range(3) and c['label']=='reference'
    assert c['name']==f"{c['bench']}-reference-late-{c['part']}"
    assert c['bench'] in ('story','word')
def cases(c,held,suffix):
    rows=[]
    for b in held[c['bench']+'held'][256*c['part']:256*(1+c['part'])]:
        i=53*b['key']%(len(suffix)-14336)
        rows.append(dict(b,ctx=b['ctx']+suffix[i:i+14336]))
    assert len(rows)==256 and all(len(r['ctx'])==16384 for r in rows)
    return rows
def save(rows,path):
    z=torch.stack([r.pop('feat') for r in rows])
    assert torch.isfinite(z).all()
    torch.save(z,path)
    return digest(path)
@app.function(image=image,**dict(m.opts,gpu='A100-80GB',max_containers=6,timeout=1900))
def run(c):
    start=time.monotonic()
    check(c)
    s.base.artifacts.reload()
    path=Path('/held246.json')
    extra=Path('/suffix.json')
    assert digest(path)==c['data'] and digest(extra)==c['suffix']
    inputs=cases(c,json.loads(path.read_bytes()),json.loads(extra.read_bytes()))
    par=c['parent']
    parent=ROOT.parent/par['app']/par['name']
    assert digest(parent/'resume.pt')==c['sha']
    state=torch.load(parent/'resume.pt',map_location='cpu',weights_only=True)
    state.pop('opt',None)
    ck=None if c['fresh'] else source.prev.ROOT/source.origin(par)['origin']['name']/'step576.pt'
    print('verified inputs',c['name'],len(inputs),flush=True)
    model=a.b.load(c['recipe'])
    rows=e.run_panel(model,c,inputs,state,ck)
    folder=ROOT/c['name']
    folder.mkdir(exist_ok=True,parents=True)
    signature=save(rows,folder/'compact.pt')
    result=dict(contract=c,out=rows,features=signature,seconds=time.monotonic()-start,device=torch.cuda.get_device_name(),dtype=str(model.dtype))
    (folder/'result.json').write_text(json.dumps(result,allow_nan=False))
    s.base.artifacts.commit()
    return result
