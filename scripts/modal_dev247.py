"""Replay all four development questions, including pilot ties."""
from scripts import modal_eval245 as e
from scripts.modal_eval245 import modal,torch,Path,json,digest,a,time,s,m,source
NAME='taal-247-four-development'
ROOT=e.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
image=source.parent.image.add_local_file(e.T/'dev247.json','/dev247.json')
def check(c):
    assert c['app']==NAME and c['source']==digest(__file__) and c['dependency']==digest(e.__file__)
    assert c['name']=='development-'+c['arm'] and c['arm'] in ('joint','direct','full','copy','no-id','qwen')
    for part in c['checkpoints']:
        assert part['parent']['arm']==c['arm'] and part['parent']['bench']=='word'
@app.function(image=image,**dict(m.opts,gpu='A100-80GB',max_containers=6,timeout=450))
def run(c):
    start=time.monotonic()
    check(c)
    s.base.artifacts.reload()
    path=Path('/dev247.json')
    assert digest(path)==c['data']
    inputs=json.loads(path.read_bytes())
    out={}
    for part in c['checkpoints']:
        par=part['parent']
        parent=ROOT.parent/par['app']/par['name']
        assert digest(parent/'resume.pt')==part['sha']
        state=torch.load(parent/'resume.pt',map_location='cpu',weights_only=True)
        state.pop('opt',None)
        print('verified inputs',par['name'],flush=True)
        model=a.b.load(par['recipe'])
        rows=e.run_panel(model,part,inputs[:len(part['expected'])],state)
        for row,expected in zip(rows,part['expected'],strict=True):
            row['parity']=row['pred'][0]['ids']==expected
        out[par['name']]=rows
        del model,state
    result=dict(contract=c,out=out,seconds=time.monotonic()-start)
    folder=ROOT/c['name']
    folder.mkdir(exist_ok=True,parents=True)
    (folder/'result.json').write_text(json.dumps(result,allow_nan=False))
    s.base.artifacts.commit()
    return result
