"""Distinguish dependence on the neural path from dependence on a story's own neural state."""
from scripts import modal_paths166 as p
from scripts.modal_paths166 import DIR,w,s,h,m,u,digest,time,torch,modal,Path,json
NAME='taal-166-rooms'
ROOT=w.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
image=h.image.add_local_file(DIR/'rooms-data.json','/rooms166.json')

def check(c):
    assert c['source']==digest(__file__) and c['helper']==digest(p.__file__) and c['app']==NAME
    p.check(c['parent'])
    seed=c['parent']['training']['runseed']
    assert seed in (16001,16002,16003) and c['name']=='rooms-'+str(seed)

@torch.no_grad()
def evaluate(model,mem,cfg,t,data,tok):
    init=[(layer.initial.unbind(),None) for layer in mem]
    result={}
    for k,rows in data.items():
        result[k]=[]
        previous=p.states(model,mem,cfg,t,rows[-1][0])[1]
        for r,edit in rows:
            assert r['gold']!=edit['gold'] and r['q']==edit['q']
            mat,neural=p.states(model,mem,cfg,t,r)
            mat2,neural2=p.states(model,mem,cfg,t,edit)
            z={}
            for name,copy,bank in [('native',mat,neural),('edited',mat2,neural2),
                                   ('swap_copy',mat2,neural),('swap_neural',mat,neural2),
                                   ('initial',mat,init),('unrelated',mat,previous)]:
                z[name]=p.evaluate(model,mem,cfg,(copy,bank),edit if name=='edited' else r,k,tok)
            previous=neural
            result[k].append(z)
        print('EVAL',t['name'],k,len(rows),flush=True)
    return result

@app.function(image=image,**dict(m.opts,timeout=1430,max_containers=3))
def run(c):
    start=time.monotonic()
    check(c)
    src=Path('/rooms166.json')
    assert digest(src)==c['data']
    data=json.loads(src.read_text())
    tok=s.old.Tokenizer.from_file('/q3tok.json')
    model=u.load_model().eval().requires_grad_(False)
    mem,cfg=p.parent(model,c['parent'],tok)
    ans=evaluate(model,mem,cfg,c['parent']['training'],data,tok)
    obj=dict(contract=c,answers=ans,seconds=time.monotonic()-start)
    path=ROOT/c['name']
    path.mkdir(parents=True,exist_ok=False)
    (path/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
