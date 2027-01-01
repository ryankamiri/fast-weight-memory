"""Cross writer windows independently at the state boundary."""
from scripts import modal_sweep166 as b, modal_paths166 as p
from scripts.modal_paths166 import DIR,w,s,h,m,u,digest,time,torch,modal,Path,json
NAME='taal-166-cross-window'
ROOT=w.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
image=b.image

def check(c):
    assert c['source']==digest(__file__) and c['helper']==digest(b.__file__) and c['app']==NAME
    assert [v['training']['runseed'] for v in c['jobs']]==[15901,15902,15903]
    for v in c['jobs']:p.check(v)

@torch.no_grad()
def evaluate(model,c,tok,ds,small=False):
    out={}
    for job in c['jobs']:
        mem,cfg=p.parent(model,job,tok,small)
        t=job['training']
        rows=[]
        for rs in ds:
            r=rs[3]
            a1,a2=p.states(model,mem,cfg,t,r)
            with b.writer_window(32):
                c1,c2=p.states(model,mem,cfg,t,r)
            with b.writer_window(128):
                ctrl=p.states(model,mem,cfg,t,r)
            states={'native':(a1,a2),'masked128':ctrl,'narrow':(c1,c2),
                    'narrow_copy':(c1,a2),'narrow_neural':(a1,c2)}
            rows.append({k:p.evaluate(model,mem,cfg,v,r,'niah',tok) for k,v in states.items()})
            if len(rows)%8==0:print('EVAL',t['name'],len(rows),flush=True)
        out[str(t['runseed'])]=rows
    return out

@app.function(image=image,**dict(m.opts,timeout=1430,max_containers=1))
def run(c):
    start=time.monotonic()
    check(c)
    src=Path('/sweep166.json')
    assert digest(src)==c['data']
    tok=s.old.Tokenizer.from_file('/q3tok.json')
    model=u.load_model().eval().requires_grad_(False)
    ans=evaluate(model,c,tok,json.loads(src.read_text()))
    obj=dict(contract=c,answers=ans,seconds=time.monotonic()-start)
    path=ROOT/c['name']
    path.mkdir(parents=True,exist_ok=False)
    (path/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
