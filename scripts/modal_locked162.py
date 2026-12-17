"""Locked three-seed comparisons without fitting or selection."""
from scripts import modal_order160 as o
from scripts.modal_order160 import w,h,m,u,s,torch,modal,Path,json,time
DIR=o.DIR.parent/'162_locked'
NAME='taal-162-locked'
ROOT=o.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
image=h.image.add_local_file(DIR/'inputs.json','/lock162.json')
def load(model,c,small):
    t=c['training']
    src=w if t['arm']=='A' else o
    assert t['source']==s.base.digest(src.__file__)
    mem,opt,recipe=src.setup(model,t,True)
    if not small:
        ck=src.ROOT/t['name']/f"step{t['steps']}.pt"
        assert s.base.digest(ck)==c['sha']
        obj=torch.load(ck,weights_only=True,map_location='cpu')
        assert obj['contract']==t and obj['next_step']==t['steps']
        mem.load_state_dict(obj['mem'])
    return mem,recipe
@torch.no_grad()
def evaluate(model,c,ds,tok,small=False):
    if c['training']:
        mem,recipe=load(model,c,small)
        t=c['training']
        if not small:
            for k,r,z in c['canary']:
                pred=w.evaluate(model,t,mem,recipe,{k:[r]},tok)[k][0]
                assert pred==z
        return w.evaluate(model,t,mem,recipe,w.panel(t,ds),tok)
    out={}
    for k,rows in ds.items():
        out[k]=[]
        for r in rows:
            ids,stop=m.generate(model,None,None,r['ctx'],r['q'],'full',None,10)
            out[k].append(dict(s.prior.grade(tok,k,r,ids),stop=stop))
        print(k,len(rows),flush=True)
    return out
@app.function(image=image,**dict(m.opts,timeout=2600,max_containers=7))
def train(c):
    start=time.monotonic()
    src=Path('/lock162.json')
    assert c['data']==s.base.digest(src) and c['source']==s.base.digest(__file__) and c['base']==s.base.digest(h.__file__)
    model=u.load_model().eval().requires_grad_(False)
    ans=evaluate(model,c,json.loads(src.read_text()),s.old.Tokenizer.from_file('/q3tok.json'))
    obj=dict(contract=c,logs=[],answers=ans,seconds=time.monotonic()-start)
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
