"""Frozen C specialist, long prompt interventions. No gold labels used in forward."""
from scripts import modal_p0_159 as w
from jaxtyping import Int
from scripts.modal_p0_159 import m,h,s,u,torch,modal,json,time,Path,F
NAME='taal-161-repair'
DIR=w.DIR.parent/'161_repair'
ROOT=w.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
image=h.image.add_local_file(DIR/'long.json','/repair161.json')
modes=['native','select','uniform','anchor','slow']
@torch.no_grad()
def evaluate(model,c,tok,ds,small=False):
    mem,opt,recipe=m.init(model,c,small)
    del opt
    old=m.g.b.offsets
    m.g.b.offsets=m.offsets
    original=s.bank.m.step
    out={}
    ids=[i%model.config.vocab_size for i in [5163,50802,9780,14852,13551,13829]]
    try:
        for mode in modes:
            out[mode]={}
            for k,source in ds.items():
                a=[]
                rows=[dict(r,ctx=r[mode]) if mode in ('uniform','select') else r for r in source]
                layer=0
                def step(weights,momentum,key,v,eta,beta):
                    nonlocal layer
                    init=mem[layer].initial.unbind()
                    layer=(layer+1)%len(mem)
                    new,vel=original(weights,momentum,key,v,eta*min(1.,2/c['length']) if mode=='slow' else eta,beta)
                    if mode=='anchor':
                        new=tuple(F.normalize(.93*t+.07*base,dim=-2) for t,base in zip(new,init))
                    return new,vel
                s.bank.m.step=step if mode in ('anchor','slow') else original
                for r,st,gate in h.batches(model,mem,recipe,c,rows):
                    assert layer==0
                    mat,banks=st
                    q: Int[torch.Tensor, "R S_query"] = h.tensor(model,[r['q']])
                    z=s.segment(model,mem,q,banks)[:,-1]+w.bonus(model,mem,recipe,mat,q)[:,0]
                    gen,stop=m.generate(model,mem,recipe,r['ctx'],r['q'],'native',st,10)
                    assert not gen or gen[0]==int(z.argmax())
                    cos=torch.stack([F.cosine_similarity(t.flatten(),base.flatten(),dim=0) for (weights,_),l in zip(banks,mem) for t,base in zip(weights,l.initial.unbind())]).median()
                    result=s.prior.grade(tok,k,r,gen)
                    result.update(stop=stop,gate=gate,cos=float(cos),tokens=len(r['ctx']),first=int(z.argmax()),forced=ids[int(z[0,ids].argmax())])
                    a.append(result)
                out[mode][k]=a
                print(c['name'],mode,k,len(a),sum(x['hit'] for x in a),flush=True)
    finally:
        s.bank.m.step=original
        m.g.b.offsets=old
    return out
def subset(c,ds):
    return {k:v[c['start']:c['start']+16] for k,v in ds.items() if k.endswith('-'+str(c['length'])+'k')}
@app.function(image=image,**dict(m.opts,max_containers=4,timeout=3600))
def train(c):
    start=time.monotonic()
    src=Path('/repair161.json')
    assert c['data']==s.base.digest(src) and c['source']==s.base.digest(__file__) and c['worker']==s.base.digest(m.__file__) and c['base']==s.base.digest(h.__file__)
    assert c['sha']==m.prior['C']['sha'] and c['length'] in [8,16] and c['start'] in [0,16]
    ds=subset(c,json.loads(src.read_text()))
    model=u.load_model().eval().requires_grad_(False)
    tok=s.old.Tokenizer.from_file('/q3tok.json')
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    ans=evaluate(model,c,tok,ds)
    obj=dict(contract=c,logs=[],answers=ans,seconds=time.monotonic()-start)
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
