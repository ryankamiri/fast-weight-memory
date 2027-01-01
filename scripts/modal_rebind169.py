"""Counterbalance key position, answer assignment and query."""
from scripts import modal_key169 as k
from scripts.modal_key169 import n,DIR,modal,digest,Path,s,u,a,h,time,json,random,m,panels
NAME='taal-169-rebind'
ROOT=n.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
def check(c):
    assert c['source']==digest(__file__) and c['original']==digest(n.__file__)
    assert c['name'] in ('bind-0','bind-128') and c['steps']==192
def gen(tok,mode,d,i,dev=False):
    rows=original(tok,mode,d,i if dev else 8000+i//2,dev)
    if not dev and i%2:
        amber=tok.encode(' amber',add_special_tokens=False).ids
        silver=tok.encode(' silver',add_special_tokens=False).ids
        assert len(amber)==len(silver)==1
        def flip(x):return [silver[0] if t==amber[0] else amber[0] if t==silver[0] else t for t in x]
        for r in rows:
            r['ctx']=flip(r['ctx'])
            r['q']=flip(r['q'])
    return rows
original=n.gen
def repair(model,c,p,tok,commit,ck,small=False):
    n.gen=gen
    try:o=n.work(model,c,p,tok,{},commit,ck,small)
    finally:n.gen=original
    mem,opt,ct=a.setup(model,c)
    step=max(map(int,o['checks']))
    h.restore(p/f'step{step}.pt',c,mem,opt)
    for key,v in panels(tok).items():
        o['answers'][key]=n.evaluate(model,mem,ct,c,v[:2] if small else v,tok,small)
    return o
@app.function(image=n.image,**dict(m.opts,max_containers=2,timeout=1100))
def run(c):
    check(c)
    t=time.monotonic()
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    model=u.load_model().eval().requires_grad_(False)
    tok=s.old.Tokenizer.from_file('/q3tok.json')
    o=repair(model,c,p,tok,s.base.artifacts.commit,n.ROOT/c['parent']['name']/'step800.pt')
    o['seconds']=time.monotonic()-t
    (p/'result.json').write_text(json.dumps(o,allow_nan=False))
    s.base.artifacts.commit()
    return o
