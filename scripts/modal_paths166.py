"""Intervene after final passage write for numeric and story specialists."""
from scripts import modal_locked162 as lock
from scripts.modal_locked162 import w,h,m,u,s,json,time,Path,torch,modal
from torch.nn import functional as F
NAME='taal-166-final-paths'
DIR=w.DIR.parent/'166_architecture'
ROOT=w.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
digest=s.base.digest

def measure(st):
    a,b=st
    return [0 if a is None else a.numel()*a.element_size(),
            0 if b is None else sum(z.numel()*z.element_size() for weights,_ in b for z in weights)]

def states(model,mem,cfg,t,r):
    return w.state(model,mem,cfg,t,h.tensor(model,[r['ctx']]),h.tensor(model,[r['q']]))

def evaluate(model,mem,cfg,st,r,k,tok,mode='native'):
    ids,stop=m.generate(model,mem,cfg,r['ctx'],r['q'],mode,st,10)
    return dict(s.prior.grade(tok,k,r,ids),stop=stop)

@torch.no_grad()
def probe(model,mem,cfg,t,ds,tok):
    answers={}
    for k,rows in w.panel(t,ds).items():
        if not k.endswith(('1k','2k')):continue
        answers[k]=[]
        for r in rows:
            st=states(model,mem,cfg,t,r)
            outs={mode:evaluate(model,mem,cfg,st,r,k,tok,mode) for mode in ('native','copy','banks')}
            if t['runseed']%100==1:
                outs['question']=evaluate(model,mem,cfg,(None,None),r,k,tok)
            answers[k].append(dict(outs=outs,state_bytes=measure(st)))
        print('SCORED',t['name'],k,len(rows),flush=True)
    return answers

def check(c):
    assert c['source']==digest(__file__) and c['app']==NAME and c['base']==digest(lock.__file__)
    assert c['training']['runseed'] in (15901,15902,15903,16001,16002,16003)
    assert c['name']=='paths-'+str(c['training']['runseed'])

def parent(model,c,tok,small=False):
    mem,cfg=lock.load(model,c,small)
    if not small:
        with torch.no_grad():
            for k,r,z in c['canary']:
                got=evaluate(model,mem,cfg,states(model,mem,cfg,c['training'],r),r,k,tok)
                assert got==z,(got,z)
    return mem,cfg

@app.function(image=w.image,**dict(m.opts,timeout=1650,max_containers=6))
def run(c):
    start=time.monotonic()
    check(c)
    src=Path('/inputs159.json')
    assert digest(src)==c['data']
    tok=s.old.Tokenizer.from_file('/q3tok.json')
    model=u.load_model().eval().requires_grad_(False)
    mem,cfg=parent(model,c,tok)
    print('RESTORED',c['name'],c['sha'],flush=True)
    ans=probe(model,mem,cfg,c['training'],json.loads(src.read_text())['test'],tok)
    obj=dict(contract=c,answers=ans,seconds=time.monotonic()-start)
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
