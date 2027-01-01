"""Matched MoNe-style and ordered-copy stopping comparisons with study 159."""
from scripts import modal_locked162 as lock
from jaxtyping import Float
from scripts.modal_locked162 import w, m, h, s, u, torch, modal, Path, time, json
from torch.nn import functional as F

DIR = w.DIR.parent / '166_architecture'
NAME = 'taal-166-path-training'
ROOT = w.ROOT.parent / NAME
app = modal.App(NAME, include_source=False)
digest = s.base.digest


def setup(model, c):
    recipe = c['training']
    mem, opt, cfg = w.setup(model, recipe, True)
    if c['variant'] == 'mone':
        for layer in mem:
            layer.cfg.update(delta=False, clean=False)
    elif c['variant'] == 'stop':
        # Each feature is the current output step, with no supplied answer length.
        p: Float[torch.Tensor, "10"] = torch.nn.Parameter(torch.zeros(10,device=model.device))
        mem[0].register_parameter('stop_position',p)
        opt.add_param_group(dict(params=[p],peak=.02,lr=.02,weight_decay=0.))
    else:
        raise ValueError(c['variant'])
    return mem, opt, cfg


def encode(model,mem,cfg,c,x,q):
    if c['variant']=='mone':
        states=s.mone.encode(model,mem,x,128)
        return None,[(weights,None) for weights,mu in states]
    return w.state(model,mem,cfg,c['training'],x,q)


def logits(model,mem,cfg,c,st,q,prior,last):
    mat,banks=st
    z=s.segment(model,mem,torch.cat([q,prior],1),banks,False,last)
    if mat is not None:
        end=prior.size(1)+1
        a=end-last
        if a<8:
            b=w.bonus(model,mem,cfg,mat,q)[:,a:end]
            z=z+F.pad(b,(0,0,0,last-b.size(1)))
        if c['variant']=='stop':
            z=z.clone()
            z[:,:,c['eos']]+=64.*mem[0].stop_position[a:end]
    return z


def fit(model, c, data, p, commit):
    mem,opt,cfg=setup(model,c)
    t=c['training']
    schedule=w.plan(t,data)
    assert w.digest(schedule)==t['order']
    logs=[]
    checks={}
    for i,(k,j) in enumerate(schedule):
        r=data[k][j]
        factor=min(1.,(i+1)/12)*(.5 if i<t['steps']*.75 else .15)
        for group in opt.param_groups:
            group['lr']=group['peak']*factor
        opt.zero_grad(set_to_none=True)
        x,q,y=[h.tensor(model,[r[f]]) for f in ['ctx','q','y']]
        assert y[0,-1]==c['eos']
        st=encode(model,mem,cfg,c,x,q)
        z=logits(model,mem,cfg,c,st,q,y[:,:-1],y.size(1))
        values=F.cross_entropy(z[0],y[0],reduction='none')
        loss=values.mean()
        loss.backward()
        norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
            mem.parameters(), 1.0, error_if_nonfinite=True
        )
        watched=mem[-1].initial if c['variant']=='mone' else mem[0].copy_path.where.weight
        old=watched.detach().clone()
        opt.step()
        log=dict(step=i+1,task=k,index=j,loss=loss.item(),answer=values[:-1].mean().item(),
                 stop=values[-1].item(),grad=norm.item(),lr=opt.param_groups[0]['lr'],
                 delta=(watched.detach()-old).abs().max().item())
        logs.append(log)
        if i<2 or (i+1)%48==0:
            print('TRAIN',c['name'],log,flush=True)
        del st,z,loss,values
        if i+1 in [t['steps']//2,t['steps']]:
            assert any(z['delta']>0 for z in logs)
            sha=h.save(p,c,mem,opt,logs,checks.copy())
            commit()
            pt=p/f'step{i+1}.pt'
            assert digest(pt)==sha
            restored,history=h.restore(pt,c,mem,opt)
            assert restored==logs and history==checks
            checks[str(i+1)]=sha
    opt.zero_grad(set_to_none=True)
    return mem,cfg,logs,checks


@torch.no_grad()
def predict(model,mem,cfg,c,r,tok,k):
    x,q=[h.tensor(model,[r[f]]) for f in ['ctx','q']]
    st=encode(model,mem,cfg,c,x,q)
    ids=[]
    stop=False
    for _ in range(10):
        z=logits(model,mem,cfg,c,st,q,h.tensor(model,[ids]),1)[0,-1]
        assert z.isfinite().all()
        v=int(z.argmax())
        if v in [151643,c['eos']]:
            stop=True
            break
        ids.append(v)
    return dict(s.prior.grade(tok,k,r,ids),stop=stop)


def check(c):
    t=c['training']
    assert c['source']==digest(__file__) and c['mone']==digest(s.mone.__file__)
    assert c['qwen']==digest(s.__file__) and c['eos']==151645
    w.validate(t)
    assert t['family']=='fresh' and t['arm']=='A' and t['runseed'] in [15901,15902,15903]
    assert c['name']==c['variant']+'-'+str(t['runseed'])
    assert t['path']=={'mone':'neural','stop':'copy'}[c['variant']]


@app.function(image=w.image,**dict(m.opts,timeout=2850,max_containers=6))
def run(c):
    start=time.monotonic()
    check(c)
    src=Path('/inputs159.json')
    assert digest(src)==c['training']['data']
    data=json.loads(src.read_text())
    tok=s.old.Tokenizer.from_file('/q3tok.json')
    model=u.load_model().eval().requires_grad_(False)
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    mem,cfg,logs,checks=fit(model,c,data['train'],p,s.base.artifacts.commit)
    elapsed=time.monotonic()-start
    answers={}
    for k,rs in data['test'].items():
        if k.startswith('niah') and k.endswith(('1k','2k')):
            answers[k]=[predict(model,mem,cfg,c,r,tok,k) for r in rs]
            print(c['name'],k,sum(z['hit'] for z in answers[k]),flush=True)
    probes=[]
    for log in logs[-24:]:
        k,j=log['task'],log['index']
        probes.append(predict(model,mem,cfg,c,data['train'][k][j],tok,k))
    obj=dict(contract=c,logs=logs,checks=checks,train_seconds=elapsed,seconds=time.monotonic()-start,
             params=sum(v.numel() for v in mem.parameters() if v.requires_grad),
             bias=(64*mem[0].stop_position.detach()).tolist() if c['variant']=='stop' else [],
             answers=answers,fit_probe=probes)
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
