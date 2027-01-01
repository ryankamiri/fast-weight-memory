"""Follow-up on the ten-parameter stop control. Vary target length and remove EOS gradients."""
import re
from scripts import modal_arch166 as a, modal_paths166 as p, modal_sweep166 as b
from jaxtyping import Float
from scripts.modal_paths166 import DIR,w,s,h,m,u,digest,time,torch,F,modal,Path,json
NAME='taal-166-format'
ROOT=w.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
image=w.image.add_local_file(DIR/'variable-data.json','/length166.json')

def check(c):
    assert c['source']==digest(__file__) and c['helper']==digest(a.__file__)
    assert c['app']==NAME and c['variant']=='digits' and c['eos']==151645
    assert c['training']==c['control']['training'] and c['control']['variant']=='stop'
    assert c['name']=='format-'+str(c['training']['runseed'])
    assert c['training']['order']==c['hybrid']['training']['order']
    a.check(c['control'])
    p.check(c['hybrid'])

def load_stop(model,c,tok,ds,small=False):
    control=c['control']
    mem,opt,cfg=a.setup(model,control)
    if not small:
        pt=a.ROOT/control['name']/'step384.pt'
        assert digest(pt)==c['stopsha']
        logs,prev=h.restore(pt,control,mem,opt)
        assert len(logs)==384
        for k,z in c['canary']:
            assert a.predict(model,mem,cfg,control,ds[k][0],tok,k)==z
    return mem,cfg

def fit(model, c, data, p, commit):
    mem,opt,cfg=w.setup(model,c['training'],True)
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
        st=a.encode(model,mem,cfg,c,x,q)
        z=a.logits(model,mem,cfg,c,st,q,y[:,:-1],y.size(1))
        values=F.cross_entropy(z[0],y[0],reduction='none')
        loss=values[:-1].mean()
        loss.backward()
        norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
            mem.parameters(), 1.0, error_if_nonfinite=True
        )
        watched=mem[0].copy_path.where.weight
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

def variable_score(z,r):
    m0=re.search(r'\d+',z['text'])
    gold=r['gold']
    return dict(ids=z['ids'],text=z['text'],gold=gold,stop=z['stop'],
                exact=z['text'].strip()==gold,prefix=z['text'].strip().startswith(gold),
                hit=bool(m0 and m0[0]==gold))

@torch.no_grad()
def evaluate(model,c,digits,control,joint,tok,test,cases):
    off=dict(c['control'],variant='off')
    dev={}
    for k,rows in test.items():
        if not k.startswith('niah') or not k.endswith(('1k','2k')):continue
        dev[k]=[{name:a.predict(model,*path,condition,r,tok,k)
                 for name,path,condition in [('digits',digits,c),('off',control,off)]} for r in rows]
        print('DEV',c['name'],k,len(rows),flush=True)
    var=[]
    for r in cases:
        st=p.states(model,*joint,c['hybrid']['training'],r)
        z=dict(hybrid=p.evaluate(model,*joint,st,r,'niah',tok),
               stop=a.predict(model,*control,c['control'],r,tok,'niah'),
               digits=a.predict(model,*digits,c,r,tok,'niah'))
        if c['training']['runseed']==15901:
            z['full']=b.reference(model,r,None,tok)
        var.append({k:variable_score(v,r) for k,v in z.items()})
        if len(var)%24==0:print('VARIABLE',c['name'],len(var),flush=True)
    return dev,var

@app.function(image=image,**dict(m.opts,timeout=1450,max_containers=3))
def run(c):
    start=time.monotonic()
    check(c)
    src=Path('/inputs159.json')
    assert digest(src)==c['training']['data'] and digest(Path('/length166.json'))==c['data']
    data=json.loads(src.read_text())
    cases=json.loads(Path('/length166.json').read_text())
    tok=s.old.Tokenizer.from_file('/q3tok.json')
    model=u.load_model().eval().requires_grad_(False)
    control=load_stop(model,c,tok,data['test'])
    joint=p.parent(model,c['hybrid'],tok)
    dst=ROOT/c['name']
    dst.mkdir(parents=True,exist_ok=False)
    mem,cfg,logs,checks=fit(model,c,data['train'],dst,s.base.artifacts.commit)
    elapsed=time.monotonic()-start
    dev,var=evaluate(model,c,(mem,cfg),control,joint,tok,data['test'],cases)
    obj=dict(contract=c,logs=logs,checks=checks,train_seconds=elapsed,seconds=time.monotonic()-start,
             params=sum(v.numel() for v in mem.parameters() if v.requires_grad),answers=dev,variable=var)
    (dst/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
