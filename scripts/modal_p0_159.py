"""Paired specialist ablations and replay across independent data orders."""
from scripts import modal_hill156 as m
from jaxtyping import Float
from scripts.modal_hill156 import s,h,g,u,F,time,torch,modal,json,Path
import random,math,hashlib
NAME='taal-159-p0'
DIR=h.DIR.parent/'159_p0'
ROOT=h.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
image=h.image.add_local_file(DIR/'inputs.json','/inputs159.json')
def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def plan(c,train):
    seed=c['runseed']
    order={}
    for i,k in enumerate(sorted(train)):
        pool=list(range(len(train[k])))
        if c['family']=='repeat':pool=pool[:288]
        random.Random(100*seed+i).shuffle(pool)
        order[k]=pool
    out=[]
    for i in range(c['steps']):
        if c['arm']=='A':
            kind='multikey_2' if c['family']=='repeat' else ['single_1','single_2'][i//2%2] if i<96 else ['single_1','single_2','multikey_1','multikey_2','multikey_2','multikey_2'][i//2%6]
            k=f'niah_{kind}-{1+i%2}k'
        else:
            task=1+i%3
            k=f'qa{task}-{2 if task==3 else 1+i//3%2}k'
        out.append((k,order[k].pop()))
    return out
def setup(model,c,small=False):
    if c['family']=='repeat':
        mem,opt,recipe=m.init(model,c,small)
        mem.requires_grad_(False)
        mem[0].copy_path.where.requires_grad_(True)
    else:
        recipe=u.w.config('one-paired')
        recipe.update(seed=c['runseed'],router_seed=c['runseed']+700)
        mem,opt=s.setup(model,dict(recipe,route=True,banks=True))
        for layer in mem:layer.cfg=recipe.copy()
        mem[0].routing.requires_grad_(False)
        g.add(model,mem,opt,c)
        if c['path']=='copy':
            mem.requires_grad_(False)
            mem[0].copy_path.requires_grad_(True)
            if c['adaptive']:mem[0].gate_time.requires_grad_(True)
        if c['path']=='neural':
            mem[0].copy_path.requires_grad_(False)
            if c['adaptive']:mem[0].gate_time.requires_grad_(False)
    cp=mem[0].copy_path
    cp.temp=1.
    if c['random_code']:
        rng=torch.Generator(device=model.device).manual_seed(c['runseed'])
        cp.address=F.normalize(torch.randn(cp.vocab.shape,device=model.device,generator=rng),dim=-1)
    else:cp.address=cp.vocab
    return mem,opt,recipe

def state(model,mem,recipe,c,x,q):
    mat=banks=None
    if c['path']!='copy':
        st=[(layer.initial.unbind(),(0.,0.,0.)) for layer in mem]
        for z in x.split(128,1):st=s.segment(model,mem,z,st,True)
        banks=[(w,None) for w,_ in st]
    if c['path']!='neural':
        cp=mem[0].copy_path
        mat=m.offsets(model,cp,x,c)
        if c['adaptive']:
            y=model.model.embed_tokens(q)
            gate=mem[0].gate_time(F.rms_norm(y,(y.shape[-1],),eps=1e-6).mean(1)).sigmoid()[:,:,None,None]
            mat=gate*mat+(1-gate)*m.offsets(model,cp,x,dict(decay=1.))
    return mat,banks

def bonus(model,mem,recipe,mat,q):
    cp=mem[0].copy_path
    sc,_=cp.features(model,q)
    addr=sc[:,-24:,0].softmax(1)[:,None]@cp.address[q[:,-24:]]
    vec=(addr[:,None]@mat).squeeze(2)
    return recipe['copy_gain']*cp.gain.clamp(-2,2).exp()*(F.normalize(vec,dim=-1)@cp.vocab.T)
def update(model,mem,opt,recipe,c,r):
    if c['family']=='repeat':return m.copy_step(model,mem,opt,recipe,c,r)
    opt.zero_grad(set_to_none=True)
    x,q,y=[h.tensor(model,[r[t]]) for t in ['ctx','q','y']]
    mat,banks=state(model,mem,recipe,c,x,q)
    logits=s.segment(model,mem,torch.cat([q,y[:,:-1]],dim=1),banks,False,y.size(1))
    if mat is not None:logits=logits+bonus(model,mem,recipe,mat,q)[:,:y.size(1)]
    values=F.cross_entropy(logits[0],y[0],reduction='none')
    loss=values.mean()
    loss.backward()
    norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
        mem.parameters(), 1.0, error_if_nonfinite=True
    )
    watched={'where':mem[0].copy_path.where.weight,'initial':mem[-1].initial}
    before={k:p.detach().clone() for k,p in watched.items()}
    opt.step()
    delta={k:float((p.detach()-before[k]).abs().max()) for k,p in watched.items()}
    return dict(loss=loss.item(),answer=values[:-1].mean().item(),stop=values[-1].item(),grad=norm.item(),delta=max(delta.values()),**delta)

def fit(model,c,data,p,commit,small=False):
    mem,opt,recipe=setup(model,c,small)
    schedule=plan(c,data)
    assert digest(schedule)==c['order']
    logs=[]
    params=sum(v.numel() for v in mem.parameters() if v.requires_grad)
    for i,(k,j) in enumerate(schedule):
        if c['family']=='repeat':factor=.25 if i<192 else .18
        else:factor=min(1.,(i+1)/12)*(.5 if i<c['steps']*.75 else .15)
        for group in opt.param_groups:group['lr']=group['peak']*factor
        row=update(model,mem,opt,recipe,c,data[k][j])
        logs.append(dict(step=i+1,task=k,index=j,lr=opt.param_groups[0]['lr'],**row))
        if i%48==0 or i+1==c['steps']:print(c['name'],logs[-1],flush=True)
        if i+1 in (c['steps']//2,c['steps']):
            assert any(r['delta']>0 for r in logs)
            sha=h.save(p,c,mem,opt,logs,{})
            commit()
            h.restore(p/f'step{i+1}.pt',c,mem,opt)
    opt.zero_grad(set_to_none=True)
    return mem,recipe,logs,sha,params

@torch.no_grad()
def evaluate(model,c,mem,recipe,ds,tok,small=False):
    out={}
    for k,rows in ds.items():
        a=[]
        for r in rows:
            st=state(model,mem,recipe,c,h.tensor(model,[r['ctx']]),h.tensor(model,[r['q']]))
            ids,stop=m.generate(model,mem,recipe,r['ctx'],r['q'],'native',st,c['limit'])
            z=s.prior.grade(tok,k,r,ids)
            z.update(stop=stop)
            a.append(z)
        out[k]=a
        print(c['name'],k,len(a),sum(v['hit'] for v in a),flush=True)
    return out

def panel(c,ds):return {k:v for k,v in ds.items() if k.startswith('niah')==(c['arm']=='A')}
def validate(c):
    assert c['source']==s.base.digest(__file__) and c['worker']==s.base.digest(m.__file__) and c['base']==s.base.digest(h.__file__)
    assert c['path'] in ['hybrid','neural','copy'] and c['family'] in ['fresh','repeat']
    assert c['steps']==(576 if c['family']=='repeat' else 384 if c['arm']=='A' else 240)
    assert c['adaptive']==(c['arm']=='C') and c['limit']==10
    assert c['family']!='repeat' or (c['sha']==m.prior['A']['sha'] and c['path']=='hybrid')
@app.function(image=image,**dict(m.opts,timeout=4800))
def train(c):
    start=time.monotonic()
    validate(c)
    src=Path('/inputs159.json')
    assert s.base.digest(src)==c['data']
    data=json.loads(src.read_text())
    model=u.load_model().eval().requires_grad_(False)
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    tok=s.old.Tokenizer.from_file('/q3tok.json')
    mem,recipe,logs,sha,params=fit(model,c,data['train'],p,s.base.artifacts.commit)
    elapsed=time.monotonic()-start
    answers=evaluate(model,c,mem,recipe,panel(c,data['test']),tok)
    obj=dict(contract=c,logs=logs,params=params,sha=sha,answers=answers,seconds=time.monotonic()-start,train_seconds=elapsed)
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
