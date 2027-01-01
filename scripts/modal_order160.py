"""Order by copy addressing, paired continuations of adaptive."""
from scripts import modal_p0_159 as w
from jaxtyping import Float
from scripts.modal_p0_159 import m,h,s,g,u,torch,modal,json,time,Path,F,random
NAME='taal-160-order'
DIR=w.DIR.parent/'160_order'
ROOT=w.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
image=h.image.add_local_file(DIR/'data.json','/order160.json')
def plan(c,d):
    result=[]
    rng=random.Random(c['runseed'])
    for stage in d['stages']:
        pools={}
        for k,j in stage:pools.setdefault(k,[]).append(j)
        for indices in pools.values():rng.shuffle(indices)
        for k,j in stage:result.append((k,pools[k].pop()))
    if c['mixed']:rng.shuffle(result)
    return result
def setup(model,c,small):
    mem,opt,recipe=h.setup(model,h.config('C-train'),small)
    cp=mem[0].copy_path
    cp.temp=1.
    cp.address=cp.vocab
    if c['rand']:
        gen=torch.Generator(device=model.device).manual_seed(c['runseed']+4000)
        cp.address=F.normalize(torch.randn(cp.vocab.shape,device=model.device,generator=gen),dim=-1)
    return mem,opt,recipe
def batch(r,small):
    rows=[(r['ctx'],r['q'],r['y'])]
    if 'boundary' in r:
        rooms=[5163,50802,9780,14852,13551,13829]
        if small:rooms=[x%256 for x in rooms]
        sub={x:rooms[(j+1+r['ix']%5)%6] for j,x in enumerate(rooms)}
        swap=lambda ids:[sub.get(x,x) for x in ids]
        a=r['boundary']
        rows.append((r['ctx'][:a]+swap(r['ctx'][a:]),swap(r['q']),swap(r['y'])))
    return rows
def fit(model,c,d,p,commit,small=False,resume=None):
    mem,opt,recipe=setup(model,c,small)
    tape=plan(c,d)
    assert w.digest(tape)==c['order']
    logs,checks=h.restore(resume,c,mem,opt) if resume else ([],{})
    for i in range(len(logs),len(tape)):
        factor=.25 if i<128 else .12 if i<192 else .08
        for group in opt.param_groups:group['lr']=group['peak']*factor
        k,j=tape[i]
        r=d['train'][k][j]
        x,q,y=[h.tensor(model,list(col)) for col in zip(*batch(r,small))]
        opt.zero_grad(set_to_none=True)
        mat,banks=w.state(model,mem,recipe,c,x,q)
        logits=s.segment(model,mem,torch.cat([q,y[:,:-1]],1),banks,False,y.size(1))
        logits=logits+w.bonus(model,mem,recipe,mat,q)[:,:y.size(1)]
        ls=F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction='none').view_as(y)
        loss=ls.mean()
        loss.backward()
        norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
            mem.parameters(), 1.0, error_if_nonfinite=True
        )
        par=mem[0].copy_path.where.weight
        before=par.detach().clone()
        opt.step()
        logs.append(dict(step=i+1,task=k,index=j,ix=r['ix'],batch=len(x),lr=opt.param_groups[0]['lr'],loss=loss.item(),answer=ls[:,0].mean().item(),stop=ls[:,-1].mean().item(),grad=norm.item(),delta=(par.detach()-before).abs().max().item()))
        del mat,banks,logits,ls,loss
        if i%32==0 or i+1==len(tape):print(c['name'],logs[-1],flush=True)
        if i+1 in [128,192,len(tape)] or small and i==0:
            assert any(row['delta']>0 for row in logs)
            sha=h.save(p,c,mem,opt,logs,checks)
            commit()
            h.restore(p/f'step{i+1}.pt',c,mem,opt)
            checks[str(i+1)]=sha
    return mem,recipe,logs,checks
@app.function(image=image,**dict(m.opts,max_containers=12,timeout=4800))
def train(c):
    start=time.monotonic()
    src=Path('/order160.json')
    assert c['source']==s.base.digest(__file__) and c['data']==s.base.digest(src) and c['base']==s.base.digest(h.__file__) and c['helper']==s.base.digest(w.__file__)
    assert c['sha']==h.C_SHA and c['steps']==320 and c['path']=='hybrid'
    data=json.loads(src.read_text())
    model=u.load_model().eval().requires_grad_(False)
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    tok=s.old.Tokenizer.from_file('/q3tok.json')
    mem,recipe,logs,checks=fit(model,c,data,p,s.base.artifacts.commit)
    train_seconds=time.monotonic()-start
    ans=w.evaluate(model,c,mem,recipe,data['test'],tok)
    obj=dict(contract=c,logs=logs,checks=checks,answers=ans,seconds=time.monotonic()-start,train_seconds=train_seconds)
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
