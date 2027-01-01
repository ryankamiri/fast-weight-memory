"""Study 188. One fixed training stream, three objectives, disjoint intervention panels."""
from scripts import modal_micro187 as w
from jaxtyping import Float
from scripts.modal_micro187 import a,s,h,m,e,cap,torch,random,json,time,digest,Path,modal,F
NAME='taal-188-selection'
ROOT=a.ROOT.parent/NAME
T=w.T.parent/'188_selection'
app=modal.App(NAME,include_source=False)
image=w.image.add_local_file(T/'tests.json','/tests188.json')

def check(c):
    r=c['recipe']
    w.check(c['origin'])
    assert c['source']==digest(__file__) and c['app']==NAME
    assert c['origin']['stage']=='C' and r['wide'] and r['norm'] and r['inject']=='kv'
    assert (r['mode'],c['start']) in [('',128),('V',192),('VM',0)]
    assert r==dict(c['origin']['recipe'],mode=r['mode'],name=c['name'],steps=360)
    assert c['name'].replace('-','').isalnum() and c['end']==360
    assert (not c['start'] or r['mode']==c['origin']['mode'])

def margin_step(model,mem,opt,r,batch,i):
    opt.zero_grad(set_to_none=True)
    for group in opt.param_groups:group['lr']=group['peak']*r['rate']*min(i/12,1.)
    state=w.write(model,mem,r,batch)
    _,_,_,y,n=state
    assert n==2
    logits,aux,(_,vals,_),_=w.predict(model,mem,r,state)
    nll=F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction='none').view_as(y)
    obj=nll.mean()+.2*F.cross_entropy(aux[:,0],y[:,0])
    idx=torch.arange(len(y),device=y.device)
    gold=y[:,0]
    rival=gold[idx^1]
    assert (gold!=rival).all()
    gap=logits[idx,0,gold]-logits[idx,0,rival]
    val=.25*(2-2*vals.mean())
    penalty=.25*F.softplus(1-gap).mean()
    total=obj+val+penalty
    total.backward()
    norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
        mem.parameters(), 1.0, error_if_nonfinite=True
    )
    watch=mem[0].decode182.weight
    before=watch.detach().clone()
    opt.step()
    return dict(step=i,loss=total.item(),answer=nll[:,0].mean().item(),stop=nll[:,1].mean().item(),norm=norm.item(),delta=(watch-before).abs().max().item(),first=int((logits[:,0].argmax(-1)==gold).sum()),n=len(y),extra=dict(value=val.item(),margin=penalty.item()))

@torch.no_grad()
def test(model,mem,r,data):
    records=[]
    for j in range(0,len(data),4):
        batch=data[j:j+4]
        state=w.write(model,mem,r,batch)
        _,_,q,y,n=state
        pred=w.predict(model,mem,r,state,prior=q[:,:0])[0][:,0].argmax(-1)
        stop=w.predict(model,mem,r,state,prior=pred[:,None])[0][:,1].argmax(-1)
        records.extend([dict(gold=int(g),pred=int(t),stop=int(u),exact=int(g)==int(t) and int(u) in (151643,r['eos'])) for g,t,u in zip(y[:,0],pred,stop)])
    return records

def work(model,c,data,tests,p,commit,ck=None):
    r=c['recipe']
    mem,opt,logs=e.init(model,c)
    cap.widen(mem,opt)
    w.add(model,mem,opt,c)
    if c['start']:
        assert digest(ck)==c['parent_sha']
        logs=h.restore(ck,c['origin'],mem,opt)[0]
        assert len(logs)==c['start']
    rng=random.Random(17201)
    queue=[]
    checks={}
    curves={}
    for i in range(1,c['end']+1):
        if not queue:
            queue=data.copy()
            rng.shuffle(queue)
        batch=[queue.pop(),queue.pop()]
        if i<=c['start']:continue
        fn=margin_step if r['mode']=='VM' else w.train
        log=fn(model,mem,opt,r,batch,i)
        logs.append(log)
        if i==c['start']+1 or i%72==0:print(c['name'],i,log['answer'],log['delta'],flush=True)
        if i in [216,288]:
            ans=w.evaluate(model,mem,r,data)
            curves[i]=[sum(t['exact'] for t in ans),sum(x['exact'] and y['exact'] for x,y in zip(ans[::2],ans[1::2]))]
        if i in (216,c['end']):
            sha=h.save(p,c,mem,opt,logs,checks.copy())
            file=p/f'step{i}.pt'
            assert digest(file)==sha and h.restore(file,c,mem,opt)[0]==logs
            checks[str(i)]=sha
            commit()
    ans=w.evaluate(model,mem,r,data,True)
    diag={k:test(model,mem,r,v) for k,v in tests.items()}
    return dict(contract=c,logs=logs,checks=checks,answers=ans,diagnostics=diag,curves={str(k):v for k,v in curves.items()})

@app.function(image=image,**dict(m.opts,max_containers=3,timeout=600))
def run(c):
    check(c)
    t=time.monotonic()
    s.base.artifacts.reload()
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    assert digest('/micro187.json')==c['origin']['data'] and digest('/tests188.json')==c['tests']
    data=json.loads(Path('/micro187.json').read_bytes())['C']
    tests=json.loads(Path('/tests188.json').read_bytes())
    ck=w.ROOT/c['origin']['name']/f"step{c['start']}.pt"
    o=work(a.b.load(c['recipe']),c,data,tests,p,s.base.artifacts.commit,ck)
    o['seconds']=time.monotonic()-t
    (p/'result.json').write_text(json.dumps(o,allow_nan=False))
    s.base.artifacts.commit()
    return o
