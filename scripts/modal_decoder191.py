"""Three batched, independently optimized decoder copies on the same frozen reads."""
from scripts import modal_continue189 as prev
from jaxtyping import Float
from scripts.modal_continue189 import w,a,s,h,m,e,cap,torch,json,time,digest,Path,modal
from torch.nn import functional as F
NAME='taal-191-frozen-decoders'
ROOT=a.ROOT.parent/NAME
T=w.T.parent/'191_decode'
app=modal.App(NAME,include_source=False)
image=prev.parent.image.add_local_file(T/'data.json','/data191.json')
ARMS=['ce','reconstruction','contrast']
def check(c):
    prev.check(c['origin'])
    assert c['source']==digest(__file__) and c['app']==NAME
    assert c['name']=='step576-frozen-three-decoders' and c['step']==576
    assert c['arms']==ARMS and c['lr']==.0005 and c['epochs']==16 and c['batch']==24

@torch.no_grad()
def features(model,mem,r,rows,verify):
    for i in range(0,len(rows),4):
        b=rows[i:i+4]
        state=w.write(model,mem,r,b)
        _,_,q,y,_=state
        z,aux,_,rep=w.predict(model,mem,r,state)
        if verify and i==0:
            natural=w.predict(model,mem,r,state,prior=q[:,:0])[0][:,0]
            assert torch.equal(z[:,0].argmax(-1),natural.argmax(-1))
        yield rep,z-aux,y

def project(weights,x):
    return F.normalize(x.unsqueeze(0)@weights.transpose(1,2),dim=-1,eps=1e-12)
def scores(weights,x,native,vocab):
    aux=32*(project(weights,x.flatten(0,1))@vocab.T)
    return aux.view(weights.size(0),*native.shape)+native[None]

def fit(c,ds,cache,initial,vocab,p):
    x,base,y=[torch.cat(z,0) for z in zip(*cache)]
    del cache
    device=x.device
    eligible=torch.tensor(ds['train'],device=device)
    targets=(y[:,0,None]==eligible[None,:])
    assert targets.sum()==len(y)
    labels=targets.long().argmax(1)
    weights=torch.nn.Parameter(initial.repeat(3,1,1))
    opt=torch.optim.AdamW([weights],lr=c['lr'],weight_decay=.01)
    g=torch.Generator().manual_seed(17201)
    logs=[]
    for epoch in range(1,c['epochs']+1):
        # Keep the two questions from each state together.
        order=torch.randperm(len(y)//2,generator=g)
        for j in order.split(c['batch']//2):
            ids=torch.stack((j*2,j*2+1),1).flatten().to(device)
            t=y[ids]
            vec=project(weights,x[ids,0])
            aux=32*(vec[0]@vocab.T)
            ce: Float[torch.Tensor, ""] = F.cross_entropy(
                base[ids, 0] + aux, t[:, 0]
            ) + 0.4 * F.cross_entropy(aux, t[:, 0])
            recon=(vec[1]-vocab[t[:,0]]).square().sum(-1).mean()
            contrast: Float[torch.Tensor, ""] = F.cross_entropy((vec[2]@vocab[eligible].T)/.07,labels[ids])
            # Same stop supervision in all arms. CE matches Study 188's scaling.
            end=scores(weights,x[ids,1:],base[ids,1:],vocab)[:,:,0]
            stop=F.cross_entropy(end.flatten(0,1),t[:,1].repeat(3),reduction='none').view(3,-1).mean(1)
            loss=(torch.stack([ce,recon,contrast])+stop)*.5
            opt.zero_grad(set_to_none=True)
            loss.sum().backward()
            with torch.no_grad():
                norm=weights.grad.flatten(1).norm(dim=1)
                assert torch.isfinite(norm).all()
                weights.grad.div_(norm.clamp_min(1)[:,None,None])
            opt.step()
        with torch.no_grad():
            change=(weights-initial).flatten(1).norm(dim=1).tolist()
            assert min(change)>0
            logs.append(dict(epoch=epoch,loss=loss.tolist(),change=change,step=int(opt.state[weights]['step'])))
            if epoch in (1,4,8,16):print('parallel updates',logs[-1],flush=True)
    ck=p/'decoders.pt'
    torch.save(dict(contract=c,weights=weights.detach(),optimizer=opt.state_dict(),rng=g.get_state(),logs=logs),ck)
    restored=torch.load(ck,map_location=device,weights_only=True)
    assert torch.equal(restored['weights'],weights) and restored['contract']==c
    return restored['weights'],logs,digest(ck)

@torch.no_grad()
def measure(weights,iterator,vocab):
    result=[]
    for rep,base,y in iterator:
        z=scores(weights,rep,base,vocab)
        pred=z[:, :,0].argmax(-1)
        # When first token misses, exact is already false. Otherwise the gold prefix is greedy.
        stop=z[:,:,1].argmax(-1)
        correct=pred==y[None,:,0]
        rank=1+(z[:,:,0]>z[:,:,0].gather(2,y[None,:,0,None].expand(len(weights),-1,1))).sum(-1)
        result.extend(torch.stack([pred,torch.where(correct,stop,-1),rank],-1).transpose(0,1).tolist())
    return result

def work(model,c,ds,ck,p,commit):
    parent=c['origin']['origin']
    r=parent['recipe']
    mem,opt,_=e.init(model,parent)
    cap.widen(mem,opt)
    w.add(model,mem,opt,parent)
    assert digest(ck)==c['sha']
    logs=h.restore(ck,c['origin'],mem,opt)[0]
    assert len(logs)==c['step']
    audit=prev.audit(opt,len(logs))
    model.eval().requires_grad_(False)
    mem.eval().requires_grad_(False)
    frozen=list(model.parameters())+list(mem.parameters())
    versions=[v._version for v in frozen]
    initial=mem[0].decode182.weight.detach().clone()
    vocab=mem[0].copy_path.vocab.detach()
    assert torch.allclose(vocab[:256],F.normalize(model.model.embed_tokens.weight[:256].detach(),dim=-1))
    print('verified frozen parent',audit,flush=True)
    cache=list(features(model,mem,r,ds['fit'],True))
    dec,history,sha=fit(c,ds,cache,initial,vocab,p)
    commit()
    weights=torch.cat([initial[None],dec],0)
    results={'fit':measure(weights,cache,vocab)}
    del cache
    for k,data in ds['tests'].items():
        results[k]=measure(weights,features(model,mem,r,data,True),vocab)
        print('evaluated',k,len(results[k]),flush=True)
    assert versions==[v._version for v in frozen] and prev.audit(opt,len(logs))==audit
    assert torch.equal(initial,mem[0].decode182.weight)
    return dict(contract=c,results=results,history=history,audit=audit,decoder_sha=sha)

@app.function(image=image,**dict(m.opts,max_containers=1,timeout=780))
def run(c):
    check(c)
    begin=time.monotonic()
    s.base.artifacts.reload()
    ck=prev.ROOT/c['origin']['name']/'step576.pt'
    assert digest('/data191.json')==c['data']
    ds=json.loads(Path('/data191.json').read_bytes())
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    o=work(a.b.load(c['origin']['origin']['recipe']),c,ds,ck,p,s.base.artifacts.commit)
    o['seconds']=time.monotonic()-begin
    (p/'result.json').write_text(json.dumps(o,allow_nan=False))
    s.base.artifacts.commit()
    return o
