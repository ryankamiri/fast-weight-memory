"""Shared frozen forward, five independent batched decoder optimizers."""
from scripts import modal_partners194 as last
from jaxtyping import Bool, Int
from scripts.modal_partners194 import old,dec,prev,w,a,s,h,m,e,cap,torch,json,time,digest,Path,modal,F
NAME='taal-195-counterfactual'
ROOT=a.ROOT.parent/NAME
T=w.T.parent/'195_objective'
app=modal.App(NAME,include_source=False)
image=last.image
arms=['base','reconstruct','edit','split','edit-split']

def check(c):
    last.check(c['ref'])
    assert c['source']==digest(__file__) and c['app']==NAME and c['arms']==arms
    assert c['name']=='paired-decoder-5way' and c['steps']==512 and c['data']==c['ref']['data']
    assert c['ref']['arm']=='fresh'

def setup(model,c,ck):
    parent=c['origin']['origin']
    model.eval().requires_grad_(False)
    mem,opt,_=e.init(model,parent)
    cap.widen(mem,opt)
    w.add(model,mem,opt,parent)
    assert digest(ck)==c['sha']
    assert len(h.restore(ck,c['origin'],mem,opt)[0])==c['step']
    mem.eval().requires_grad_(False)
    return mem,parent['recipe']

def measure(heads,stopheads,it,vocab):
    res=[]
    for rep,z,y in it:
        scores=dec.scores(heads,rep[:,:1],z[:,:1],vocab)[:,:,0]
        pred=scores.argmax(-1)
        stop=dec.scores(stopheads,rep[:,1:],z[:,1:],vocab)[:,:,0].argmax(-1)
        target=y[None,:,0].expand(len(heads),-1)
        rank=1+(scores>scores.gather(2,target.unsqueeze(-1))).sum(-1)
        res.extend(torch.stack([pred,torch.where(pred==target,stop,-1),rank],-1).transpose(0,1).tolist())
    return res

def work(model,c,ds,ck,p,commit,pilot):
    ref=c['ref']
    mem,r=setup(model,ref,ck)
    assert digest(pilot)==ref['pilot']
    state=torch.load(pilot,map_location='cpu',weights_only=True)
    assert state['contract']==ref['decoder']
    vocab=mem[0].copy_path.vocab
    initial=state['weight'].to(model.device)
    params=[torch.nn.Parameter(initial.clone()) for _ in arms]
    import copy
    opts=[]
    for param in params:
        opt=torch.optim.AdamW([param])
        opt.load_state_dict(copy.deepcopy(state['opt']))
        assert int(opt.state[param]['step'])==ref['steps']
        opts.append(opt)
    rows=[x for pair in zip(ds['fit']['replay'],ds['fit']['fresh']) for x in pair]
    assert len(rows)==c['steps']*8
    n=len(rows)*2
    x=torch.empty(n,2,initial.size(1),device=model.device)
    z=torch.empty(n,2,len(vocab),device=model.device)
    y: Int[torch.Tensor, "n 2"] = torch.empty(n,2,dtype=torch.long,device=model.device)
    i=0
    for xx,zz,yy in dec.features(model,mem,r,rows,True):
        j=i+len(xx)
        x[i:j],z[i:j],y[i:j]=xx,zz,yy
        i=j
        if i%1024==0:print('cached',i,flush=True)
    assert i==n and torch.equal(y[::4],y[2::4]) and (y[1::4,0]!=y[3::4,0]).all()
    logs=[]
    rng=torch.Generator().manual_seed(17201)
    split: Bool[torch.Tensor, "5"] = torch.tensor([False,False,False,True,True],device=x.device)
    for _ in range(2):
        for b in torch.randperm(n//4,generator=rng).split(8):
            ix=(b[:,None]*4+torch.arange(4)).flatten().to(x.device)
            rep=dec.project(torch.stack(params),x[ix].flatten(0,1)).view(5,-1,2,x.size(-1))
            aux=32*(rep@vocab.T)
            logits=z[ix]+aux
            target=y[ix].expand(5,-1,-1)
            nll=F.cross_entropy(logits.flatten(0,2),target.flatten(),reduction='none').view_as(target).mean(1)
            ce=F.cross_entropy(aux[:,:,0].flatten(0,1),target[:,:,0].flatten(),reduction='none').view(5,-1).mean(1)
            error=rep[:,:,0]-vocab[target[:,:,0]]
            recon=error.square().sum(-1).mean(1)
            edit=(error[:,::4]-error[:,2::4]).square().sum(-1).mean(1)+(error[:,1::4]-error[:,3::4]).square().sum(-1).mean(1)
            loss=.5*(nll[:,0]+(~split)*nll[:,1])+.2*ce+torch.stack([ce[0]*0,recon[1],edit[2],ce[3]*0,edit[4]])
            for opt in opts:opt.zero_grad(set_to_none=True)
            loss.sum().backward()
            for opt,param in zip(opts,params):
                torch.nn.utils.clip_grad_norm_([param],1.,error_if_nonfinite=True)
                opt.step()
            logs.append(loss.detach().tolist())
            if len(logs)==1 or len(logs)%128==0:print('updates',len(logs),logs[-1],flush=True)
    assert len(logs)==c['steps']
    heads=torch.stack(params).detach()
    stops=torch.where(split[:,None,None],initial,heads)
    assert all(int(o.state[t]['step'])==ref['steps']+c['steps'] and not torch.equal(t,initial) for t,o in zip(params,opts))
    dest=p/'heads.pt'
    torch.save(dict(contract=c,heads=heads,stops=stops,opts=[o.state_dict() for o in opts],logs=logs),dest)
    assert torch.equal(torch.load(dest,weights_only=True,map_location='cpu')['heads'],heads.cpu())
    commit()
    results={}
    for k,data in ds['tests'].items():
        results[k]=measure(heads,stops,dec.features(model,mem,r,data,True),vocab)
        print('scored',k,len(results[k]),flush=True)
    assert digest(ck)==ref['sha'] and digest(pilot)==ref['pilot']
    return dict(contract=c,logs=logs,results=results,checkpoint=digest(dest))

@app.function(image=image,**dict(m.opts,max_containers=1,timeout=900))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    assert digest('/data194.json')==c['data']
    ds=json.loads(Path('/data194.json').read_bytes())
    ref=c['ref']
    ck=prev.ROOT/ref['origin']['name']/'step576.pt'
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    obj=work(a.b.load(ref['origin']['origin']['recipe']),c,ds,ck,p,s.base.artifacts.commit,old.ROOT/ref['decoder']['name']/'pilot.pt')
    obj['seconds']=time.monotonic()-start
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
