"""Single-seed controlled associative retrieval. No model downloads on import."""
import random,math
from scripts import modal_capacity181 as cap, modal_objectives182 as old
from jaxtyping import Float, Int
from scripts.modal_capacity181 import e,a,torch,s,h,m,modal,F,Path,json,digest,time,patch
NAME='taal-187-micro-binding'
ROOT=a.ROOT.parent/NAME
T=a.D.parent/'187_micro'
app=modal.App(NAME,include_source=False)
image=a.image.add_local_file(T/'panels.json','/micro187.json')
def check(c):
    r=c['recipe']
    # The legacy validator only knows the older step budgets.
    assert r["steps"]==c["limit"]==512
    a.check(dict(r,steps=256))
    assert c['source']==digest(__file__) and c['app']==NAME and c['name']==r['name']
    assert r['wide']==(r['banks']==1) and r['seed']==17201
    assert r['chunk']==512 and r['path']=='neural' and r['levels']==28 and r['mlp']=='silu' and r['width']==0
    assert c['stage'] in 'ABCD' and set(c['mode'])<=set('RKVDH')
    assert not ('H' in c['mode'] and not r['wide'])
    assert not (r['wide'] and set(c['mode']) & set('RD'))
    assert c['name'].replace('-','').isalnum()

def add(model,mem,opt,c):
    old.add_heads(model,mem,opt,c['recipe'])
    d=mem[0].w
    if 'D' in c['mode']:
        # Score both reads with a shared compatibility function plus the usual route.
        mem[0].match187=torch.nn.Sequential(torch.nn.Linear(2*d,32),torch.nn.SiLU(),torch.nn.Linear(32,1,bias=False)).to(model.device)
        opt.add_param_group(dict(params=list(mem[0].match187.parameters()),peak=.003))
    if 'H' in c['mode']:
        mem[0].heads187: Float[torch.Tensor, "H d_m"] = torch.nn.Parameter(
            torch.randn(mem[0].initial[0].size(0), d, device=model.device) * 0.05
        )
        opt.add_param_group(dict(params=[mem[0].heads187],peak=.01))

def write(model,mem,r,batch,cut=512):
    x: Int[torch.Tensor, "B T"] = h.tensor(model,[b['ctx'][:cut] for b in batch])
    n=len(batch[0]['rows'])
    pos: Int[torch.Tensor, "B N"] = h.tensor(model,[[t['pos'] for t in b['rows']] for b in batch])
    # Positions only identify training targets and diagnostic probes. Never mask writes by label.
    pos=pos.clamp_max(cut-1)
    saved=[]
    def take(
        w: tuple[Float[torch.Tensor, "*batch H d_in d_out"], ...],
        mu: tuple[Float[torch.Tensor, "B H d_in d_out"], ...] | tuple[float, ...],
        k: Float[torch.Tensor, "B H C d_m"],
        v: Float[torch.Tensor, "B H C d_m"],
        eta: Float[torch.Tensor, "B H C 1"],
        beta: Float[torch.Tensor, "B H 1 1"],
    ):
        if r['banks']==2:
            kk,vv=k[::2],v[::2]
        else:kk,vv=k,v
        idx: Int[torch.Tensor, "B H N d_m"] = pos[:,None,:,None].expand(-1,kk.size(1),-1,kk.size(-1))
        saved.append((kk.gather(2,idx),vv.gather(2,idx).detach()))
        if 'H' in r['mode']:
            eta=eta*((k*mem[0].heads187[None,:,None]).sum(-1,keepdim=True)*5).softmax(1)*k.size(1)
        return a.update(w,mu,k,v,eta,beta,'dot')
    with patch.object(s.bank.m,'step',take):
        _,weights,_=a.encode(model,mem,r,x)
    assert len(saved)==len(mem)
    st=[tuple(t.repeat_interleave(n,0) for t in w) for w in weights]
    rows=[t for b in batch for t in b['rows']]
    q: Int[torch.Tensor, "R S_query"]
    y: Int[torch.Tensor, "R S_target"]
    q,y=[h.tensor(model,[r[k] for r in rows]) for k in ('q','y')]
    return st,saved,q,y,n

def predict(
    model, mem, r, state, prior: Int[torch.Tensor, "R S_prefix"] | None = None, oracle=False, disable=False
):
    st,saved,q,y,n=state
    prior=y[:,:-1] if prior is None else prior
    last=1 if prior.size(1)==0 else 2
    parts=[]; metrics=[]; reps=[]
    mode=r['mode']
    def recall(
        l,
        u: Float[torch.Tensor, "R S D_model"],
        raw: Float[torch.Tensor, "R S D_q"],
        w,
        route: Float[torch.Tensor, "R 1 S 1"] | None,
        c,
    ) -> Float[torch.Tensor, "R S H*d_m"]:
        k: Float[torch.Tensor, "B H N d_m"]
        v: Float[torch.Tensor, "B H N d_m"]
        k,v=saved[len(parts)]
        z: Float[torch.Tensor, "R H S d_m"] = l.address(raw+l.lora[0](u),0)
        b,heads,_,d=z.shape
        t=q.size(1)-1
        key: Float[torch.Tensor, "R H d_m"] = k.transpose(1,2).reshape(b,heads,d)
        if oracle:
            z=torch.cat([z[:,:,:t],key[:,:,None],z[:,:,t+1:]],2)
        ref: Float[torch.Tensor, "R H S d_m"] = a.read(z,tuple(F.normalize(p,dim=-2) for p in l.initial))
        if r['wide']:
            delta: Float[torch.Tensor, "R H S d_m"] = a.read(z,w)-ref
            g: Float[torch.Tensor, "R H S 1"] = torch.ones_like(z[...,:1])/heads
            if 'H' in mode:
                g=((z*mem[0].heads187[None,:,None]).sum(-1,keepdim=True)*5).softmax(1)
        else:
            x: Float[torch.Tensor, "R H S d_m"]
            y2: Float[torch.Tensor, "R H S d_m"]
            x,y2=[a.read(z,tuple(p[:,i] for p in w)) for i in range(2)]
            g=route.expand(-1,heads,-1,-1)
            if 'D' in mode:
                def score(read: Float[torch.Tensor, "R H S d_m"]) -> Float[torch.Tensor, "R H S 1"]:
                    return mem[0].match187(torch.cat((z*math.sqrt(d),F.rms_norm(read-ref,(d,),eps=1e-12)),dim=-1))
                g=(g.clamp(-.999,.999).atanh()+score(x)-score(y2)).tanh()
            delta=(x+y2)/2-ref+(x-y2)*g/2
        read: Float[torch.Tensor, "R H S d_m"] = F.rms_norm(delta,(d,),eps=1e-12)
        if 'H' in mode:read=read*g*heads
        if not disable:
            queries: Float[torch.Tensor, "B H N d_m"] = z[:,:,t].view(-1,n,heads,d).transpose(1,2)
            sim: Float[torch.Tensor, "B H N N"] = queries@k.transpose(-1,-2)
            target: Float[torch.Tensor, "R H d_m"] = v.transpose(1,2).reshape(b,heads,d)
            simv: Float[torch.Tensor, "R H"] = (
                F.normalize(delta[:, :, t], dim=-1) * F.normalize(target, dim=-1)
            ).sum(-1)
            metrics.append((sim,simv,g[:,:,t,0]))
        out: Float[torch.Tensor, "R S H*d_m"] = (
            read.transpose(1, 2) * F.silu(l.gate(u)).unsqueeze(-1)
        ).flatten(2)
        parts.append(out[:,-last:])
        return out
    with patch.object(a,'recall',recall):
        logits: Float[torch.Tensor, "R S_logits vocab_size"] = old.native(
            model, mem, r, (None, None if disable else st, None), q, prior, last
        )
    if disable:return logits,None,None,None
    rep: Float[torch.Tensor, "R S_logits H*d_m"] = torch.stack(parts).mean(0)
    aux: Float[torch.Tensor, "R S_logits vocab_size"] = 32 * (
        F.normalize(mem[0].decode182(rep), dim=-1) @ mem[0].copy_path.vocab.T
    )
    sims: Float[torch.Tensor, "L B H N N"]
    vals: Float[torch.Tensor, "L R H"]
    gates: Float[torch.Tensor, "L R H"]
    sims,vals,gates=[torch.stack(z) for z in zip(*metrics)]
    return logits+aux,aux,(sims,vals,gates),rep

def train(model,mem,opt,r,batch,i):
    opt.zero_grad(set_to_none=True)
    for group in opt.param_groups:group['lr']=group['peak']*r['rate']*min(i/12,1.)
    state=write(model,mem,r,batch)
    st,_,q,y,n=state
    logits,aux,(sim,vals,g),_=predict(model,mem,r,state)
    nll: Float[torch.Tensor, "R S_target"] = F.cross_entropy(
        logits.flatten(0, 1), y.flatten(), reduction="none"
    ).view_as(y)
    obj: Float[torch.Tensor, ""] = nll.mean()+.2*F.cross_entropy(aux[:,0],y[:,0])
    extras={}
    if 'K' in r['mode']:
        labels: Int[torch.Tensor, "L B H N"] = torch.arange(n,device=q.device).expand(*sim.shape[:-2],n)
        extras['key']=.25*F.cross_entropy((sim*10).flatten(0,-2),labels.flatten())
    if 'V' in r['mode']:
        extras['value']=.25*(2-2*vals.mean())
    if 'R' in r['mode']:
        route: Float[torch.Tensor, "B N"] = g.mean((0,2)).view(-1,n)
        extras['route']=.2*(route.sum(1).square().mean()+1-route.square().mean())
    if 'H' in r['mode']:
        probs: Float[torch.Tensor, "L B N H"] = g.reshape(len(mem),-1,n,g.size(-1))
        overlap: Float[torch.Tensor, "L B N N"] = probs@probs.transpose(-2,-1)
        extras['head']=.2*((overlap.sum((-1,-2))-overlap.diagonal(dim1=-2,dim2=-1).sum(-1))/(n*(n-1))).mean()
    extra=sum(extras.values())
    cos=None
    if extras and r['mode']!='R' and i in (1,64,128):
        params=[l.lora[0][-1].weight for l in mem[-4:]]
        def grad(z):
            return torch.cat([v.flatten() for v in torch.autograd.grad(z,params,retain_graph=True,allow_unused=True) if v is not None])
        cos=F.cosine_similarity(grad(obj),grad(extra),dim=0).item()
    total=obj+extra
    total.backward()
    norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
        mem.parameters(), 1.0, error_if_nonfinite=True
    )
    watch=mem[0].decode182.weight
    before=watch.detach().clone()
    opt.step()
    log=dict(step=i,loss=total.item(),answer=nll[:,0].mean().item(),stop=nll[:,1].mean().item(),norm=norm.item(),delta=(watch-before).abs().max().item(),cos=cos,first=int((logits[:,0].argmax(-1)==y[:,0]).sum()),n=len(y),extra={k:v.item() for k,v in extras.items()})
    if i==1 or i%32==0:print(r['name'],log,flush=True)
    return log

@torch.no_grad()
def evaluate(model,mem,r,data,details=False):
    items=[]
    for j in range(0,len(data),4):
        batch=data[j:j+4]
        state=write(model,mem,r,batch)
        _,_,q,y,n=state
        z,_,(sim,vals,g),rep=predict(model,mem,r,state)
        # Causal first logits do not see the next token. Verify against prompt-only inference.
        first: Int[torch.Tensor, "R"] = z[:,0].argmax(-1)
        if details:
            prompt: Float[torch.Tensor, "R vocab_size"] = predict(model,mem,r,state,prior=q[:,:0])[0][:,0]
            first=prompt.argmax(-1)
            stop: Int[torch.Tensor, "R"] = predict(model,mem,r,state,prior=first[:,None])[0][:,1].argmax(-1)
            oracle: Int[torch.Tensor, "R"] = predict(model, mem, r, state, prior=q[:, :0], oracle=True)[0][
                :, 0
            ].argmax(-1)
            if j<12:
                off: Int[torch.Tensor, "R"] = predict(model, mem, r, state, prior=q[:, :0], disable=True)[0][
                    :, 0
                ].argmax(-1)
                prefixes=[]
                for end in ([128] if n==1 else [128,256] if n==3 else [128]):
                    sub=[dict(b,rows=[row for row in b['rows'] if row['pos']<end]) for b in batch]
                    pstate=write(model,mem,r,sub,end)
                    pred=predict(model,mem,r,pstate,prior=pstate[2][:,:0])[0][:,0].argmax(-1)
                    prefixes.append(pred.reshape(len(batch),-1).tolist())
        else:stop=z[:,1].argmax(-1)
        for b,passage in enumerate(batch):
            for t,row in enumerate(passage['rows']):
                idx=b*n+t
                token=int(first[idx])
                record=dict(p=j+b,key=row['key'],pos=row['pos'],gold=row['y'][0],pred=token,exact=token==row['y'][0] and int(stop[idx]) in (151643,r['eos']))
                if details:
                    record.update(oracle=int(oracle[idx]),eos=int(stop[idx]),forced_first=int(z[idx,0].argmax()),sim=sim[:,b,:,t].mean(0).tolist(),alignment=float(vals[:,idx].mean()),gate=g[:,idx].mean(0).tolist(),read=rep[idx,0].half().tolist())
                    if j<12:
                        record.update(off=int(off[idx]),prefix=[v[b][t] for v in prefixes if t<len(v[b])])
                items.append(record)
    return items

def work(model,c,ds,p,commit,limit=512):
    mem,opt,logs=e.init(model,c)
    r=c['recipe']
    if r['wide']:cap.widen(mem,opt)
    add(model,mem,opt,c)
    data=ds[c['stage']]
    rng=random.Random(17201)
    queue=[]
    start=time.monotonic()
    gates=[]
    for i in range(1,limit+1):
        if not queue:
            queue=data.copy()
            rng.shuffle(queue)
        batch=[queue.pop(),queue.pop()]
        logs.append(train(model,mem,opt,r,batch,i))
        if i>=len(data)//2 and i%32==0:
            recent=logs[-32:]
            rate=sum(t['first'] for t in recent)/sum(t['n'] for t in recent)
            if rate>.93:
                result=evaluate(model,mem,r,data)
                gates.append([i,sum(t['exact'] for t in result),len(result)])
                if all(t['exact'] for t in result):break
            if i>=128 and rate<.45:break
            if i>=192 and rate<.75:break
            if i>=256 and rate<.9:break
            if time.monotonic()-start>280:break
    sha=h.save(p,c,mem,opt,logs,{})
    ck=p/f'step{len(logs)}.pt'
    assert digest(ck)==sha and h.restore(ck,c,mem,opt)[0]==logs
    commit()
    results=evaluate(model,mem,r,data,True)
    return dict(contract=c,logs=logs,checks={str(len(logs)):sha},gates=gates,answers=results,state=sum(t.numel() for l in mem for t in l.initial)*r['banks'])

@app.function(image=image,**dict(m.opts,max_containers=8,timeout=600))
def run(c):
    check(c)
    t=time.monotonic()
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    assert digest('/micro187.json')==c['data']
    ds=json.loads(Path('/micro187.json').read_text())
    o=work(a.b.load(c['recipe']),c,ds,p,s.base.artifacts.commit,c["limit"])
    o['seconds']=time.monotonic()-t
    (p/'result.json').write_text(json.dumps(o,allow_nan=False))
    s.base.artifacts.commit()
    return o
