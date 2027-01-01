"""One wide neural bank. Controlled sequence, persistence and selection pilots."""
from scripts import modal_invariance201 as par
from architectures.taal.qwen import memory_shapes as ms
from jaxtyping import Bool, Float, Int
from scripts.modal_invariance201 import diag,first,prev,a,s,h,m,torch,json,time,digest,Path,modal,F
from unittest.mock import patch
import random,math
NAME='taal-203-neural-skills'
ROOT=par.ROOT.parent/NAME
T=par.T.parent/'203_skills'
app=modal.App(NAME,include_source=False)
image=par.image.add_local_file(T/'data.json','/skills203.json')
choices=dict(A6='direct',A7='position',A8='reconstruct',A9='stop',B6='gate',B7='half',B8='preserve',B9='mse',C6='contrast',C7='align',C8='edit',C9='wider',C10='dual')
def check(c):
    par.check(c['parent'])
    assert c['parent']['arm']=='reversal' and c['source']==digest(__file__)
    assert c['app']==NAME and c['name'].replace('-','').isalnum()
    assert c['arm'] in ['base',*choices.values()] and c['steps'] in (192,576)
    assert c['task'] in 'A1 A2 A3 A4 A5 B1 B2 B3 B4 C2 C3 C4 C5'.split()

def work(model,c,ds,ck,pilot,p,commit):
    ref=c['parent']['parent']['parent']['ref']
    mem,r=first.setup(model,ref,ck)
    assert digest(pilot)==c['pilot']
    state=torch.load(pilot,map_location='cpu',weights_only=True)
    assert state['contract']==c['parent']
    vocab: Float[torch.Tensor, "vocab_size D_model"] = mem[0].copy_path.vocab
    ad=diag.Adapter(vocab,mem[0].w,'address')
    ad.load_state_dict(state['adapter'])
    head: Float[torch.Tensor, "D_model H*d_m"] = torch.nn.Parameter(state['head'].to(model.device).clone())
    opt=torch.optim.AdamW([head])
    opt.add_param_group(dict(params=list(ad.parameters())))
    opt.load_state_dict(state['opt'])
    offset=int(opt.state[head]['step'])
    task,arm=c['task'],c['arm']
    dev=model.device
    torch.manual_seed(203)
    d=mem[0].w
    extra=torch.nn.ParameterDict()
    def add(name,*shape):
        extra[name]=torch.nn.Parameter(torch.zeros(*shape,device=dev))
    if arm=='position':add('pos',9,d)
    if arm=='stop':add('halt',head.size(1)+9)
    if arm=='gate':add('gate',d)
    if arm=='dual':
        add('route',d)
        add('choose',d)
        torch.nn.init.normal_(extra['route'],std=.1)
    if len(extra):opt.add_param_group(dict(params=list(extra.parameters()),lr=.003))
    params=[head,*ad.parameters(),*extra.parameters()]
    n=len(ds[task]['train'][0]['rows'])
    def write(bs,track=False):
        ids: Int[torch.Tensor, "B T"] = h.tensor(model,[b['ctx'] for b in bs])
        slots=h.tensor(model,[[t['pos'] for t in b['rows']] for b in bs])
        loc: Float[torch.Tensor, "B 1 T d_m"] = ad.address(ids,vocab)
        count=0
        keys=[];history=[]; changes=[]
        def step(
            w: ms.Weights,
            mu: ms.Momentum,
            k: ms.WriteVectors,
            v: ms.WriteVectors,
            eta: ms.WriteStrength,
            beta: ms.MomentumCoefficient,
        ) -> ms.WriteState:
            nonlocal count
            i=count//len(mem)
            count+=1
            k=F.normalize(k+.15*loc[:,:,512*i:512*(i+1)],dim=-1)
            if not i:keys.append(k.gather(2,slots[:,None,:,None].expand(-1,k.size(1),-1,d)))
            if arm=='gate':eta=eta*2*torch.sigmoid((k*extra['gate']).sum(-1,keepdim=True)*10)
            if arm=='half':eta=.5*eta
            if arm=='wider' and not i:
                u,t=w
                w=(torch.cat([u,u.roll(1,-2)],-1),F.normalize(torch.cat([t,t.roll(1,-1)],-2),dim=-2))
            if arm=='dual':
                prob=torch.sigmoid((k*extra['route']).sum(-1,keepdim=True)*10)
                eta=torch.cat([eta*2*prob,eta*2*(1-prob)])
                v=v.repeat(2,1,1,1)
                k=k.repeat(2,1,1,1)
                beta=torch.cat([beta,beta])
            new: ms.Weights
            vel: ms.Momentum
            new,vel=a.update(w,mu,k,v@ad.value,eta,beta,'mse' if arm=='mse' else 'dot')
            if track or arm=='preserve':
                if len(history)<=i:history.append([])
                history[i].append(new)
            if track:
                changes.append(torch.cat([(u-t).flatten(1) for u,t in zip(new,w)],1)[:,::97])
            return new,vel
        with patch.object(s.bank.m,'step',step):
            _,banks,cache=a.encode(model,mem,r,ids)
        assert count==len(mem)*(ids.size(1)//512) and cache is None
        return banks,keys,history,changes
    def read(bs, banks, keys, prior: Int[torch.Tensor, "R S_prefix"] | None = None):
        rows=[t for b in bs for t in b['rows']]
        q: Int[torch.Tensor, "R S_query"] = h.tensor(model,[t['q'] for t in rows])
        L=max(len(t['y']) for t in rows)
        y: Int[torch.Tensor, "R S_target"] = h.tensor(
            model, [t["y"] + [r["eos"]] * (L - len(t["y"])) for t in rows]
        )
        mask: Bool[torch.Tensor, "R S_target"] = (
            torch.arange(L, device=dev)[None, :] < h.tensor(model, [len(t["y"]) for t in rows])[:, None]
        )
        if prior is None:prior=y[:,:-1]
        size=prior.size(1)+1
        addr: Float[torch.Tensor, "R 1 S d_m"] = ad.address(torch.cat([q,prior],1),vocab)
        parts: list[Float[torch.Tensor, "R S_logits H*d_m"]] = []
        sims = []
        def recall(
            l,
            u: Float[torch.Tensor, "R S D_model"],
            raw: Float[torch.Tensor, "R S D_q"],
            w: ms.Weights,
            route: Float[torch.Tensor, "R 1 S 1"] | None,
            recipe,
        ) -> ms.LayerRead:
            z: ms.HeadRead = F.normalize(l.address(raw+l.lora[0](u),0)+.15*addr,dim=-1)
            if arm=='position':
                z=torch.cat([z[:,:,:-size],F.normalize(z[:,:,-size:]+extra['pos'][:size],dim=-1)],2)
            if arm=='align':
                k=keys[len(parts)]
                sims.append(z[:,:,-size].view(len(bs),n,k.size(1),d).transpose(1,2)@k.transpose(-1,-2))
            init: ms.Weights = tuple(F.normalize(t,dim=-2) for t in l.initial)
            if arm=='wider':
                x,t=init
                init=(torch.cat([x,x.roll(1,-2)],-1),F.normalize(torch.cat([t,t.roll(1,-1)],-2),dim=-2))
            def apply(weights: ms.Weights) -> ms.HeadRead:
                return a.read(z,tuple(t.repeat_interleave(n,0) for t in weights))
            if arm=='dual':
                left,right=zip(*(t.chunk(2) for t in w))
                prob=torch.sigmoid((z*extra['choose']).sum(-1,keepdim=True)*10)
                val: ms.HeadRead = apply(left)*prob+apply(right)*(1-prob)
            else:val=apply(w)
            delta: ms.HeadRead = F.rms_norm(val-a.read(z,init),(d,),eps=1e-12)
            out: ms.LayerRead = (delta.transpose(1,2)*F.silu(l.gate(u)).unsqueeze(-1)).flatten(2)
            parts.append(out[:,-size:])
            return out
        with patch.object(a,'recall',recall):
            z: ms.Logits = a.logits(model,mem,r,(None,banks,None),q,prior,size)
        x: Float[torch.Tensor, "R S_logits H*d_m"] = torch.stack(parts).mean(0)
        rep: Float[torch.Tensor, "R S_logits D_model"] = F.normalize(F.linear(x,head),dim=-1)
        aux: ms.Logits = 32*(rep@vocab.T)
        scores: ms.Logits = z+aux
        scores[:,0]=aux[:,0]
        if arm=='stop':
            v: Float[torch.Tensor, "H*d_m+9"] = extra['halt']
            scores[:,:,r['eos']]+=10*(F.normalize(x,dim=-1)@v[:-9]+v[-9:][:size])
        return scores,aux,rep,y,mask,sims,x
    train,test=[ds[task][key] for key in ('train','test')]
    bsize=2 if n<5 else 1
    def pairs(i):
        if task=='C3':return [train[4*(i%(len(train)//4))+i//4%2+j] for j in (0,2)]
        j=i*bsize%len(train)
        return train[j:j+bsize]
    @torch.no_grad()
    def evaluate(data,full=False):
        records=[]
        for off in range(0,len(data),bsize):
            bs=data[off:off+bsize]
            w,k,_,_=write(bs)
            scores,aux,rep,y,mask,_,x=read(bs,w,k)
            forced: Int[torch.Tensor, "R S_logits"] = scores.argmax(-1)
            pred=forced
            if full:
                pred=y[:,:0]
                for _ in range(y.size(1)):
                    step: Int[torch.Tensor, "R"] = read(bs,w,k,pred)[0][:,-1].argmax(-1)
                    pred=torch.cat([pred,step[:,None]],1)
            rep_sim=(rep[:,:-1]*rep[:,1:]).sum(-1)
            for u,v,f,ok,cos in zip(y.tolist(),pred.tolist(),forced.tolist(),mask.tolist(),rep_sim.tolist()):
                length=sum(ok)
                records.append([u[:length],v[:length],f[:length],cos[:length-1]])
        return records
    def total(rows):return sum(x==y for x,y,*_ in rows)
    logs=[];checks={}; streak=0
    path=p/'resume.pt'
    if path.exists():
        obj=torch.load(path,map_location='cpu',weights_only=True)
        assert obj['contract']==c
        with torch.no_grad():head.copy_(obj['head'])
        ad.load_state_dict(obj['adapter'])
        extra.load_state_dict(obj['extra'])
        opt.load_state_dict(obj['opt'])
        logs,checks,streak=obj['logs'],obj['checks'],obj['streak']
    if not checks:checks['0']=total(evaluate(train))
    print('start',c['name'],offset,checks,flush=True)
    for i in range(len(logs),c['steps']):
        if streak>=2:break
        opt.zero_grad(set_to_none=True)
        bs=pairs(i)
        banks,keys,history,_=write(bs)
        scores,aux,rep,y,mask,sims,x=read(bs,banks,keys)
        valid=mask&(y!=r['eos'])
        loss: Float[torch.Tensor, ""] = F.cross_entropy(scores[mask],y[mask])
        if arm=='direct':loss=loss+.5*F.cross_entropy(aux[valid],y[valid])
        if arm=='reconstruct':loss=loss+2*(rep[valid]-vocab[y[valid]]).square().sum(-1).mean()
        if arm=='preserve':
            # Keep the first fact decodable before and after later writes.
            near=read(bs,history[0],keys)[0][::n,0]
            target=y[::n,0]
            loss=loss+.5*F.cross_entropy(near,target)+F.relu(F.cross_entropy(scores[::n,0],target,reduction='none')-F.cross_entropy(near.detach(),target,reduction='none')).mean()
        if arm=='contrast':
            logits=(rep[:,0].reshape(-1,n,rep.size(-1))@vocab[y[:,0]].reshape(-1,n,rep.size(-1)).transpose(1,2))*16
            loss=loss+.5*F.cross_entropy(logits.flatten(0,1),torch.arange(n,device=dev).repeat(len(bs)))
        if arm=='align':
            sim=torch.stack(sims).mean((0,2))*10
            loss=loss+.5*F.cross_entropy(sim.flatten(0,1),torch.arange(n,device=dev).repeat(len(bs)))
        if arm=='edit':
            loss=loss+2*(rep[:,0]-vocab[y[:,0]]).view(2,n,-1).diff(dim=0).square().sum(-1).mean()
        loss.backward()
        norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        logs.append([loss.item(),norm.item()])
        if i==0:print('update',logs[-1],flush=True)
        if (i+1)%36==0 or i+1==c['steps']:
            score=total(evaluate(train))
            checks[str(i+1)]=score
            streak=streak+1 if score==len(train)*n else 0
            print('check',c['name'],i+1,score,len(train)*n,logs[-1],flush=True)
            if (i+1)%108==0 or streak>=2 or i+1==c['steps']:
                torch.save(dict(contract=c,head=head.detach(),adapter=ad.state_dict(),extra=extra.state_dict(),opt=opt.state_dict(),logs=logs,checks=checks,streak=streak),p/'temp.pt')
                (p/'temp.pt').replace(path)
                commit()
    assert int(opt.state[head]['step'])==offset+len(logs) and torch.equal(torch.load(path,map_location='cpu',weights_only=True)['head'],head.detach().cpu())
    out={k:evaluate(bs,True) for k,bs in [('train',train),('test',test)]}
    diagres={}
    with torch.no_grad():
        if task.startswith('B'):
            for i in range(0,len(test),2):
                bs=test[i:i+2]
                append=8 if task in ['B1','B4'] else 0
                extended=[dict(b,ctx=b['ctx']+ds['filler']*append) for b in bs]
                _,keys,hist,changes=write(extended,True)
                last=None
                for j,st in enumerate(hist):
                    delta=torch.cat(changes[j*len(mem):(j+1)*len(mem)],1)
                    cos=0 if last is None else F.cosine_similarity(delta,last).mean().item()
                    last=delta
                    sc=read(bs,st,keys)[0].argmax(-1)
                    norm=sum(t.square().sum() for layer in st for t in layer).sqrt().item()
                    diagres.setdefault(str(j+1),[]).append([sc.tolist(),cos,delta.norm().item(),norm])
        if task.startswith('A'):
            # Fit position-specific probes on training associations, score recombinations.
            def feats(data):
                feats=[];ys=[]
                for off in range(0,len(data),2):
                    bs=data[off:off+2]
                    st,k,_,_=write(bs)
                    feats.append(torch.cat([t.flatten(1)[:,::101] for layer in st for t in layer],1))
                    ys.extend([[row['y'] for row in b['rows']] for b in bs])
                return torch.cat(feats),ys
            xt,yt=feats(train)
            xv,yv=feats(test)
            for slot in range(n):
                for t in range(max(len(y[slot]) for y in yt)-1):
                    def labels(yy):return [v[slot][t] if t<len(v[slot]) else r['eos'] for v in yy]
                    ids,lab=torch.tensor(labels(yt),device=dev).unique(return_inverse=True)
                    hat=ids[diag.ridge(xt,F.one_hot(lab,len(ids)).float(),xv)]
                    diagres[str((slot,t))]=[labels(yv),hat.tolist()]
    assert digest(ck)==ref['sha'] and digest(pilot)==c['pilot']
    return dict(contract=c,logs=logs,checks=checks,offset=offset,out=out,diagnostics=diagres,sha=digest(path))
@app.function(image=image,**dict(m.opts,max_containers=9,timeout=1700))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    assert digest('/skills203.json')==c['data']
    ds=json.loads(Path('/skills203.json').read_bytes())
    ref=c['parent']['parent']['parent']['ref']
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=True)
    if (p/'result.json').exists():
        result=json.loads((p/'result.json').read_bytes())
        assert result['contract']==c
        return result
    obj=work(a.b.load(ref['origin']['origin']['recipe']),c,ds,prev.ROOT/ref['origin']['name']/'step576.pt',par.ROOT/'order-reversal'/'step1856.pt',p,s.base.artifacts.commit)
    obj['seconds']=time.monotonic()-start
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
