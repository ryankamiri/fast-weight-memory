"""One wide neural bank. Controlled sequence, persistence and selection pilots."""
from scripts import modal_invariance201 as par
from architectures.taal.qwen import memory_shapes as ms
from jaxtyping import Bool, Float, Int
from scripts.modal_invariance201 import diag,first,prev,a,s,h,m,torch,json,time,digest,Path,modal,F
from unittest.mock import patch
import random,math
NAME='taal-206-binding-suffix-stop'
ROOT=par.ROOT.parent/NAME
T=par.T.parent/'206_joint'
app=modal.App(NAME,include_source=False)
image=par.image.add_local_file(T/'data.json','/joint206.json')
def check(c):
    par.check(c['parent'])
    assert c['parent']['arm']=='reversal' and c['source']==digest(__file__)
    assert c['app']==NAME and c['name'].replace('-','').isalnum()
    assert c['arm'] in ['ordinary','binary'] and c['steps']==864
    assert c['task'] in ['fixed','position','suffix','stop','joint']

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
    if arm=='binary':
        r=dict(r,controller='off')
        extra['halt']=torch.nn.Parameter(torch.zeros(head.size(1)+9,device=dev))
        opt.add_param_group(dict(params=list(extra.parameters()),lr=.005))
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
            if not i:
                u,t=w
                w=(torch.cat([u,u.roll(1,-2)],-1),F.normalize(torch.cat([t,t.roll(1,-1)],-2),dim=-2))
            new: ms.Weights
            vel: ms.Momentum
            new,vel=a.update(w,mu,k,v@ad.value,eta,beta,'dot')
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
    def read(bs, banks, keys, prior: Int[torch.Tensor, "R S_prefix"] | None = None) -> ms.Readout:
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
            x: Float[torch.Tensor, "H d_m d_m"]
            t: Float[torch.Tensor, "H d_m d_m"]
            x,t=(F.normalize(t,dim=-2) for t in l.initial)
            init: ms.Weights = (
                torch.cat([x, x.roll(1, -2)], -1),
                F.normalize(torch.cat([t, t.roll(1, -1)], -2), dim=-2),
            )
            def apply(weights: ms.Weights) -> ms.HeadRead:
                return a.read(z,tuple(t.repeat_interleave(n,0) for t in weights))
            val: ms.HeadRead = apply(w)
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
        halt: Float[torch.Tensor, "R S_logits"] | None = None
        if arm=='binary':
            # Separate binary decision. No access to answer length during inference.
            v: Float[torch.Tensor, "H*d_m+9"] = extra['halt']
            halt=16*(F.normalize(x,dim=-1)@v[:-9]+v[-9:][:size])
            scores[:,:,r['eos']]=-1e5
            if r['eos']==151645:scores[:,:,151643]=-1e5
            if not torch.is_grad_enabled():
                scores[:,:,r['eos']]=torch.where(halt>0,1e5,-1e5)
        return scores,aux,rep,y,mask,halt,x
    train,test=[ds[task][key] for key in ('train','test')]
    bsize=2 if n<5 else 1
    def pairs(i):
        epoch,j=divmod(i,len(train)//2)
        order=list(range(len(train)//2))
        random.Random(206+epoch).shuffle(order)
        idx=order[j]*2
        return train[idx:idx+2]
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
        scores,aux,rep,y,mask,halt,x=read(bs,banks,keys)
        valid=mask&(y!=r['eos'])
        if arm=='binary':
            bce: Float[torch.Tensor, ""] = F.binary_cross_entropy_with_logits(
                halt[mask], (y[mask] == r["eos"]).float()
            )
            loss=F.cross_entropy(scores[valid],y[valid])+bce
        else:
            loss=F.cross_entropy(scores[mask],y[mask])
        loss.backward()
        norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        logs.append([loss.item(),norm.item()])
        if i==0:print('update',logs[-1],flush=True)
        if (i+1)%72==0 or i+1==c['steps']:
            score=total(evaluate(train))
            checks[str(i+1)]=score
            streak=streak+1 if score==len(train)*n else 0
            print('check',c['name'],i+1,score,len(train)*n,logs[-1],flush=True)
            if (i+1)%144==0 or streak>=2 or i+1==c['steps']:
                torch.save(dict(contract=c,head=head.detach(),adapter=ad.state_dict(),extra=extra.state_dict(),opt=opt.state_dict(),logs=logs,checks=checks,streak=streak),p/'temp.pt')
                (p/'temp.pt').replace(path)
                commit()
    assert int(opt.state[head]['step'])==offset+len(logs) and torch.equal(torch.load(path,map_location='cpu',weights_only=True)['head'],head.detach().cpu())
    out={k:evaluate(bs,True) for k,bs in [('train',train),('test',test)]}
    diagres={}
    assert digest(ck)==ref['sha'] and digest(pilot)==c['pilot']
    return dict(contract=c,logs=logs,checks=checks,offset=offset,out=out,diagnostics=diagres,sha=digest(path))
@app.function(image=image,**dict(m.opts,gpu="A100",max_containers=6,timeout=1800))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    assert digest('/joint206.json')==c['data']
    ds=json.loads(Path('/joint206.json').read_bytes())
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
