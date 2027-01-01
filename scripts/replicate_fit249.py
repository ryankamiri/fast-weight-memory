"""Joint F trainer for 249. The read and write calculations mirror study 244."""
from pathlib import Path
import random
from jaxtyping import Float, Int
from scripts.modal_stress220 import first, diag, attach, a, s, h, torch, digest, F, patch

def prepare(model,base,ds,n,p,commit,report):
    """The original V curriculum before introducing the compound-answer heads."""
    mem,opt,_=first.e.init(model,base)
    first.cap.widen(mem,opt)
    first.w.add(model,mem,opt,base)
    queue=[]
    rng=random.Random(17201)
    logs=[]
    for i in range(1,n+1):
        if not queue:
            queue=list(ds['micro'])
            rng.shuffle(queue)
        log=first.w.train(model,mem,opt,base['recipe'],[queue.pop(),queue.pop()],i)
        logs.append(log)
        if i<=2 or i%48==0:
            report('four-word',i,n)
    scores=first.w.evaluate(model,mem,base['recipe'],ds['micro'])
    both=sum(u['exact'] and v['exact'] for u,v in zip(scores[::2],scores[1::2]))
    print('preparation complete pairs',both,len(scores)//2,flush=True)
    torch.save(dict(parameters=[t.detach().cpu() for t in mem.parameters()],opt=opt.state_dict(),
                    logs=logs,complete=both,recipe=base['recipe']),p/'preparation.pt')
    commit()
    return mem,both

def build(model,c,pre=None):
    dev=model.device
    orig=c['baseline']['contract']
    r=orig['recipe']
    torch.manual_seed(c['seed'])
    model.eval().requires_grad_(False)
    base=dict(recipe=r,mode='V')
    mem,tmp,_=first.e.init(model,base)
    first.cap.widen(mem,tmp)
    first.w.add(model,mem,tmp,base)
    if pre is not None:
        with torch.no_grad():
            for dst,src in zip(mem.parameters(),pre.parameters(),strict=True):
                dst.copy_(src)
    mem.eval().requires_grad_(False)
    vocab=mem[0].copy_path.vocab
    ad=diag.Adapter(vocab,mem[0].w,'address')
    head=mem[0].decode182.weight
    extra={'halt':torch.nn.Parameter(torch.zeros(head.shape[1]+9,device=dev))}
    r=dict(r,controller='off')
    d=mem[0].w
    mods,handles=attach(model,dev)
    joint={k:v for k,v in mem.named_parameters() if '.lora.' in k or k.split('.')[1] in ('initial','lr','decay','gate','scale','bias')}
    # Keep the saved parameter vector in its study 244 order, independent of new groups.
    params=[head,*ad.parameters(),*extra.values(),*joint.values(),*mods.parameters()]
    core,proj,decode=c['rates']
    native=[('decoder',[head],decode),('adapter',list(ad.parameters()),.00015),
            ('stop',list(extra.values()),.0025),('core',[t for k,t in joint.items() if '.lora.' not in k],core),
            ('memory-lora',[t for k,t in joint.items() if '.lora.' in k],proj),
            ('qwen-lora',list(mods.parameters()),.000015)]
    assert len(set(map(id,params)))==len(params)==sum(len(ps) for _,ps,_ in native)
    if len(mem)==28:
        assert [len(ps) for _,ps,_ in native]==[1,3,1,280,168,112]
    for t in params:t.requires_grad_(True)
    opt=torch.optim.AdamW([dict(params=ps,lr=lr,name=name,peak=lr) for name,ps,lr in native])
    kind='joint'
    arm='binary'
    route_test='native'
    n=1
    def write(bs,track=False):
        ids: Int[torch.Tensor, "B T"] = h.tensor(model,[b['ctx'] for b in bs])

        loc=ad.address(ids,vocab)
        count=0
        keys=[];history=[]; changes=[]
        def step(w,mu,k,v,eta,beta):
            nonlocal count
            i=count//len(mem)
            count+=1
            k=F.normalize(k+(0 if kind=="no-id" else .15)*loc[:,:,512*i:512*(i+1)],dim=-1)

            if not i:
                u,t=w
                w=(torch.cat([u,u.roll(1,-2)],-1),F.normalize(torch.cat([t,t.roll(1,-1)],-2),dim=-2))
            new,vel=a.update(w,mu,k,v@ad.value,eta,beta,'dot')
            if track or arm=='preserve':
                if len(history)<=i:history.append([])
                history[i].append(new)
            if track:
                changes.append(torch.cat([(u-t).flatten(1) for u,t in zip(new,w)],1)[:,::97])
            return new,vel
        with patch.object(s.bank.m,'step',step):
            _,banks,cache=a.encode(model,mem,r,ids)
        assert count==len(mem)*((ids.size(1)+511)//512) and cache is None
        return banks,keys,history,changes
    def read(bs,banks,keys,prior=None):
        rows=[t for b in bs for t in b['rows']]
        q: Int[torch.Tensor, "R S_query"] = h.tensor(model,[t['q'] for t in rows])
        L=max(len(t['y']) for t in rows)
        y: Int[torch.Tensor, "R S_target"] = h.tensor(
            model, [t["y"] + [r["eos"]] * (L - len(t["y"])) for t in rows]
        )
        mask=torch.arange(L,device=dev)[None,:]<h.tensor(model,[len(t['y']) for t in rows])[:,None]
        if prior is None:prior=y[:,:-1]
        size=prior.size(1)+1
        addr=ad.address(torch.cat([q,prior],1),vocab)
        parts=[]; sims=[]
        def recall(l,u,raw,w,route,recipe):
            z=F.normalize(l.address(raw+l.lora[0](u),0)+(0 if kind=="no-id" else .15)*addr,dim=-1)
            x: Float[torch.Tensor, "H d_m d_m"]
            t: Float[torch.Tensor, "H d_m d_m"]
            x,t=(F.normalize(t,dim=-2) for t in l.initial)
            init=(torch.cat([x,x.roll(1,-2)],-1),F.normalize(torch.cat([t,t.roll(1,-1)],-2),dim=-2))
            def apply(weights):
                return a.read(z,tuple(t.repeat_interleave(n,0) for t in weights))
            val=apply(w)
            delta=F.rms_norm(val-a.read(z,init),(d,),eps=1e-12)
            out=(delta.transpose(1,2)*F.silu(l.gate(u)).unsqueeze(-1)).flatten(2)
            parts.append(out[:,-size:])
            if kind=='direct':
                return torch.zeros_like(out)
            return out
        with patch.object(a,'recall',recall):
            cfg=dict(r,inject='direct') if kind=='direct' else r
            z=a.logits(model,mem,cfg,(None,banks,None),q,prior,size)
        x=torch.stack(parts).mean(0)
        rep=F.normalize(F.linear(x,head),dim=-1)
        aux=32*(rep@vocab.T)
        scores=z+aux
        scores[:,0]=aux[:,0]
        # Zero contribution keeps the inactive head's optimizer counter aligned.
        if kind=='qwen':scores=z+aux*0.
        if kind=='direct':scores=aux.clone()
        if route_test=='vocab_scores':scores=aux.clone()
        halt=None
        if arm=='binary':
            # Separate binary decision. No access to answer length during inference.
            v=extra['halt']
            halt=16*(F.normalize(x,dim=-1)@v[:-9]+v[-9:][torch.arange(size,device=dev).clamp(max=8)])
            scores[:,:,r['eos']]=-1e5
            if r['eos']==151645:scores[:,:,151643]=-1e5
            if not torch.is_grad_enabled():
                scores[:,:,r['eos']]=torch.where(halt>0,1e5,-1e5)
        return scores,aux,rep,y,mask,halt,x
    eos=r['eos']
    def predict(b,prior=None,encoded=None):
        nonlocal n
        n=len(b['rows'])
        row=b['rows'][0]
        banks=encoded if encoded is not None else write([b])[0]
        logits,_,_,y,mask,halt,_=read([b],banks,[],prior)
        return logits,y,mask,halt
    return opt,params,handles,write,predict,mem

def decision(results,old):
    hits=sum(z['first'] for z in results)
    paired=sum(z['pair_first'] for z in results)
    delta=sum(z['shuffled']-z['correct'] for z in results)/sum(z['length'] for z in results)
    gain=hits-sum(z['first'] for z in old)
    # Count only questions whose changed first token also matched. Same key and filler.
    if hits>=32 and paired>=hits*.5 and gain>=8:
        status='signal'
    elif delta>=1:
        status='extend-A'
    else:
        status='curriculum-B'
    return dict(first=hits,paired=paired,exact=sum(z['exact'] for z in results),
                gain=gain,nats_per_token=delta,decision=status)

@torch.no_grad()
def measure(net,ds,report,tag):
    opt,params,handles,write,predict,mem=net
    def decode(b,state):
        pred=[]
        gold=b['rows'][0]['y']
        for _ in range(9):
            prefix=torch.tensor([pred],device=params[0].device,dtype=torch.long)
            z=predict(b,prefix,state)[0][0,-1]
            assert z.isfinite().all()
            pred.append(int(z.argmax()))
            if pred[-1]==gold[-1]:break
        return pred
    def nll(b,state):
        z,y,mask,_=predict(b,encoded=state)
        z=z[0,:-1].clone()
        z[:,int(y[0,-1])]=-1e5
        return float(F.cross_entropy(z,y[0,:-1],reduction='sum'))
    pairs=ds['pairs']
    results=[]
    # Rotate by one example. Only two states resident. No writes during questions.
    other=write([pairs[-1][0]])[0]
    for i,(b,edited) in enumerate(pairs):
        state=write([b])[0]
        g=b['rows'][0]['y']
        e=edited['rows'][0]['y']
        assert g[0]!=e[0] and b['rows'][0]['q']==edited['rows'][0]['q']
        pred=decode(b,state)
        alt=decode(edited,write([edited])[0])
        first=pred[0]==g[0]
        results.append(dict(gold=g,edit_gold=e,pred=pred,edit_pred=alt,first=first,
                            pair_first=first and alt[0]==e[0],exact=pred==g,paired_exact=pred==g and alt==e,
                            length=len(g)-1,correct=nll(b,state),shuffled=nll(b,other)))
        other=state
        report(tag,i+1,len(pairs))
    transfer=[dict(length=len(b['ctx']),gold=b['rows'][0]['y'],pred=decode(b,write([b])[0]))
              for b in ds['transfer']]
    return dict(pairs=results,transfer=transfer)

@torch.no_grad()
def restore(params,st):
    for t,val in zip(params,st['params'],strict=True):
        assert t.shape==val.shape
        t.copy_(val)

def run(model,c,ds,p,commit,report,local=False):
    name=c['name']
    orig=c['baseline']
    path=p/'resume.pt'
    extending=name=='extend-A'
    preparation=None
    prep_count=None
    if name=='curriculum-B':
        base=dict(recipe=orig['contract']['recipe'],mode='V')
        preparation,prep_count=prepare(model,base,ds,2 if local else 576,p,commit,report)
    net=build(model,c,preparation)
    del preparation
    opt,params,handles,write,predict,mem=net
    logs=[]
    prior=None
    if extending or path.exists():
        parent=path if path.exists() else p.parent/'schedule-A'/'resume.pt'
        if not path.exists():assert digest(parent)==c['parent_hash']
        st=torch.load(parent,map_location='cpu',weights_only=True)
        if path.exists():assert st['contract']==c
        else:
            assert st['contract']['name']=='schedule-A' and st['contract']['data']==c['data']
            assert len(st['logs'])==len(ds['train'])
        restore(params,st)
        opt.load_state_dict(st['opt'])
        logs=st['logs']
        assert max(int(x['step']) for x in opt.state.values())==len(logs)
        torch.set_rng_state(st['rng'])
        if model.device.type=='cuda':torch.cuda.set_rng_state(st['cuda'])
        del st
        print('resumed',name,len(logs),flush=True)
    stream=ds['train']+ds['more'] if extending else ds['train']
    if not local:assert len(stream)==(1728 if extending else 864)
    for i in range(len(logs),len(stream)):
        b=stream[i]
        assert len(b['rows'])==1 and (local or len(b['ctx'])==512)
        for g in opt.param_groups:
            warm=min(1.,(i+1)/c['warmup']) if g['name'] in ('decoder','core','memory-lora') else 1.
            g['lr']=warm*g['peak']
        opt.zero_grad(set_to_none=True)
        z,y,mask,halt=predict(b)
        eos=orig['contract']['recipe']['eos']
        valid=mask&(y!=eos)
        ce: Float[torch.Tensor, ""] = F.cross_entropy(z[valid],y[valid])
        loss=ce+F.binary_cross_entropy_with_logits(halt[mask],(y[mask]==eos).float())
        loss=loss+.5*(F.softplus(1-halt[mask&(y==eos)])+F.softplus(1+halt.masked_fill(~valid,-torch.inf).max(1).values)).mean()
        loss.backward()
        norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        watch=[group['params'][0] for group in opt.param_groups if group['name'] in ('decoder','core')]
        before=[v.detach().clone() for v in watch]
        opt.step()
        movement=[(v.detach()-snap).abs().max().item() for v,snap in zip(watch,before)]
        assert movement[0]>0 and norm.item()>0
        logs.append([loss.item(),ce.item(),norm.item(),*movement])
        if i in (0,1,11,863,864) or (i+1)%48==0:
            print('updated',name,i+1,'total content norm decoder_delta core_delta',logs[-1],flush=True)
            report('train',i+1,len(stream))
        if (i+1)%192==0 or i+1==len(stream):
            torch.save(dict(contract=c,params=params,opt=opt.state_dict(),logs=logs,
                            rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state() if model.device.type=='cuda' else None,
                            memory=mem.state_dict() if name=="curriculum-B" else None),p/'tmp.pt')
            (p/'tmp.pt').replace(path)
            commit()
    measurements=measure(net,ds,report,'candidate')
    if name=='schedule-A':
        control=p.parent/'control.pt' if local else p.parent.parent/orig['contract']['app']/orig['contract']['name']/'resume.pt'
        assert digest(control)==orig['sha']
        state=torch.load(control,map_location='cpu',weights_only=True)
        assert state['contract']==orig['contract']
        restore(params,state)
        del state
        prior=measure(net,ds,report,'original')
    for handle in handles:handle.remove()
    return dict(logs=logs,sha=digest(path),preparation_pairs=prep_count,measure=measurements,control=prior,
                gate=decision(measurements['pairs'],prior['pairs']) if prior else None)
