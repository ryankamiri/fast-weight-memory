"""Controlled tests of question and story sensitivity in neural-only F."""
from architectures.taal.qwen import memory_shapes as ms
from jaxtyping import Bool, Float, Int
from scripts.modal_nouns217 import first,prev,a,s,h,m,torch,json,time,digest,Path,modal,F,diag,attach,origin,parent
from unittest.mock import patch
NAME='taal-232-stages'
ROOT=parent.ROOT.parent/NAME
T=parent.T.parent/'232_learn'
app=modal.App(NAME,include_source=False)
image=parent.image.add_local_file(T/'stages.json','/stream232.json')
def work(model,c,ds,ck,pilot,p,commit):

    ref=origin(c)
    fresh=c['fresh']
    reset=False
    if fresh:
        torch.manual_seed(227)
        base=ref['origin']['origin']
        model.eval().requires_grad_(False)
        mem,tmp,_=first.e.init(model,base)
        first.cap.widen(mem,tmp)
        first.w.add(model,mem,tmp,base)
        mem.eval().requires_grad_(False)
        r=base['recipe']
        del tmp
    else:
        mem,r=first.setup(model,ref,ck)
    assert digest(pilot)==c['pilot']
    state=torch.load(pilot,map_location='cpu',weights_only=True)
    assert state['contract']==c['parent']
    vocab: Float[torch.Tensor, "vocab_size D_model"] = mem[0].copy_path.vocab
    ad=diag.Adapter(vocab,mem[0].w,'address')
    if not reset:ad.load_state_dict(state['adapter'])
    head: Float[torch.Tensor, "D_model H*d_m"] = torch.nn.Parameter(state['head'].to(model.device).clone())
    opt=torch.optim.AdamW([head])
    opt.add_param_group(dict(params=list(ad.parameters())))

    dev=model.device
    torch.manual_seed(209)
    d=mem[0].w
    r=dict(r,controller='off')
    extra=torch.nn.ParameterDict(dict(halt=torch.nn.Parameter(state['extra']['halt'].to(dev).clone())))
    opt.add_param_group(dict(params=list(extra.parameters())))

    arm='binary'
    variant='F'
    if 'changed' not in state:opt.load_state_dict(state['opt'])
    groups=['head','adapter','stop']
    changed={}
    handles=[]
    def add(group,subset):
        assert subset
        groups.append(group)
        changed.update(subset)
        opt.add_param_group(dict(params=[t.requires_grad_(True) for t in subset.values()],lr=.00003))
    if variant in 'DEF':
        add('memory-lora',{k:t for k,t in mem.named_parameters() if '.lora.' in k})
    if variant in 'EF':
        add('memory-core',{k:t for k,t in mem.named_parameters() if k.split('.')[1] in ('initial','lr','decay','gate','scale','bias')})
    if variant=='F':
        mods,handles=attach(model,dev)
        add('qwen-lora',{'qwen.'+k:t for k,t in mods.named_parameters()})
    if 'changed' in state:
        if not reset:
            with torch.no_grad():
                for key,t in changed.items():t.copy_(state['changed'][key])
        assert changed.keys()==state['changed'].keys()
        opt.load_state_dict(state['opt'])
    if reset:
        opt.state.clear()
        with torch.no_grad():
            torch.nn.init.xavier_uniform_(head)
            extra['halt'].zero_()
    offset=0 if reset else int(opt.state[head]['step'])
    assert offset==c['offset']
    if len(mem)==28 and not reset:
        assert [int(st['step']) for st in opt.state.values()]==[int(st['step']) for st in state['opt']['state'].values()]
        assert all('exp_avg' in st and 'exp_avg_sq' in st for st in opt.state.values())
        print('AdamW restored',offset,len(opt.state),flush=True)
    torch.set_rng_state(state['rng']) if 'rng' in state else None
    if fresh:del state
    params=[t for group in opt.param_groups for t in group['params']]
    assert not any(t.requires_grad for t in model.parameters())
    assert r['path']=='neural' and not r['width'] and r['chunk']==512 and r['inject']=='kv'
    route_test="native"
    n=1
    info={}
    rates=[]
    route=c['phase']
    fitgate=not c['fresh']
    if fitgate:
        torch.manual_seed(232)
        for par in params:par.requires_grad_(False)
        if c.get('joint'):
            for par in ad.parameters():par.requires_grad_(True)
            opt.param_groups[1]['lr']=1e-5
        gate=torch.nn.Sequential(torch.nn.Linear({'chunk':d,'token':d,'surprise':1,'aware':3*d,'mix':3*d}[route],24),torch.nn.SiLU(),torch.nn.Linear(24,1)).to(dev)
        torch.nn.init.constant_(gate[-1].bias,1.)
        go=torch.optim.AdamW(gate.parameters(),lr=.004)
        if 'gate' in state:
            gate.load_state_dict(state['gate'])
            go.load_state_dict(state['go'])
            go.param_groups[0]['lr']=.0015
        del state
    def gated(
        w: ms.Weights,
        mu: ms.Momentum,
        k: ms.WriteVectors,
        v: ms.WriteVectors,
        eta: ms.WriteStrength,
        beta: ms.MomentumCoefficient,
    ) -> ms.WriteState:
        if mode=='native':return a.update(w,mu,k,v,eta,beta,'dot')
        with torch.no_grad():
            # Per-head features [B, H, C, P] pool to [B, C, P] or [B, 1, P].
            feat=F.normalize(k,dim=-1)
            if route in ('surprise','aware','mix'):
                pred: Float[torch.Tensor, "B H C d_m"] = a.read(k,w)
                diff: Float[torch.Tensor, "B H C d_m"] = v-pred
                if route=='surprise':feat=torch.log1p(diff.norm(dim=-1,keepdim=True))
                else:feat=torch.cat([feat,F.normalize(pred,dim=-1),F.normalize(diff,dim=-1)],-1)
            feat=feat.mean(1)
            if route in ('chunk','aware'):feat=feat.mean(1,keepdim=True)
        g: Float[torch.Tensor, "B 1 #C 1"] = gate(feat).sigmoid()[:,None]
        rates.append(g.mean())
        alpha: Float[torch.Tensor, "B 1 1 1"] = g.mean(2,keepdim=True)
        if g.shape[2]>1:
            v=v*g/alpha.clamp_min(1e-5)
            new: ms.Weights
            vel: ms.Momentum
        new,vel=a.update(w,mu,k,v,eta,beta,'dot')
        return tuple(x+alpha*(y-x) for x,y in zip(w,new)),tuple(x+alpha*(y-x) for x,y in zip(mu,vel))
    def write(bs,track=False,freeze=False):
        ids: Int[torch.Tensor, "B T"] = h.tensor(model,[b['ctx'] for b in bs])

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

            if not i:
                u,t=w
                w=(torch.cat([u,u.roll(1,-2)],-1),F.normalize(torch.cat([t,t.roll(1,-1)],-2),dim=-2))
            return gated(w,mu,k,v@ad.value,eta,beta)
        with patch.object(s.bank.m,'step',step):
            _,banks,cache=a.encode(model,mem,r,ids)
        assert count==len(mem)*((ids.size(1)+511)//512) and cache is None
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
            if route_test=='neutral_kv':
                return torch.zeros_like(out)
            return out
        with patch.object(a,'recall',recall):
            z: ms.Logits = a.logits(model,mem,r,(None,banks,None),q,prior,size)
        x: Float[torch.Tensor, "R S_logits H*d_m"] = torch.stack(parts).mean(0)
        rep: Float[torch.Tensor, "R S_logits D_model"] = F.normalize(F.linear(x,head),dim=-1)
        aux: ms.Logits = 32*(rep@vocab.T)
        scores: ms.Logits = z+aux
        scores[:,0]=aux[:,0]
        if route_test=='qwen_scores':scores=z.clone()
        if route_test=='vocab_scores':scores=aux.clone()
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
    eos=r['eos']
    logs=[]
    mode='native'
    snapshots={}
    if c['steps'] and c['fresh']:
        import random

        for group,tag in zip(opt.param_groups,groups):
            group['lr']=dict(head=.00012,adapter=.00024,stop=.001).get(tag,2.4e-5)*c['rate']
        for i in range(c['steps']):
            rng=random.Random(offset+i)
            pool=ds['ownTrain'][:2] if route=='tiny' else ds['ownTrain' if i<96 or i%4==0 else 'balanced']
            j=2*rng.randrange(len(pool)//2)
            batch=pool[j:j+2]
            n=2
            opt.zero_grad(set_to_none=True)
            banks=write(batch)[0]
            terms=[]
            for task in (['owner'] if c['phase']=='owner' else ['owner','person','rows']):
                scores,aux,_,y,mask,halt,_=read([dict(rows=b[task]) for b in batch],banks,[])
                ce: Float[torch.Tensor, ""] = F.cross_entropy(scores[:,0],y[:,0])
                stop: Float[torch.Tensor, ""] = F.binary_cross_entropy_with_logits(halt,(y==eos).float())
                z=aux[:,0]
                term=ce+stop
                if route in ('tiny','combined') and task!='person':
                    for other in [z.roll(2,0),z.view(2,2,-1).flip(1).flatten(0,1)]:
                        term=term+.5*F.softplus(1-(z-other).gather(1,y[:,:1])).mean()
                terms.append(term)
            loss=sum(terms)/len(terms)
            if c.get('replay') and i%3==0:
                n=1
                rb=[ds['replay'][(i//3)%len(ds['replay'])]]
                rs,_,_,ry,_,rh,_=read(rb,write(rb)[0],[])
                loss=loss+.5*(F.cross_entropy(rs[:,0],ry[:,0])+F.binary_cross_entropy_with_logits(rh,(ry==eos).float()))
                n=2
            loss.backward()
            norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            assert int(opt.state[head]['step'])==offset+i+1
            logs.append([ce.item(),stop.item(),norm.item(),int((scores[:,0].argmax(-1)==y[:,0]).sum())])
            if i<2 or (i+1)%48==0:print('update',c['name'],i+1,logs[-1],flush=True)
        n=1
    elif c['steps']:
        mode='learned'
        for i in range(c['steps']):
            b=ds['fit'][c['cursor']+i]
            go.zero_grad(set_to_none=True)
            opt.zero_grad(set_to_none=True)
            rates.clear()
            bank=write([b])[0]
            losses=[]
            for row in b['rows']:
                scores,_,_,y,_,halt,_=read([dict(rows=[row])],bank,[])
                valid=y!=eos
                losses.append(F.cross_entropy(scores[valid],y[valid])+F.binary_cross_entropy_with_logits(halt,(y==eos).float()))
            rate: Float[torch.Tensor, ""] = torch.stack(rates).mean()
            loss=sum(losses)/2
            if c.get('sparse'):loss=loss+.25*torch.stack(losses).max()+.1*rate
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(list(gate.parameters())+params,1.,error_if_nonfinite=True)
            go.step()
            if c.get('joint'):opt.step()
            logs.append([v.item() for v in losses]+[rate.item(),norm.item()])
            if i<2 or (i+1)%24==0:print('update',c['name'],i+1,logs[-1],flush=True)
        assert max(x[-1] for x in logs)>0
    if c['steps']:
        assert len(logs)==c['steps']
        torch.save(dict(**(dict(gate=gate.state_dict(),go=go.state_dict(),cursor=c['cursor']+c['steps']) if fitgate else {}),contract=c,head=head.detach(),adapter=ad.state_dict(),extra=extra.state_dict(),changed={k:t.detach() for k,t in changed.items()},opt=opt.state_dict(),logs=logs,rng=torch.get_rng_state()),p/'temp.pt')
        (p/'temp.pt').replace(p/'resume.pt')
        commit()
    if route=='stages':
        with torch.no_grad():
            def features(b):
                return torch.cat([t.flatten()[::521] for layer in write([b])[0] for t in layer])
            out={}
            memory={}
            def get(b):
                k=tuple(b['ctx'])
                if k not in memory:memory[k]=features(b)
                return memory[k]
            seen=ds['probe']+ds['ownTrain']
            evaluate=['ownTrain','ownDev','revDev']
            labels={}
            for stage in ['move','drop','original']:
                print('starting',stage,flush=True)
                seen.extend(ds[stage+'Pool'][:240])
                if stage!='original':
                    seen.extend(ds[stage+'Train'])
                    evaluate.extend([stage+'Train',stage+'Dev'])
                heads={}
                for kind in ['owner','rows']:
                    selected=[b for b in seen if kind in b]
                    center=torch.stack([get(b) for b in selected]).mean(0)
                    values=sorted({r['y'][0] for b in selected for r in b[kind]})
                    for item in {r['q'][5] for b in selected for r in b[kind]}:
                        sub=[(get(b),r['y'][0]) for b in selected for r in b[kind] if r['q'][5]==item]
                        Z=F.normalize(torch.stack([x for x,y in sub])-center,dim=1)
                        Y=F.one_hot(torch.tensor([values.index(y) for x,y in sub],device=dev),len(values)).float()
                        W=Z.T@torch.linalg.solve(Z@Z.T+.01*torch.eye(len(sub),device=dev),Y)
                        heads[kind,item]=(W,center,values)
                dest=p/(stage+'.pt')
                torch.save(dict(contract=c,heads=heads),dest)
                commit()
                heads=torch.load(dest,map_location=dev,weights_only=True)['heads']
                results={}
                passed=True
                for tag in evaluate+(['qa2'] if stage=='original' else []):
                    for kind in (['rows'] if tag in ('revDev','qa2') else ['rows','owner']):
                        key=tag+('Who' if kind=='owner' else '')
                        ans=[]
                        for b in ds[tag]:
                            row=[]
                            for r0 in b['rows']:
                                W,center,values=heads[kind,r0['q'][5]]
                                pred=values[int(((get(b)-center)@W).argmax())]
                                if stage=='move' and kind=='rows':
                                    W,center,values=heads['owner',r0['q'][5]]
                                    who=values[int(((get(b)-center)@W).argmax())]
                                    template=ds['ownTrain'][0]['person'][0]['q']
                                    q=template[:4]+[who]+template[5:]
                                    banks=write([b])[0]
                                    prior: Int[torch.Tensor, "1 S_prefix"] = torch.empty(
                                        (1, 0), device=dev, dtype=torch.long
                                    )
                                    for _ in range(9):
                                        logits=read([dict(rows=[dict(q=q,y=[eos])])],banks,[],prior)[0]
                                        prior=torch.cat([prior,logits[:,-1].argmax(-1,keepdim=True)],1)
                                        if int(prior[0,-1])==eos:break
                                    row.append(prior[0].tolist())
                                else:row.append([pred,eos])
                            ans.append(row)
                        out[key]=ans
                        hits=[v==r0['y'] for b,rows in zip(ds[key],ans,strict=True) for v,r0 in zip(rows,b['rows'],strict=True)]
                        groups=sum(all(hits[j:j+4]) for j in range(0,len(hits),4))
                        results[key]=[sum(hits),len(hits),groups]
                        if tag!='qa2' and groups*8<7*(len(hits)//4):passed=False
                        print(stage,key,results[key],flush=True)
                info[stage]=dict(scores=results,sha=digest(dest),passed=passed)
                if not passed and len(mem)==28:break
            assert digest(pilot)==c['pilot'] and digest(ck)==ref['sha']
            for hook in handles:hook.remove()
            return dict(contract=c,logs=[],out=out,info=info,sha=c['pilot'])
    if c['phase'] in ('swap','probe'):
        with torch.no_grad():
            def sketch(b):
                banks=write([b])[0]
                return torch.cat([t.flatten()[::521] for layer in banks for t in layer])
            if c['phase']=='swap':
                vals=[]
                for u,v in zip(ds['ownDev'][::2],ds['ownDev'][1::2]):
                    x=sketch(u);y=sketch(v)
                    vals.append([float((x-y).norm()/x.norm()),float((x-sketch(u)).norm())])
                info['swap']=vals
                print('swap',vals[0],flush=True)
            else:
                seen=ds['probe']+ds['ownTrain']
                cases=seen+ds['ownDev']
                # One centered state sketch per story. Fit separate ridge readers per object query.
                samples=[]
                for j,b in enumerate(cases):
                    samples.append(sketch(b))
                    if j%32==0:print('probe',j,flush=True)
                X: Float[torch.Tensor, "N P"] = torch.stack(samples)
                X=F.normalize(X-X[:len(seen)].mean(0),dim=1)
                K: Float[torch.Tensor, "N N"] = X@X.T
                labels=sorted({r['y'][0] for b in seen for r in b['owner']})
                res=[]
                for j,b in enumerate(cases[len(seen):],len(seen)):
                    for r0 in b['owner']:
                        ex=[(i,row['y'][0]) for i,bb in enumerate(seen) for row in bb['owner'] if row['q']==r0['q']]
                        if not ex:continue
                        ii: Int[torch.Tensor, "N_train"] = torch.tensor([a0 for a0,_ in ex],device=dev)
                        Y: Float[torch.Tensor, "N_train K"] = F.one_hot(
                            torch.tensor([labels.index(z) for _, z in ex], device=dev), len(labels)
                        ).float()
                        W: Float[torch.Tensor, "N_train K"] = torch.linalg.solve(
                            K[ii][:, ii] + 0.01 * torch.eye(len(ex), device=dev), Y
                        )
                        p0: Float[torch.Tensor, "K"] = K[j,ii]@W
                        res.append([j,labels[int(p0.argmax())],r0['y'][0]])
                info['probe']=res
    out={}
    with torch.no_grad():
        for tag in c['panels']:
            for j,b in enumerate(ds[tag]):
                for mode in c['modes']:
                    rates.clear()
                    banks=write([b])[0]
                    if rates:info.setdefault('rates',{}).setdefault(tag,[]).append(float(torch.stack(rates).mean()))
                    label=tag if len(c['modes'])==1 else tag+'_'+mode
                    answers=[]
                    for row in b['rows']:
                        bs=[dict(rows=[dict(q=row['q'],y=[eos])])]
                        pred=torch.empty((1,0),device=dev,dtype=torch.long)
                        for _ in range(9):
                            z=read(bs,banks,[],pred)[0][:,-1]
                            assert torch.isfinite(z).all()
                            pred=torch.cat([pred,z.argmax(-1)[:,None]],1)
                            if pred[0,-1].item()==eos:break
                        answers.append(pred[0].tolist())
                    out.setdefault(label,[]).append(answers)
                if j==0 or (j+1)%8==0:print('evaluated',c['name'],tag,j+1,flush=True)
    assert digest(pilot)==c['pilot'] and digest(ck)==ref['sha']
    for hook in handles:hook.remove()
    return dict(contract=c,logs=logs,out=out,info=info,sha=digest(p/'resume.pt') if logs else c['pilot'])
def check(c):
    assert c['source']==digest(__file__) and c['app']==NAME and c['name'].isalnum()
    assert 0<=c['steps']<=384 and (not c['steps'] or 'confirm' not in c['panels'])
    while c['parent']['app']==NAME:
        assert c['offset']==c['parent']['offset']+(c['parent']['steps'] if c['fresh'] else 0)
        c=c['parent']
    assert c['pilot']=={2736:'d6500d97501a59932f317de68015d177624666d85c2316762f04d7f587b869c2',17472:'1571bf5e51ba0eda356ce6380f4c2aa79e4b6ac841727a6dd7d188e4c8f49b04',17408:'f25f02e3e8252817cadcca4068077cc410a5b9d59c811cc5f7d5a9752aca6394'}[c['offset']]
@app.function(image=image,**dict(m.opts,gpu='A100',max_containers=10,timeout=4200))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    assert digest('/stream232.json')==c['data']
    ds=json.loads(Path('/stream232.json').read_bytes())
    folder=ROOT/c['name']
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/'result.json'
    if path.exists():
        result=json.loads(path.read_bytes())
        assert result['contract']==c
        return result
    ref=origin(c)
    par=c['parent']
    obj=work(a.b.load(ref['origin']['origin']['recipe']),c,ds,prev.ROOT/ref['origin']['name']/'step576.pt',ROOT.parent/par['app']/par['name']/'resume.pt',folder,s.base.artifacts.commit)
    obj['seconds']=time.monotonic()-start
    path.write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    print('finished',c['name'],obj['seconds'],flush=True)
    return obj
