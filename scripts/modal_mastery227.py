"""Controlled tests of question and story sensitivity in neural-only F."""
from architectures.taal.qwen import memory_shapes as ms
from jaxtyping import Bool, Float, Int
from scripts.modal_nouns217 import first,prev,a,s,h,m,torch,json,time,digest,Path,modal,F,diag,attach,origin,parent
from unittest.mock import patch
NAME='taal-227-mastery'
ROOT=parent.ROOT.parent/NAME
T=parent.T.parent/'227_mastery'
app=modal.App(NAME,include_source=False)
image=parent.image.add_local_file(T/'stories.json','/stream227.json')
def work(model,c,ds,ck,pilot,p,commit):
    ref=origin(c)
    fresh=c['fresh']
    reset=fresh and c['phase']==1 and c['steps']>0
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
    del state
    params=[t for group in opt.param_groups for t in group['params']]
    assert not any(t.requires_grad for t in model.parameters())
    assert r['path']=='neural' and not r['width'] and r['chunk']==512 and r['inject']=='kv'
    route_test="native"
    n=1
    def write(bs,track=False):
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

    rooms=ds['rooms']
    mode=c['mode']
    def story(b,labels):
        ctx=b['ctx'].copy()
        for i,label in zip(b['pos'],labels,strict=True):ctx[i]=rooms[label]
        return dict(ctx=ctx,rows=[dict(q=q,y=[rooms[l],eos]) for q,l in zip(b['q'],labels,strict=True)])
    import random
    ph=c['phase']
    n=1 if ph==1 else 2
    train=ds[str(ph)+'train']
    held=ds[str(ph)+'held']
    def assignments(k):
        if n==1:return [[i] for i in range(6)]
        match=[(5,k),((k+1)%5,(k-1)%5),((k+2)%5,(k-2)%5)]
        return [list(row) for pair in match for row in (pair,pair[::-1])]
    sets=[assignments(k) for k in range(1 if ph==1 else 5)]
    assert len(set(tuple(v) for group in sets for v in group))==(6 if n==1 else 30)
    @torch.no_grad()
    def evaluate(groups,control='native'):
        allrows=[]
        for j,block in enumerate(groups):
            result=[]
            for ix,b in enumerate(block):
                if ph==2 and ix:continue
                vals=[]
                for labs in sets:
                    batch=[story(b,l) for l in labs]
                    w=write(batch)[0]
                    if control=='zero':w=[tuple(torch.zeros_like(t) for t in pair) for pair in w]
                    if control=='swap':w=[tuple(t.roll(1,0) for t in pair) for pair in w]
                    pred=torch.empty((len(labs)*n,0),device=dev,dtype=torch.long)
                    done=torch.zeros(len(pred),device=dev,dtype=torch.bool)
                    for _ in range(9):
                        z=read(batch,w,[],pred)[0][:,-1]
                        assert torch.isfinite(z).all()
                        tok=z.argmax(-1).masked_fill(done,eos)
                        pred=torch.cat((pred,tok[:,None]),1)
                        done|=tok==eos
                        if done.all():break
                    seq=pred.tolist()
                    for u,l in enumerate(labs):
                        y=labs[u-1] if control=='swap' else l
                        generated=[v[:v.index(eos)+1] if eos in v else v for v in seq[u*n:(u+1)*n]]
                        vals.append(dict(labels=y,pred=generated,hit=[v==[rooms[label],eos] for v,label in zip(generated,y,strict=True)]))
                result.append(vals)
            allrows.append(result)
        return allrows
    def measure(data):
        hits=[v for block in data for side in block for row in side for v in row['hit']]
        if ph==1:
            joint=[a['hit'][0] and b['hit'][0] for block in data for i,a in enumerate(block[0]) for b in block[0][:i]]
        else:joint=[all(all(row['hit']) for row in rows) for block in data for rows in zip(*block,strict=True)]
        return [sum(hits),len(hits),sum(joint),len(joint)]
    def gate(v):return v[0]>=.95*v[1] and v[2]>=.90*v[3]
    logs=[];checks={};out={}
    if ph==1:
        for g in opt.param_groups:g['lr']*=c['scale']
    def save(name):
        torch.save(dict(contract=c,head=head.detach(),adapter=ad.state_dict(),extra=extra.state_dict(),changed={k:t.detach() for k,t in changed.items()},opt=opt.state_dict(),logs=logs,checks=checks,rng=torch.get_rng_state()),p/'temp.pt')
        (p/'temp.pt').replace(p/name)
        commit()
    if c['steps']:
        schedule=[(j,k) for j in range(len(train)) for k in range(len(sets))]
        for i in range(c['steps']):
            rng=random.Random(227+i//len(schedule))
            order=schedule.copy()
            rng.shuffle(order)
            j,k=order[i%len(order)]
            block=train[j]
            labs=sets[k]
            if ph==3 and mode=='I':block=[block[random.Random(227+i).randrange(2)]]
            elif ph<3:block=block[:1]
            batch=[story(b,l) for b in block for l in labs]
            opt.zero_grad(set_to_none=True)
            # Reversed names may have different token counts. Keep their original positions.
            slices=[batch[j:j+len(labs)] for j in range(0,len(batch),len(labs))]
            outputs=[read(bs,write(bs)[0],[]) for bs in slices]
            scores,aux,y,halt=[torch.cat([o[k] for o in outputs],0) for k in (0,1,3,5)]
            ce=F.cross_entropy(scores[:,0],y[:,0],reduction='none')
            stop=F.binary_cross_entropy_with_logits(halt,(y==eos).float(),reduction='none').mean(1)+.5*(F.softplus(1-halt[:,1])+F.softplus(1+halt[:,0]))
            z=aux[:,0,rooms].reshape(len(block),6,n,6)
            label=torch.tensor(labs,device=dev)[None,:,:,None].expand(len(block),-1,-1,-1)
            def contrast(other):return F.softplus(1-(z-other).gather(3,label)).flatten()
            losses=ce+stop
            if c['objective'] in 'BDFH':losses=losses+.5*contrast(z.roll(1 if ph==1 else 2,1))
            if c['objective'] in 'GH':losses=losses+.5*contrast(z.flip(2))
            loss=losses.view(len(block),-1).max(0).values.mean() if mode=='K' else losses.mean()
            loss.backward()
            norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            assert int(opt.state[head]['step'])==offset+i+1
            logs.append([j,k,ce.mean().item(),stop.mean().item(),norm.item(),loss.item()])
            if i<2 or (i+1)%48==0:print('update',mode,i+1,logs[-1],flush=True)
            if (i+1)%96==0 or i+1==c['steps']:
                out['train']=evaluate(train)
                now=measure(out['train'])
                checks[str(i+1)]=now
                print('score',mode,i+1,now,flush=True)
                if gate(now):break
                if i+1==576:
                    earlier=checks['384']
                    if now[0]<=earlier[0] and now[2]<=earlier[2] and sum(r[-1] for r in logs[-96:])>=.95*sum(r[-1] for r in logs[-288:-192]):break
                if (i+1)%288==0:save('progress.pt')
        save('resume.pt')
    else:out['train']=evaluate(train)
    out['held']=evaluate(held)
    out['swap']=evaluate(train[:1],'swap')
    out['zero']=evaluate(train[:1],'zero')
    assert digest(pilot)==c['pilot'] and digest(ck)==ref['sha']
    for hook in handles:hook.remove()
    return dict(contract=c,logs=logs,offset=offset,out=out,metrics={key:measure(val) for key,val in out.items()},checks=checks,passed=gate(measure(out['train'])),sha=digest(p/'resume.pt') if logs else c['pilot'],rates=[g['lr'] for g in opt.param_groups])

def check(c):
    assert c['app']==NAME and c['source']==digest(__file__) and c['name'].isalnum()
    assert c['mode'] in ('ABCD','EFGH','IJK')[c['phase']-1] and c['steps']==1152
    if c['phase']==1:assert c['pilot']=='f25f02e3e8252817cadcca4068077cc410a5b9d59c811cc5f7d5a9752aca6394'
    else:assert c['parent']['phase']==c['phase']-1 and c['parent']['app']==NAME
@app.function(image=image,**dict(m.opts,gpu='A100',max_containers=6,timeout=2700))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    assert digest('/stream227.json')==c['data']
    ds=json.loads(Path('/stream227.json').read_bytes())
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
