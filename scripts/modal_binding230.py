"""Controlled tests of question and story sensitivity in neural-only F."""
from architectures.taal.qwen import memory_shapes as ms
from jaxtyping import Bool, Float, Int
from scripts.modal_nouns217 import first,prev,a,s,h,m,torch,json,time,digest,Path,modal,F,diag,attach,origin,parent
from unittest.mock import patch
NAME='taal-230-binding'
ROOT=parent.ROOT.parent/NAME
T=parent.T.parent/'230_suffix'
app=modal.App(NAME,include_source=False)
image=parent.image.add_local_file(T/'aug.json','/stream230.json')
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
    del state
    params=[t for group in opt.param_groups for t in group['params']]
    assert not any(t.requires_grad for t in model.parameters())
    assert r['path']=='neural' and not r['width'] and r['chunk']==512 and r['inject']=='kv'
    route_test="native"
    n=1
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
            if freeze and i>=c['cuts'][0]:return w,mu
            new: ms.Weights
            vel: ms.Momentum
            new,vel=a.update(w,mu,k,v@ad.value,eta,beta,'dot')
            if track and i+1 in c['cuts']:
                snapshots.setdefault(i+1,[]).append(tuple(z.clone() for z in new))
            if False or arm=='preserve':
                if len(history)<=i:history.append([])
                history[i].append(new)
            if False:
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
    logs=[]
    snapshots={}
    if c['steps'] and c['fresh']:
        import random
        pool=ds[c['phase']+'Train']
        for group,tag in zip(opt.param_groups,groups):
            group['lr']=dict(head=.00012,adapter=.00024,stop=.001).get(tag,2.4e-5)*c['rate']
        for i in range(c['steps']):
            rng=random.Random(offset+i)
            key=c['phase']
            if i%4==3 and key!='own':key=rng.choice(['own'] if key=='move' else ['own','move'])
            pool=ds[c['pool']] if key=='own' else ds[key+'Train']
            j=2*rng.randrange(len(pool)//2)
            batch=pool[j:j+2]
            n=2
            opt.zero_grad(set_to_none=True)
            scores,aux,_,y,mask,halt,_=read(batch,write(batch)[0],[])
            ce: Float[torch.Tensor, ""] = F.cross_entropy(scores[:,0],y[:,0])
            stop: Float[torch.Tensor, ""] = F.binary_cross_entropy_with_logits(halt,(y==eos).float())
            z=aux[:,0]
            loss=ce+stop
            for other in [z.roll(2,0),z.view(2,2,-1).flip(1).flatten(0,1)]:
                loss=loss+.5*F.softplus(1-(z-other).gather(1,y[:,:1])).mean()
            loss.backward()
            norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            assert int(opt.state[head]['step'])==offset+i+1
            logs.append([ce.item(),stop.item(),norm.item(),int((scores[:,0].argmax(-1)==y[:,0]).sum())])
            if i<2 or (i+1)%48==0:print('update',c['name'],i+1,logs[-1],flush=True)
        n=1
    elif c['steps']:
        for g,tag in zip(opt.param_groups,groups):
            g['lr']={'head':3e-5,'stop':.0005,'adapter':3e-5}.get(tag,5e-6)
            for param in g['params']:
                param.requires_grad_(tag in ['head','stop'] or (c['shared'] and tag!='memory-core'))
        for i,b in enumerate(ds['train'][:c['steps']]):
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                banks=write([b])[0]
            losses=[]
            for row in b['rows']:
                scores,_,_,y,mask,halt,_=read([dict(rows=[row])],banks,[])
                valid=y!=eos
                err: Float[torch.Tensor, "N_valid"] = F.cross_entropy(
                    scores[valid], y[valid], reduction="none"
                )
                weights: Float[torch.Tensor, "N_valid"] = torch.ones_like(err)
                if c['suffix']:weights[row['boundary']:]=3
                ce=(err*weights).sum()/weights.sum()
                stop=F.binary_cross_entropy_with_logits(halt,(y==eos).float())+.5*(F.softplus(1-halt[:,-1])+F.softplus(1+halt[:,:-1].amax(1))).mean()
                ((ce+stop)/len(b['rows'])).backward()
                losses.append([ce.item(),stop.item()])
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            assert int(opt.state[head]['step'])==offset+i+1
            logs.append([losses,norm.item()])
            if i<2 or (i+1)%16==0:print('update',c['name'],i+1,norm.item(),flush=True)
    if c['steps']:
        assert len(logs)==c['steps']
        torch.save(dict(contract=c,head=head.detach(),adapter=ad.state_dict(),extra=extra.state_dict(),changed={k:t.detach() for k,t in changed.items()},opt=opt.state_dict(),logs=logs,rng=torch.get_rng_state()),p/'temp.pt')
        (p/'temp.pt').replace(p/'resume.pt')
        commit()
    out={}
    with torch.no_grad():
        for tag in c['panels']:
            if tag!="trace":out[tag]=[]
            for j,b in enumerate(ds[tag]):
                if tag=='trace':
                    snapshots={}
                    last=write([b],True)[0]
                    states={'after'+str(k):snapshots[k] for k in c['cuts']}
                    states['blocked']=write([b],False,True)[0]
                    assert all(torch.equal(x,y) for a1,a2 in zip(states['blocked'],states['after'+str(c['cuts'][0])],strict=True) for x,y in zip(a1,a2,strict=True))
                else:states={tag:write([b])[0]}
                for label,banks in states.items():
                    answers=[]
                    for row in b['rows']:
                        bs=[dict(rows=[dict(q=row['q'],y=[eos])])]
                        pred: Int[torch.Tensor, "1 S_prefix"] = torch.empty(
                            (1, 0), device=dev, dtype=torch.long
                        )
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
    return dict(contract=c,logs=logs,out=out,sha=digest(p/'resume.pt') if logs else c['pilot'])
def check(c):
    assert c['source']==digest(__file__) and c['app']==NAME and c['name'].isalnum()
    assert 0<=c['steps']<=384 and (not c['steps'] or 'confirm' not in c['panels'])
    while c['parent']['app'] in (NAME,'taal-230-suffix'):
        assert c['offset']==c['parent']['offset']+c['parent']['steps']
        c=c['parent']
    assert c['pilot']=={2736:'d6500d97501a59932f317de68015d177624666d85c2316762f04d7f587b869c2',17472:'1571bf5e51ba0eda356ce6380f4c2aa79e4b6ac841727a6dd7d188e4c8f49b04',17408:'f25f02e3e8252817cadcca4068077cc410a5b9d59c811cc5f7d5a9752aca6394'}[c['offset']]
@app.function(image=image,**dict(m.opts,gpu='A100',max_containers=6,timeout=3600))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    assert digest('/stream230.json')==c['data']
    ds=json.loads(Path('/stream230.json').read_bytes())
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
