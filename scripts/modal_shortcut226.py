"""Controlled tests of question and story sensitivity in neural-only F."""
from architectures.taal.qwen import memory_shapes as ms
from jaxtyping import Bool, Float, Int
from scripts.modal_nouns217 import first,prev,a,s,h,m,torch,json,time,digest,Path,modal,F,diag,attach,origin,parent
from unittest.mock import patch
NAME='taal-226-shortcut'
ROOT=parent.ROOT.parent/NAME
T=parent.T.parent/'226_shortcut'
app=modal.App(NAME,include_source=False)
image=parent.image.add_local_file(T/'pairs.json','/stream226.json')
def work(model,c,ds,ck,pilot,p,commit):
    ref=origin(c)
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
        with torch.no_grad():
            assert changed.keys()==state['changed'].keys()
            for key,t in changed.items():t.copy_(state['changed'][key])
        opt.load_state_dict(state['opt'])
    offset=int(opt.state[head]['step'])
    assert offset==c['offset']
    if len(mem)==28:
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
    def forward(batch,w=None,prior=None):
        nonlocal n
        n=2
        if w is None:w=write(batch)[0]
        return read(batch,w,[],prior)
    @torch.no_grad()
    def generate(batch,w):
        pred=torch.empty((len(batch)*2,0),device=dev,dtype=torch.long)
        done=torch.zeros(len(pred),device=dev,dtype=torch.bool)
        for i in range(9):
            scores,aux,_,_,_,halt,x=forward(batch,w,pred)
            if not i:
                logits=aux[:,0,rooms].float()
                features=x[:,0].float()
                assert torch.isfinite(logits).all()
            tok=scores[:,-1].argmax(-1).masked_fill(done,eos)
            pred=torch.cat([pred,tok[:,None]],1)
            done|=tok==eos
            if done.all():break
        return pred.tolist(),logits,features
    def record(b,labels,generated):
        ids,z,_=generated
        seq=[row[:row.index(eos)+1] if eos in row else row for row in ids]
        return dict(ix=b['ix'],labels=labels,seq=seq,z=z.tolist(),hit=[row==[rooms[l],eos] for row,l in zip(seq,labels,strict=True)])
    @torch.no_grad()
    def diagnostics():
        out=[]
        if mode=='C':
            feats=[];targets=[]
            for group in ['fit','probe']:
                for b in ds[group]:
                    for shift in range(6):
                        labels=[shift,(shift+1+b['ix']%5)%6]
                        batch=[story(b,labels)]
                        w=write(batch)[0]
                        prior: Int[torch.Tensor, "2 0"] = torch.empty((2,0),device=dev,dtype=torch.long)
                        x=forward(batch,w,prior)[-1][:,0].float()
                        feats.append(x.cpu())
                        targets.extend(labels)
                if group=='fit':cut=len(targets)
                print('encoded',group,len(targets),flush=True)
            x=torch.cat(feats).double()
            x=F.normalize(x-x[:cut].mean(0),dim=1)
            y=torch.tensor(targets)
            gram=x[:cut]@x[:cut].T
            weights=(x[cut:]@x[:cut].T)@torch.linalg.inv(gram+.01*torch.eye(cut))
            def probe(target):
                return (weights@F.one_hot(target,6).double()).argmax(1)
            pred=probe(y[:cut])
            rng=torch.Generator().manual_seed(226)
            null=[int((probe(y[torch.randperm(cut,generator=rng)])==y[cut:]).sum()) for _ in range(100)]
            return dict(target=y[cut:].tolist(),pred=pred.tolist(),null=null,cut=cut)
        for j,b in enumerate(ds['probe']+ds['fit']):
            a0,b0=b['pair']
            alt=next(t for t in [(a0+2)%6,(a0+3)%6] if t!=b0)
            labs=[[a0,b0],[b0,a0] if mode=='A' else [alt,b0]]
            batch=[story(b,l) for l in labs]
            w=write(batch)[0]
            native=generate(batch,w)
            result=record(b,sum(labs,[]),native)
            if mode=='A':
                donor=[tuple(t.flip(0) for t in pair) for pair in w]
                swapped=generate(batch,donor)
                assert torch.allclose(swapped[1],native[1].roll(2,0),atol=.001)
                result['swap']=record(b,labs[1]+labs[0],swapped)
            out.append(result)
            if j%10==0:print('diagnostic',mode,j+1,flush=True)
        return out
    logs=[]
    out={}
    if mode in 'ABC':out=diagnostics()
    else:
        import random
        for g in opt.param_groups:g['lr']*=c['scale']
        @torch.no_grad()
        def evaluate(group,shift=0,remove=False):
            results=[]
            for b in ds[group]:
                pair=b["pair"] if not shift else next(x for off in range(1,6) if not set(x:=[(l+off)%6 for l in b["pair"]]).intersection(b["pair"]))
                batch=[story(b,pair),story(b,pair[::-1])]
                w=write(batch)[0]
                if remove:w=[tuple(torch.zeros_like(t) for t in layer) for layer in w]
                results.append(record(b,pair+pair[::-1],generate(batch,w)))
            return results
        for i in range(c['steps']):
            length=len(ds['train'])
            order=list(range(length))
            random.Random(226+i//length).shuffle(order)
            b=ds['train'][order[i%length]]
            pair=b['pair']
            batch=[story(b,pair),story(b,pair[::-1])]
            opt.zero_grad(set_to_none=True)
            scores,aux,rep,y,mask,halt,x=forward(batch)
            ce: Float[torch.Tensor, ""] = F.cross_entropy(scores[:,0],y[:,0])
            stop: Float[torch.Tensor, ""] = (
                F.binary_cross_entropy_with_logits(halt, (y == eos).float())
                + 0.5 * (F.softplus(1 - halt[:, 1]) + F.softplus(1 + halt[:, 0])).mean()
            )
            z=aux[:,0,rooms].reshape(2,2,6)
            label=torch.tensor([pair,pair[::-1]],device=dev).unsqueeze(-1)
            def contrast(axis):
                margin=(z-z.flip(axis)).gather(2,label)
                return F.softplus(1-margin).mean()
            cf,qc=contrast(0),contrast(1)
            loss=ce+stop+.5*(cf*(mode in 'EG')+qc*(mode in 'FG'))
            loss.backward()
            norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            assert int(opt.state[head]['step'])==offset+i+1
            logs.append([b['ix'],ce.item(),stop.item(),cf.item(),qc.item(),norm.item(),int((scores[:,0].argmax(1)==y[:,0]).sum())])
            if i<2 or (i+1)%48==0:print('update',mode,i+1,logs[-1],flush=True)
            if i+1 in [96,192,288,384,480,c['steps']]:
                out[str(i+1)]=evaluate('train')
                print('trained',mode,i+1,sum(sum(r['hit']) for r in out[str(i+1)]),flush=True)
                if i+1==288 or i+1==c['steps']:
                    torch.save(dict(contract=c,head=head.detach(),adapter=ad.state_dict(),extra=extra.state_dict(),changed={k:t.detach() for k,t in changed.items()},opt=opt.state_dict(),logs=logs,rng=torch.get_rng_state()),p/'temp.pt')
                    (p/'temp.pt').replace(p/('resume.pt' if i+1==c['steps'] else 'half.pt'))
                    commit()
        out['transfer']=evaluate('hold')
        out['novel']=evaluate('train',3)
        out['zero']=evaluate('train',remove=True)
    assert digest(pilot)==c['pilot'] and digest(ck)==ref['sha']
    for hook in handles:hook.remove()
    return dict(contract=c,logs=logs,offset=offset,out=out,sha=digest(p/'resume.pt') if logs else c['pilot'],rates=[g['lr'] for g in opt.param_groups])

def check(c):
    assert c['source']==digest(__file__) and c['app']==NAME and c['name'].isalnum()
    assert c['mode'] in list('ABCDEFG')
    if c['mode'] in 'ABC':
        assert c['steps']==0 and c['offset']==18108 and c['pilot']=='6c159711ce66119f79c1b35d49569d656a629ed8fc69b2d43086faefb6874b6f'
    else:
        assert c['steps']==576 and c['offset']==17408 and c['pilot']=='f25f02e3e8252817cadcca4068077cc410a5b9d59c811cc5f7d5a9752aca6394'
@app.function(image=image,**dict(m.opts,gpu='A100-80GB',max_containers=6,timeout=2700))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    assert digest('/stream226.json')==c['data']
    ds=json.loads(Path('/stream226.json').read_bytes())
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
