"""Controlled tests of question and story sensitivity in neural-only F."""
from architectures.taal.qwen import memory_shapes as ms
from jaxtyping import Bool, Float, Int
from scripts.modal_nouns217 import first,prev,a,s,h,m,torch,json,time,digest,Path,modal,F,diag,attach,origin,parent
from unittest.mock import patch
NAME='taal-239-writes'
ROOT=parent.ROOT.parent/NAME
T=parent.T.parent/'239_writes'
app=modal.App(NAME,include_source=False)
image=parent.image.add_local_file(T/'cases.json','/stream239.json')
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
    # Release after setup
    params=[t for group in opt.param_groups for t in group['params']]
    assert not any(t.requires_grad for t in model.parameters())
    assert r['path']=='neural' and not r['width'] and r['chunk']==512 and r['inject']=='kv'
    route_test="native"
    n=1
    info={}
    rates=[]
    route=c['phase']
    del state
    for par in params:par.requires_grad_(False)
    def gated(
        w: ms.Weights,
        mu: ms.Momentum,
        k: ms.WriteVectors,
        v: ms.WriteVectors,
        eta: ms.WriteStrength,
        beta: ms.MomentumCoefficient,
    ) -> ms.WriteState:
        tape.append(((w,mu) if len(tape)<len(mem) else None,k,v,eta,beta))
        return a.update(w,mu,k,v,eta,beta,'dot')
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
            k=F.normalize(k+(0. if route_test=='no_address' else .15)*loc[:,:,r['chunk']*i:r['chunk']*(i+1)],dim=-1)

            if not i:
                u,t=w
                w=(torch.cat([u,u.roll(1,-2)],-1),F.normalize(torch.cat([t,t.roll(1,-1)],-2),dim=-2))
            return gated(w,mu,k,v@ad.value,eta,beta)
        with patch.object(s.bank.m,'step',step):
            _,banks,cache=a.encode(model,mem,r,ids)
        assert count==len(mem)*((ids.size(1)+r['chunk']-1)//r['chunk']) and cache is None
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
            z: ms.HeadRead = F.normalize(
                l.address(raw + l.lora[0](u), 0) + (0.0 if route_test == "no_address" else 0.15) * addr,
                dim=-1,
            )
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
            if route_test in ('neutral_kv','no_slots'):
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
            halt=16*(F.normalize(x,dim=-1)@v[:-9]+v[-9:][torch.arange(size,device=dev).clamp(max=8)])
            scores[:,:,r['eos']]=-1e5
            if r['eos']==151645:scores[:,:,151643]=-1e5
            if not torch.is_grad_enabled():
                scores[:,:,r['eos']]=torch.where(halt>0,1e5,-1e5)
        return scores,aux,rep,y,mask,halt,x
    eos=r['eos']

    out=[]
    cap=9 if c['bench']=='R' else 32
    def gen(w,row,length=None):
        prior: Int[torch.Tensor, "1 S_prefix"] = torch.empty((1,0),device=dev,dtype=torch.long)
        for j in range(cap if length is None else length):
            logits=read([dict(rows=[dict(q=row['q'],y=[eos])])],w,[],prior)[0][:,-1]
            assert torch.isfinite(logits).all()
            if length is not None:logits[:,eos]=-1e5
            prior=torch.cat([prior,logits.argmax(-1,keepdim=True)],1)
            if int(prior[0,-1])==eos:break
        return prior[0].tolist()
    def reset(state):
        result=[]
        for layer,(wx,wt) in zip(mem,state):
            x,t=(F.normalize(t,dim=-2) for t in layer.initial)
            result.append((torch.cat([x,x.roll(1,-2)],-1).expand_as(wx),F.normalize(torch.cat([t,t.roll(1,-1)],-2),dim=-2).expand_as(wt)))
        return result
    bench=c['bench']
    logs=[]
    N=len(mem)
    small=N!=28
    models={}
    with torch.no_grad():
        if route=='F':
            for name,(kind,sha) in ds['gates'].items():
                gate=torch.nn.Sequential(torch.nn.Linear({'chunk':d,'token':d,'surprise':1,'aware':3*d,'mix':3*d}[kind],24),torch.nn.SiLU(),torch.nn.Linear(24,1)).to(dev)
                if not small:
                    path=ROOT.parent/'taal-232-learn'/name/'resume.pt'
                    assert digest(path)==sha
                    st=torch.load(path,map_location='cpu',weights_only=True)
                    assert st['contract']['name']==name
                    gate.load_state_dict(st['gate'])
                    del st
                models[name]=gate
        def summarize(g,mask):
            z=g.reshape(-1)
            if z.numel()==1:return z.expand(11)
            vals=torch.stack([(z*(mask==j)).sum()/(mask==j).sum().clamp_min(1) for j in range(6)])
            return torch.cat([vals,z.mean()[None],z.std(unbiased=False)[None],z.min()[None],z.max()[None],(z<.5).float().mean()[None]])
        def apply_gate(name,w,mu,k,v,eta,beta,mask):
            kind=ds['gates'][name][0]
            feat=F.normalize(k,dim=-1)
            if kind in ('surprise','aware','mix'):
                pred=a.read(k,w)
                diff=v-pred
                if kind=='surprise':feat=torch.log1p(diff.norm(dim=-1,keepdim=True))
                else:feat=torch.cat([feat,F.normalize(pred,dim=-1),F.normalize(diff,dim=-1)],-1)
            feat=feat.mean(1)
            if kind in ('chunk','aware'):feat=feat.mean(1,keepdim=True)
            g=models[name](feat).sigmoid()[:,None]
            stats.append(summarize(g,mask))
            alpha=g.mean(2,keepdim=True)
            if g.shape[2]>1:v=v*g/alpha.clamp_min(1e-5)
            new: ms.Weights
            vel: ms.Momentum
            new,vel=a.update(w,mu,k,v,eta,beta,'dot')
            return tuple(x+alpha*(y-x) for x,y in zip(w,new)),tuple(x+alpha*(y-x) for x,y in zip(mu,vel))
        rows=ds[bench]
        if route=='F':rows=[b for b in rows if b['ix']<12]
        if route=='E':rows=[b for b in rows if b['n']==0 and b['pos']==96]
        for j,b in enumerate(rows):
            if route=='E' and not small:
                start=j*1501
                fill=(ds['fill']*3)[start:start+65024]
                b=dict(b,ctx=b['ctx'][:512]+fill,mask=b['mask'][:512]+[0]*len(fill))
                assert len(b['ctx'])==65536
            maskall=torch.tensor(b['mask'],device=dev)
            row=b['rows'][0]
            tape=[]
            original=write([b])[0]
            native=gen(original,row)
            rec=dict(ix=b['ix'],n=b['n'],native=native)
            del original
            chunks=len(tape)//N
            assert len(tape)==chunks*N
            variants={'ABD':['trace'],'C':['mean','shuffle','noCompetitor'],'E':['noMomentum','noGradient','freeze'],'F':list(models)}[route]
            for variant in variants:
                stats=[]; trajectory=[]; current=[None]*N
                for idx,(initial,k,v,eta,beta) in enumerate(tape):
                    chunk,i=divmod(idx,N)
                    w,mu=initial if not chunk else current[i]
                    mask=maskall[chunk*512:(chunk+1)*512]
                    if variant=='mean':eta=eta.mean(2,keepdim=True).expand_as(eta)
                    if variant=='shuffle':
                        if i==0:perm=torch.randperm(len(mask),device=dev)
                        eta=eta[:,:,perm]
                    if variant=='noCompetitor':eta=eta*((mask!=3)&(mask!=4))[None,None,:,None]
                    if chunk and variant=='noMomentum':beta=beta*0
                    if chunk and variant=='noGradient':eta=eta*0
                    if chunk and variant=='freeze':new,vel=w,mu
                    elif route=='F':new,vel=apply_gate(variant,w,mu,k,v,eta,beta,mask)
                    else:new,vel=a.update(w,mu,k,v,eta,beta,'dot')
                    current[i]=(new,vel)
                    if variant=='trace':
                        e=eta[0,:,:,0]
                        counts=torch.nn.functional.one_hot(mask,6).float()
                        means=(e@counts)/counts.sum(0).clamp_min(1)
                        rel=(sum((x-y).square().sum() for x,y in zip(new,w))/sum(y.square().sum() for y in w)).sqrt()
                        stats.append(torch.cat([means,e.mean(1,keepdim=True),e.std(1,unbiased=False,keepdim=True),beta.reshape(-1,1),rel.expand(e.size(0),1)],1))
                    if i==N-1 and (variant=='trace' or (route=='E' and chunk+1 in (1,8,32,64))):
                        trajectory.append(gen([q[0] for q in current],row))
                ans=gen([q[0] for q in current],row)
                if variant=='trace':assert ans==native
                info1=dict(answer=ans,path=trajectory)
                if stats:
                    arr=torch.stack(stats)
                    assert torch.isfinite(arr).all()
                    if route=='ABD':
                        import base64,zlib
                        info1['raw']=base64.b64encode(zlib.compress(arr.cpu().numpy().astype('<f4').tobytes())).decode()
                    else:
                        mat=arr.view(chunks,N,-1)
                        info1['rates']=mat.mean(1).tolist()
                        info1['range']=[float(mat[:,:,8].min()),float(mat[:,:,9].max())]
                rec[variant]=info1
                del current
            out.append(rec)
            tape.clear()
            if not j or (j+1)%8==0 or route=='E':print('scored',c['name'],j+1,len(rows),flush=True)
    assert digest(pilot)==c['pilot'] and digest(ck)==ref['sha']
    for hook in handles:hook.remove()
    return dict(contract=c,logs=logs,out=out,sha=digest(p/'resume.pt') if logs else c['pilot'],device=torch.cuda.get_device_name() if dev.type=='cuda' else 'cpu')
def check(c):
    assert c['source']==digest(__file__) and c['app']==NAME and c['name'].isalnum()
    assert c['steps']==0 and c['phase'] in ('ABD','C','E','F')
    while c['parent']['app']==NAME:
        assert c['offset']==c['parent']['offset']+(c['parent']['steps'] if c['fresh'] else 0)
        c=c['parent']
    assert c['pilot']=={2736:'d6500d97501a59932f317de68015d177624666d85c2316762f04d7f587b869c2',17472:'1571bf5e51ba0eda356ce6380f4c2aa79e4b6ac841727a6dd7d188e4c8f49b04',17408:'f25f02e3e8252817cadcca4068077cc410a5b9d59c811cc5f7d5a9752aca6394'}[c['offset']]
@app.function(image=image,**dict(m.opts,gpu='A100',max_containers=10,timeout=4200))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    assert digest('/stream239.json')==c['data']
    ds=json.loads(Path('/stream239.json').read_bytes())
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
