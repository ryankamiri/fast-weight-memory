"""Controlled tests of question and story sensitivity in neural-only F."""
from architectures.taal.qwen import memory_shapes as ms
from jaxtyping import Bool, Float, Int
from scripts.modal_nouns217 import first,prev,a,s,h,m,torch,json,time,digest,Path,modal,F,diag,attach,origin,parent
from unittest.mock import patch
NAME='taal-241-dense'
ROOT=parent.ROOT.parent/NAME
T=parent.T.parent/'241_dense'
app=modal.App(NAME,include_source=False)
image=parent.image.add_local_file(T/'cases.json','/stream241.json')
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
    route=c['arm']
    del state
    for par in params:par.requires_grad_(c['phase'] in ('Train','Mixed'))
    def gated(
        w: ms.Weights,
        mu: ms.Momentum,
        k: ms.WriteVectors,
        v: ms.WriteVectors,
        eta: ms.WriteStrength,
        beta: ms.MomentumCoefficient,
    ) -> ms.WriteState:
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
            cut=bs[0].get('cut',0)
            with torch.set_grad_enabled(torch.is_grad_enabled() and i>=cut):
                val=gated(w,mu,k,v@ad.value,eta*strength,beta)
            if capture and i>=cut-1:
                if (count-1)%len(mem)==0:history.append([])
                history[-1].append(val[0])
            return val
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
                return a.read(z,weights)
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
    bench=c['bench']
    logs=[]
    tiny=len(mem)!=28
    strength=1.
    capture=False
    def encode(b,trace=False):
        nonlocal capture
        capture=trace
        w,_,history,_=write([b])
        return w,history
    def measure(rows,w):
        nonlocal n
        n=len(rows)
        scores,_,_,y,mask,halt,_=read([dict(rows=rows)],w,[])
        valid=mask & (y!=eos)
        logp=scores.float().log_softmax(-1)
        ce=-(logp.gather(-1,y.unsqueeze(-1)).squeeze(-1)*valid).sum(1)/valid.sum(1)
        stop=(F.binary_cross_entropy_with_logits(halt,(y==eos).float(),reduction='none')*mask).sum(1)/mask.sum(1)
        return ce,stop,logp,valid
    def objective(b):
        replay='delay' in b
        if replay:
            length=b['delay'] if c['long'] else 4096
            # Same final four filler chunks, with extra filler inserted before them.
            start=b['start']
            filler=(ds['fill']*2)[start:start+length-2048]
            assert len(filler)==length-2048
            x=b['ctx']+filler[2048:]+filler[:2048]
            b=dict(b,ctx=x,cut=len(x)//512-4)
        _,hist=encode(b,True)
        terms=[]; penalties=[]; prev=None; losses=[]
        events=b['events']
        if replay:
            assert len(hist)==5
            events=[dict(rows=b['rows'],j=None)]*5
        for t,(event,w) in enumerate(zip(events,hist,strict=True)):
            ce,stop,lp,valid=measure(event['rows'],w)
            j=event['j']
            idx=[i for i in range(len(ce)) if i!=j]
            keep=ce.new_zeros(())
            if idx and c['kl'] and prev is not None:
                size=min(prev.size(1),lp.size(1))
                kl=F.kl_div(lp[idx,:size],prev[idx,:size],log_target=True,reduction='none').sum(-1)
                keep=kl[valid[idx,:size]].mean()
            prev=lp.detach()
            if replay and not t:continue
            terms.append(ce.mean()+stop.mean()+keep)
            penalties.append(keep)
            losses.append(ce.mean())
        return torch.stack(terms).mean(),torch.stack(losses).mean(),torch.stack(penalties).mean()
    @torch.no_grad()
    def generate(rows,w):
        nonlocal n
        n=len(rows)
        prior: Int[torch.Tensor, "n 0"] = torch.empty((n,0),device=dev,dtype=torch.long)
        done: Bool[torch.Tensor, "n"] = torch.zeros(n,device=dev,dtype=torch.bool)
        for j in range(9 if bench=='R' else 32):
            z=read([dict(rows=[dict(q=x['q'],y=[eos]) for x in rows])],w,[],prior)[0][:,-1]
            assert torch.isfinite(z).all()
            token=z.argmax(1).masked_fill(done,eos)
            prior=torch.cat([prior,token[:,None]],1)
            done|=token==eos
            if bool(done.all()):break
        return [seq[:seq.index(eos)+1] if eos in seq else seq for seq in prior.tolist()]
    @torch.no_grad()
    def panel(tag,path=False):
        pred=[]
        for b in ds[bench+tag]:
            w,hist=encode(b,path)
            seq=generate(b['rows'],w)
            record=dict(pred=seq,hits=[v==r['y'] for v,r in zip(seq,b['rows'],strict=True)])
            if path:
                record['path']=[generate(e['rows'],bank) for e,bank in zip(b['events'],hist,strict=True)]
                assert record['path'][-1]==seq
            pred.append(record)
        return pred
    out={}
    stages=[]
    def save():
        torch.save(dict(contract=c,updates=len(logs),rng=torch.get_rng_state(),head=head.detach(),adapter=ad.state_dict(),extra=extra.state_dict(),changed={k:t.detach() for k,t in changed.items()},opt=opt.state_dict(),logs=logs,stages=stages),p/'temp.pt')
        (p/'temp.pt').replace(p/'resume.pt')
        commit()
    if c['steps']:
        moments=int(opt.state[extra['halt']]['step'])
        for ix,b in enumerate(ds[bench+'train']):
            opt.zero_grad(set_to_none=True)
            loss,ce,penalty=objective(b)
            loss.backward()
            norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            logs.append([ix+1,b.get('delay',0) if c['long'] else int('delay' in b)*4096,loss.item(),ce.item(),penalty.item(),norm.item()])
            assert int(opt.state[extra['halt']]['step'])==moments+ix+1
            if ix in (0,3,7) or (ix+1)%16==0:print('update',c['name'],logs[-1],flush=True)
            del loss,ce,penalty
            if (ix+1)%32==0 or tiny:save()
        assert len(logs)==c['steps'] and max(r[-1] for r in logs)>0
        st=torch.load(p/'resume.pt',map_location='cpu',weights_only=True,mmap=True)
        assert st['contract']==c and st['updates']==len(logs)
        assert torch.equal(st['head'],head.detach().cpu())
        del st
    for tag in c['panels']:
        out[tag]=panel(tag,tag in ('dense','mixed'))
        print('evaluated',c['name'],tag,flush=True)
    assert digest(pilot)==c['pilot'] and digest(ck)==ref['sha']
    for hook in handles:hook.remove()
    return dict(contract=c,logs=logs,out=out,stages=stages,sha=digest(p/'resume.pt') if logs else c['pilot'],device=torch.cuda.get_device_name() if dev.type=='cuda' else 'cpu')
def check(c):
    assert c['source']==digest(__file__) and c['app']==NAME and c['name'].isalnum()
    assert c['steps'] in (0,64) and c['parent']['app']=='taal-240-preserve'
    assert c['offset']=={'R':17664,'B':2928}[c['bench']]
    assert c['pilot']=={'R':'9924853bdc22a00b4fe8e22bbe66241311e98278de8f702eaea33c5689864793','B':'887f83b606908f1301c01d193b71dd1abdf8d57587a837474d28faee3464cfe3'}[c['bench']]
@app.function(image=image,**dict(m.opts,gpu='A100-80GB',max_containers=10,timeout=2700))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    assert digest('/stream241.json')==c['data']
    ds=json.loads(Path('/stream241.json').read_bytes())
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
