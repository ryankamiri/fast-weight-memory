"""Controlled tests of question and story sensitivity in neural-only F."""
from architectures.taal.qwen import memory_shapes as ms
from jaxtyping import Bool, Float, Int
from scripts.modal_nouns217 import first,prev,a,s,h,m,torch,json,time,digest,Path,modal,F,diag,attach,origin,parent
from unittest.mock import patch
NAME='taal-237-isolate'
ROOT=parent.ROOT.parent/NAME
T=parent.T.parent/'237_compression'
app=modal.App(NAME,include_source=False)
image=parent.image.add_local_file(T/'cases.json','/stream237.json')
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
            val: ms.HeadRead = apply(w) if w else a.read(z,init)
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
    def size_bytes(bank):
        return sum(t.numel()*t.element_size() for layer in bank for t in layer)
    with torch.no_grad():
        if route=='Cross':
            out={}
            for task in ('R','B'):
                cap=9 if task=='R' else 32
                pairs=[]
                for j,pair in enumerate(ds[task+'pair']):
                    banks=[write([b])[0] for b in pair]
                    rows=[b['rows'][0] for b in pair]
                    assert rows[0]['q']==rows[1]['q']
                    pos=next(i for i,(u,v) in enumerate(zip(rows[0]['y'],rows[1]['y'])) if u!=v)
                    prior=torch.tensor([rows[0]['y'][:pos]],device=dev,dtype=torch.long)
                    examples=[]
                    for side,own in enumerate(banks):
                        row=rows[side]
                        targets=[x['y'][pos] for x in (row,rows[1-side])]
                        assert eos not in targets
                        init=reset(own)
                        def probe(w):
                            z=read([dict(rows=[dict(q=row['q'],y=[eos])])],w,[],prior)[0][0,-1]
                            return float(z[targets[0]]-z[targets[1]])
                        variants=dict(native=own,reset=init)
                        for k in range(4):
                            for label,src in [('swap',banks[1-side]),('remove',init)]:
                                variants[label+str(k+1)]=[v if i*4//len(mem)==k else own[i] for i,v in enumerate(src)]
                        rec={'margin':{k:probe(w) for k,w in variants.items()}}
                        for k,w in variants.items():
                            if task!=bench or k=='native':rec[k]=gen(w,row)
                        examples.append(rec)
                    pairs.append(examples)
                    if not j or (j+1)%4==0:print('verified pair',c['name'],task,j+1,flush=True)
                out[task]=pairs
        else:
            saved=[mod[1].weight.clone() for mod in mods]
            def toggle(active):
                for mod,value in zip(mods,saved,strict=True):
                    if active:mod[1].weight.copy_(value)
                    else:mod[1].weight.zero_()
            for j,b in enumerate(ds[bench+'eval']):
                row=b['rows'][0]
                rec={}
                if route=='LoRA':
                    for wr in (1,0):
                        toggle(wr)
                        bank=write([b])[0]
                        for rd in (1,0):
                            toggle(rd)
                            rec[str(wr)+str(rd)]=gen(bank,row)
                    toggle(True)
                else:
                    target=2 if bench=='R' else 3
                    def keep(bank,ks):
                        return [layer if i*4//len(mem) in ks else () for i,layer in enumerate(bank)]
                    bank=write([b])[0]
                    rec['bytes']=size_bytes(bank)
                    sparse=keep(bank,[target])
                    del bank
                    rec['kept']=size_bytes(sparse)
                    if len(mem)==28:assert rec['kept']*4==rec['bytes']
                    rec[str(target+1)]=gen(sparse,row)
                    del sparse
                    bank=write([b])[0]
                    rec['all']=gen(bank,row)
                    for k in range(4):
                        if k!=target:rec[str(k+1)]=gen(keep(bank,[k]),row)
                    rec['late']=gen(keep(bank,[2,3]),row)
                    rec['none']=gen(keep(bank,[]),row)
                    if j<3:
                        reference=[bank[i] if i*4//len(mem)==target else v for i,v in enumerate(reset(bank))]
                        assert rec[str(target+1)]==gen(reference,row)
                        assert rec['none']==gen(reset(bank),row)
                        del reference
                    del bank
                out.append(rec)
                if not j or (j+1)%10==0:print('evaluated',c['name'],j+1,flush=True)
    assert digest(pilot)==c['pilot'] and digest(ck)==ref['sha']
    for hook in handles:hook.remove()
    return dict(contract=c,logs=logs,out=out,sha=digest(p/'resume.pt') if logs else c['pilot'],device=torch.cuda.get_device_name() if dev.type=='cuda' else 'cpu')
def check(c):
    assert c['source']==digest(__file__) and c['app']==NAME and c['name'].isalnum()
    assert c['steps']==0 and c['phase'] in ('Cross','LoRA','Compress') and c['fresh']==(c['bench']=='B')
    while c['parent']['app']==NAME:
        assert c['offset']==c['parent']['offset']+(c['parent']['steps'] if c['fresh'] else 0)
        c=c['parent']
    assert c['pilot']=={2736:'d6500d97501a59932f317de68015d177624666d85c2316762f04d7f587b869c2',17472:'1571bf5e51ba0eda356ce6380f4c2aa79e4b6ac841727a6dd7d188e4c8f49b04',17408:'f25f02e3e8252817cadcca4068077cc410a5b9d59c811cc5f7d5a9752aca6394'}[c['offset']]
@app.function(image=image,**dict(m.opts,gpu='A100',max_containers=10,timeout=4200))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    assert digest('/stream237.json')==c['data']
    ds=json.loads(Path('/stream237.json').read_bytes())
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
