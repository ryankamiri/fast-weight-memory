"""Controlled tests of question and story sensitivity in neural-only F."""
from architectures.taal.qwen import memory_shapes as ms
from jaxtyping import Bool, Float, Int
from scripts.modal_nouns217 import first,prev,a,s,h,m,torch,json,time,digest,Path,modal,F,diag,attach,origin,parent
from unittest.mock import patch
NAME='taal-233-reader'
ROOT=parent.ROOT.parent/NAME
T=parent.T.parent/'233_babilong_plan'
app=modal.App(NAME,include_source=False)
image=parent.image.add_local_file(T/'cases.json','/stream232.json')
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
            halt=16*(F.normalize(x,dim=-1)@v[:-9]+v[-9:][torch.arange(size,device=dev).clamp(max=8)])
            scores[:,:,r['eos']]=-1e5
            if r['eos']==151645:scores[:,:,151643]=-1e5
            if not torch.is_grad_enabled():
                scores[:,:,r['eos']]=torch.where(halt>0,1e5,-1e5)
        return scores,aux,rep,y,mask,halt,x
    eos=r['eos']
    people,rooms,items=ds['ids']
    def sketch(banks):
        return torch.cat([t.flatten()[::521] for layer in banks for t in layer]).float()
    def generate(banks,question):
        prior: Int[torch.Tensor, "1 S_prefix"] = torch.empty((1,0),device=dev,dtype=torch.long)
        for _ in range(32):
            logits=read([dict(rows=[dict(q=question,y=[eos])])],banks,[],prior)[0][:,-1]
            assert torch.isfinite(logits).all()
            prior=torch.cat([prior,logits.argmax(-1,keepdim=True)],1)
            if int(prior[0,-1])==eos:break
        return prior[0].tolist()
    def ask(banks,person):
        q=ds['template']
        return generate(banks,q[:4]+[person]+q[5:])
    import random
    joint=route=='Adapt'
    tiny=len(mem)!=28
    if joint:
        for par in params:par.requires_grad_(True)
        for group in opt.param_groups:group['lr']=1e-5
    torch.manual_seed(233)
    cache={}
    def inputs(b):
        nonlocal n
        k=tuple(b['ctx'])
        if k not in cache:
            banks=write([b])[0]
            feat=sketch(banks)
            n=4
            template=ds['template']
            rows=[dict(q=template[:4]+[v]+template[5:],y=[eos]) for v in people]
            logits=read([dict(rows=rows)],banks,[],torch.empty((4,0),device=dev,dtype=torch.long))[1][:,0]
            n=1
            value=(feat,logits[:,rooms].float())
            if joint:return value
            cache[k]=value
        return cache[k]
    with torch.no_grad():
        center=torch.stack([inputs(b)[0] for b in ds['static'][:16]+ds['moving'][:16]+ds['release'][:16]]).mean(0)
    # Shared bilinear question / state reader. Predict person or released, then mix room distributions.
    size=64
    reader=torch.nn.ModuleDict(dict(key=torch.nn.Linear(center.numel(),size*11,bias=False),query=torch.nn.Linear(vocab.shape[-1],size,bias=False))).to(dev)
    ro=torch.optim.AdamW(reader.parameters(),lr=.003)
    def forward(batch):
        pairs=[inputs(b) for b in batch]
        X=F.normalize(torch.stack([x for x,z in pairs])-center,dim=1)
        L=torch.stack([z for x,z in pairs])
        Q=h.tensor(model,[[t['q'][5] for t in b['rows']] for b in batch])
        q=F.normalize(reader['query'](vocab[Q].float()),dim=-1)
        scores=8*(q@reader['key'](X).view(len(batch),size,11))
        hlog,rel=scores.split((5,6),dim=-1)
        probs=hlog.softmax(-1)
        dist=probs[:,:,:4]@L.softmax(-1)+probs[:,:,4:]*rel.softmax(-1)
        return dist,hlog,rel
    def targets(bs):
        Y=h.tensor(model,[[rooms.index(t['y'][0]) for t in b['rows']] for b in bs])
        H=h.tensor(model,[[(people+[-1]).index(v) for v in b['holder']] for b in bs])
        return Y,H
    history=[]
    @torch.no_grad()
    def evaluate(keys):
        results={}
        for tag in keys:
            bs=ds[tag]
            hits=[];pred=[]
            for i in range(0,len(bs),4):
                piece=bs[i:i+4]
                P,H,R=forward(piece)
                y,hld=targets(piece)
                hits.extend(torch.stack([P.argmax(2)==y,H.argmax(2)==hld,(R.argmax(2)==y)|(hld!=4)],-1).tolist())
                pred.extend(torch.stack([P.argmax(2),H.argmax(2),R.argmax(2)],-1).tolist())
            z=torch.tensor(hits).view(-1,4,3)
            results[tag]=dict(groups=z.all(1).sum(0).tolist(),answers=z.sum((0,1)).tolist(),pred=pred)
            print('checked',tag,results[tag]['groups'],flush=True)
        return results
    keys=['ownTrain','moveTrain','dropTrain','ownDev','revDev','moveDev','dropDev']
    logs=[]
    best=None
    flat=0
    for i in range(c['steps']):
        rng=random.Random(233+i)
        k=['ownTrain','moveTrain','dropTrain'][i%3]
        pool=ds[k] if i<48 or i%4==0 else ds[['static','moving','release'][i%3]]
        j=2*rng.randrange(len(pool)//2)
        bs=pool[j:j+2]
        opt.zero_grad(set_to_none=True)
        ro.zero_grad(set_to_none=True)
        P,H,R=forward(bs)
        y,hld=targets(bs)
        loss=F.nll_loss(P.clamp_min(1e-10).log().flatten(0,1),y.flatten())
        if route!='Answer':
            loss=loss+F.cross_entropy(H.flatten(0,1),hld.flatten())
            if (hld==4).any():loss=loss+F.cross_entropy(R[hld==4],y[hld==4])
        loss.backward()
        norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
            list(reader.parameters()) + params, 1.0, error_if_nonfinite=True
        )
        ro.step()
        if joint:
            opt.step()
            assert int(opt.state[head]['step'])==offset+i+1
        logs.append([k,j,loss.item(),norm.item()])
        if i<2 or (i+1)%24==0:print('update',route,i+1,logs[-1],flush=True)
        if not tiny and (i+1)%24:continue
        ev=evaluate(keys)
        history.append({k:u['groups'] for k,u in ev.items()})
        score=sum(sum(ev[k]['groups'][:2]) for k in keys[3:])+ev['dropDev']['groups'][2]
        if best is None or score>best:
            best=score
            flat=0
            out=ev
            step=i+1
            torch.save(dict(contract=c,step=step,reader=reader.state_dict(),ro=ro.state_dict(),center=center,rng=torch.get_rng_state(),head=head.detach(),adapter=ad.state_dict(),extra=extra.state_dict(),changed={k:t.detach() for k,t in changed.items()},opt=opt.state_dict()),p/'resume.pt')
            commit()
        elif i>=48:flat+=1
        if i+1>=96 and flat>=3:break
    st=torch.load(p/'resume.pt',map_location='cpu',weights_only=True)
    reader.load_state_dict(st['reader'])
    ro.load_state_dict(st['ro'])
    with torch.no_grad():
        head.copy_(st['head'])
        ad.load_state_dict(st['adapter'])
        extra.load_state_dict(st['extra'])
        for k,t in changed.items():t.copy_(st['changed'][k])
        assert evaluate(['dropDev'])=={'dropDev':out['dropDev']}
        qa=[generate(write([b])[0],b['rows'][0]['q']) for b in ds['qa1']]
    assert digest(pilot)==c['pilot'] and digest(ck)==ref['sha']
    for hook in handles:hook.remove()
    return dict(contract=c,out=out,qa=qa,logs=logs,history=history,step=step,sha=digest(p/'resume.pt'))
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
