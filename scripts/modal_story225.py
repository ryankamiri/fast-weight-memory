"""BABILong adaptation of protected neural-only F."""
from architectures.taal.qwen import memory_shapes as ms
from jaxtyping import Bool, Float, Int
from scripts.modal_nouns217 import first,prev,a,s,h,m,torch,json,time,digest,Path,modal,F,diag,attach,origin,parent
from unittest.mock import patch
NAME='taal-225-story'
ROOT=parent.ROOT.parent/NAME
T=parent.T.parent/'225_story'
app=modal.App(NAME,include_source=False)
image=parent.image.add_local_file(T/'cues.json','/stream225.json')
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

    @torch.no_grad()
    def decode(w,rows):
        ans=[]
        for row in rows:
            bs=[dict(rows=[row])]
            scores=read(bs,w,[])[0]
            assert torch.isfinite(scores).all()
            scores[:,:,eos]=-1e5
            pred: Int[torch.Tensor, "1 S_prefix"] = torch.empty((1,0),device=dev,dtype=torch.long)
            for _ in range(9):
                step=read(bs,w,[],pred)[0][:,-1]
                assert torch.isfinite(step).all()
                pred=torch.cat([pred,step.argmax(-1)[:,None]],1)
                if pred[0,-1].item()==eos:break
            ans.append([pred[0].tolist(),scores[0,:-1].argmax(-1).tolist()])
        return ans
    import random
    rooms=[5163,50802,9780,14852,13551,13829] if len(mem)==28 else [v%490 for v in [5163,50802,9780,14852,13551,13829]]
    logs=[]
    for group in opt.param_groups:
        group.setdefault('base225',group['lr'])
        group['lr']=group['base225']*c['scale']
    def prepare(row,train=False):
        if c['mode']=='bridge' and train and i%3==0:return dict(row,q=row['cue'],ctx=row['short'],boundary=0)
        if c['mode'] in ('bridge','cueonly'):return dict(row,q=row['cue'])
        if c['mode']=='original':return row
        if 'natural' in c['mode']:return dict(row,q=row['natural'])
        for key in ('short','inline'):
            if key in c['mode']:return dict(row,q=row['cue'],ctx=row[key],boundary=0)
        if 'events' in c['mode']:return dict(row,ctx=row['events'],boundary=0)
        return row
    for i in range(c['steps']):
        j=offset-17408+i
        keys=sorted(ds['train'])
        if 'person' in c['mode']:keys=[k for k in keys if k.startswith('qa1')]
        key=keys[j%len(keys)]
        row=ds['train'][key][(j//5+137*(j%5))%len(ds['train'][key])]
        row=prepare(row,True)
        batch=[]
        perm=rooms.copy()
        random.Random(225+j).shuffle(perm)
        for shift in range(3 if 'pair' in c['mode'] else 1):
            mapping=dict(zip(rooms,perm[shift:]+perm[:shift]))
            def rotate(x):return [mapping.get(v,v) for v in x]
            cut=row['boundary']
            batch.append(dict(row,ctx=row['ctx'][:cut]+rotate(row['ctx'][cut:]),q=rotate(row['q']),y=rotate(row['y'])))
        opt.zero_grad(set_to_none=True)
        banks=write(batch)[0]
        scores,aux,rep,y,mask,halt,x=read([dict(rows=batch)],banks,[])
        valid=mask&(y!=eos)
        ce: Float[torch.Tensor, ""] = F.cross_entropy(scores[valid],y[valid])
        stop: Float[torch.Tensor, ""] = (
            F.binary_cross_entropy_with_logits(halt, (y == eos).float())
            + 0.5 * (F.softplus(1 - halt[:, -1]) + F.softplus(1 + halt[:, 0])).mean()
        )
        loss=ce+stop
        loss.backward()
        norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        assert int(opt.state[head]['step'])==offset+i+1
        logs.append([key,row['ix'],len(row['ctx']),ce.item(),stop.item(),norm.item(),(scores[valid].argmax(-1)==y[valid]).float().mean().item()])
        if i<2 or (i+1)%50==0:print('update',c['name'],offset+i+1,logs[-1],flush=True)
        if i+1 in (c['steps']//2,c['steps']):
            torch.save(dict(contract=c,head=head.detach(),adapter=ad.state_dict(),extra=extra.state_dict(),changed={k:t.detach() for k,t in changed.items()},opt=opt.state_dict(),logs=logs,rng=torch.get_rng_state()),p/'temp.pt')
            (p/'temp.pt').replace(p/('resume.pt' if i+1==c['steps'] else 'half.pt'))
            commit()
    out={}
    with torch.no_grad():
        for k,rows in ds[c['split']].items():
            out[k]=[]
            for row in rows:
                row=prepare(row)
                banks=write([row])[0]
                if 'reset' in c['mode']:
                    banks=[tuple(t*0 for t in pair) for pair in banks]
                out[k].append(decode(banks,[row])[0])
                if len(out[k]) in (1,len(rows)):print('evaluated',c['name'],k,len(out[k]),flush=True)
    assert digest(pilot)==c['pilot'] and digest(ck)==ref['sha']
    for hook in handles:hook.remove()
    return dict(contract=c,logs=logs,offset=offset,out=out,sha=digest(p/'resume.pt') if logs else c['pilot'],rates=[g['lr'] for g in opt.param_groups])

def check(c):
    assert c['source']==digest(__file__) and c['app']==NAME and Path(c['name']).name==c['name'] and c['name'].isalnum()
    assert c['steps'] in range(1001) and c['split'] in ['dev','test']
    assert not c['steps'] or c['split']=='dev' and c['mode'] in ('natural','inline','short','shortpair','naturalpair','inlinepair','cueonly','bridge','original')
    root=c
    while root['parent']['app']==NAME:
        assert root['offset']==root['parent']['offset']+root['parent']['steps']
        root=root['parent']
    assert root['offset']==17408 and root['pilot']=='f25f02e3e8252817cadcca4068077cc410a5b9d59c811cc5f7d5a9752aca6394'

@torch.no_grad()
def full(model,c,ds,eos):
    out={}
    for k,rows in ds[c['split']].items():
        out[k]=[]
        for row in rows:
            ids=row['ctx']+row['q']
            pred=[]
            for i in range(9):
                token=model(input_ids=h.tensor(model,[ids+pred]),use_cache=False,logits_to_keep=1).logits[0,-1].argmax().item()
                pred.append(token)
                if token in (151643,eos):break
            out[k].append([pred,[]])
            if len(out[k]) in (1,len(rows)):print('evaluated',c['name'],k,len(out[k]),flush=True)
    return dict(contract=c,out=out,logs=[],sha=None)
@app.function(image=image,**dict(m.opts,gpu='A100-80GB',max_containers=6,timeout=2700))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    assert digest('/stream225.json')==c['data']
    ds=json.loads(Path('/stream225.json').read_bytes())
    folder=ROOT/c['name']
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/'result.json'
    if path.exists():
        result=json.loads(path.read_bytes())
        assert result['contract']==c
        return result
    ref=origin(c)
    par=c['parent']
    if c['mode']=='full':obj=full(a.b.load(ref['origin']['origin']['recipe']),c,ds,151645)
    else:obj=work(a.b.load(ref['origin']['origin']['recipe']),c,ds,prev.ROOT/ref['origin']['name']/'step576.pt',ROOT.parent/par['app']/par['name']/'resume.pt',folder,s.base.artifacts.commit)
    obj['seconds']=time.monotonic()-start
    path.write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    print('finished',c['name'],obj['seconds'],flush=True)
    return obj
