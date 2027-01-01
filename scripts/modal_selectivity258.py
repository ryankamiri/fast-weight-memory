"""Study 258. Frozen temperature, read/write isolation and rank controls."""
from functools import lru_cache
import hashlib
from scripts import modal_conam256 as native
from architectures.taal.qwen import memory_shapes as ms
from jaxtyping import Bool, Float, Int
from scripts.modal_conam256 import first,prev,a,s,h,m,torch,json,time,digest,Path,modal,F,diag,attach,origin,patch

NAME='conam-258-token-selectivity'
ROOT=native.ROOT.parent/NAME
T=native.T.parent/'258_selectivity'
app=modal.App(NAME,include_source=False)
image=native.image.add_local_file(T/'batch.json','/batch258.json').add_local_file(
    T/'control.json','/control258.json').add_local_file(native.T.parent/'146_qwen3/tokenizer.json','/tok258.json')
GROUPS={
 'A':[(f'both{x}',str(x),str(x)) for x in (10,0,1,2,5,20,50)]+[('argmax','top1','top1')],
 'B':[('write0','0','10'),('write1','1','10'),('read0','10','0'),('read1','10','1')],
 'C':[(x,x,x) for x in ['shuffle','reverse','top2','top4','top8']]}
NAMES={'A':'Temperature','B':'WriteRead','C':'TokenIdentity'}
SEED=2581901

@lru_cache(maxsize=20)
def permutations(seed, length) -> Int[torch.Tensor, "S w"]:
    # Forward ordering makes the random assignments independent of future tokens.
    import random
    rnd=random.Random(seed)
    table=[]
    for t in range(length):
        start=12-min(12,t)
        p=list(range(start,12))
        rnd.shuffle(p)
        table.append(list(range(start))+p)
    return torch.tensor(table,dtype=torch.long)

def weights_for(scores: Float[torch.Tensor, "B S"], kind, seed) -> Float[torch.Tensor, "B S w"]:
    windows: Float[torch.Tensor, "B S w"] = F.pad(scores,(12,0),value=-100.).unfold(1,12,1)[:,:-1]
    pad: Bool[torch.Tensor, "1 S w"] = (
        torch.arange(12, device=scores.device)[None, None, :]
        + torch.arange(scores.shape[1], device=scores.device)[None, :, None]
        < 12
    )
    weights: Float[torch.Tensor, "B S w"] = windows.softmax(-1).masked_fill(pad,0.)
    if kind=='shuffle':
        perm: Int[torch.Tensor, "S w"] = permutations(seed,scores.shape[1]).to(scores.device)
        return weights.gather(-1,perm[None].expand_as(weights))
    if kind=='reverse' or kind.startswith('top'):
        order: Int[torch.Tensor, "B S w"] = windows.masked_fill(pad, -torch.inf).argsort(
            dim=-1, descending=True, stable=True
        )
        ranks: Int[torch.Tensor, "B S w"] = order.argsort(dim=-1)
        if kind=='reverse':
            valid: Int[torch.Tensor, "1 S 1"] = (~pad).sum(-1,keepdim=True)
            idx: Int[torch.Tensor, "B S w"] = order.gather(-1,(valid-1-ranks).clamp(min=0))
            return weights.gather(-1,idx).masked_fill(pad,0.)
        keep: Float[torch.Tensor, "B S w"] = weights.masked_fill(ranks>=int(kind[3:]),0.)
        return keep/keep.sum(-1,keepdim=True).clamp_min(1e-20)
    return weights

def local(
    ad, tokens: Int[torch.Tensor, "B S"], vocab: Float[torch.Tensor, "vocab_size D_model"], kind, seed
) -> tuple[Float[torch.Tensor, "B 1 S d_m"], Float[torch.Tensor, "S w"]]:
    raw: Float[torch.Tensor, "B S d_m"] = ad.code[tokens]
    scale=int(kind) if kind.isdigit() else 10
    scores: Float[torch.Tensor, "B S"] = ad.where(vocab[tokens]).squeeze(-1)*scale
    weights: Float[torch.Tensor, "B S w"] = weights_for(scores,kind,seed)
    pool: Float[torch.Tensor, "B S d_m"] = (
        F.pad(raw, (0, 0, 12, 0)).unfold(1, 12, 1)[:, :-1] * weights.unsqueeze(2)
    ).sum(-1)
    return F.normalize(pool@ad.proj,dim=-1)[:,None],weights[0]

def describe(weights: Float[torch.Tensor, "*positions w"]):
    return dict(entropy=float(torch.special.entr(weights.float()).sum(-1).mean()),
                peak=float(weights.max(-1).values.mean()))

def work(model,c,ds,ck,pilot,p,commit):

    ref=origin(c)
    assert not c['steps']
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
    alpha=0.15
    mode="delta"
    route_test="native"
    n=1
    info={}
    rates=[]
    trace=[]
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

        loc,write_weights=local(ad,ids,vocab,write_kind,SEED+index)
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
            k=F.normalize(k+alpha*loc[:,:,r['chunk']*i:r['chunk']*(i+1)],dim=-1)

            if not i:
                u,t=w
                w=(torch.cat([u,u.roll(1,-2)],-1),F.normalize(torch.cat([t,t.roll(1,-1)],-2),dim=-2))
            return gated(w,mu,k,v@ad.value,eta,beta)
        with patch.object(s.bank.m,'step',step):
            _,banks,cache=a.encode(model,mem,r,ids)
        assert count==len(mem)*((ids.size(1)+r['chunk']-1)//r['chunk']) and cache is None
        return banks,write_weights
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
        addr: Float[torch.Tensor, "R 1 S d_m"]
        addr: Float[torch.Tensor, "R 1 S d_m"]
        read_weights: Float[torch.Tensor, "S w"]
        addr,read_weights=local(ad,torch.cat([q,prior],1),vocab,read_kind,SEED+10000+8*index+query_id)
        if size==1:
            query_trace.append(read_weights[-1].tolist())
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
            z: ms.HeadRead = F.normalize(l.address(raw+l.lora[0](u),0)+alpha*addr,dim=-1)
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
            signal: ms.HeadRead = val if mode=='updated' else val-a.read(z,init)
            delta: ms.HeadRead = signal if mode=='raw' else F.rms_norm(signal,(d,),eps=1e-12)
            if size==1:
                trace.append(torch.stack([t[:,:,-1].square().mean().sqrt() for t in (signal,delta)]))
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
    def gen(w,row):
        prior: Int[torch.Tensor, "1 S_prefix"] = torch.empty((1,0),device=dev,dtype=torch.long)
        trace.clear()
        query_trace.clear()
        for j in range(cap):
            logits,_,_,_,_,halt,_=read([dict(rows=[dict(q=row['q'],y=[eos])])],w,[],prior)
            assert torch.isfinite(logits).all() and torch.isfinite(halt).all()
            if j==0:
                assert len(trace)==len(mem)
                norms=torch.stack(trace).tolist()
                first_halt=halt[0,-1].item()
            prior=torch.cat([prior,logits[:,-1].argmax(-1,keepdim=True)],1)
            if int(prior[0,-1])==eos:break
        assert len(query_trace)==1
        return dict(ids=prior[0].tolist(),rms=norms,first_halt=first_halt,read_weights=query_trace[0])
    query_trace=[]
    with torch.no_grad():
        for index,b in enumerate(ds[c['bench']]):
            result={}
            previous=None
            for label,write_kind,read_kind in GROUPS[c['group']]:
                if write_kind!=previous:
                    banks,weights=write([b])
                    previous=write_kind
                    versions=[[t._version for t in pair] for pair in banks]
                    stats=describe(weights[12:]) if c['bench']=='B' else {}
                answers=[]
                for query_id,row in enumerate(b['rows']):
                    pred=gen(banks,row)
                    if c['bench']=='R':
                        value=row['y'][:-1]
                        starts=[j for j,tok in enumerate(b['ctx']) if tok==value[0] and b['ctx'][j:j+len(value)]==value]
                        assert len(starts)==1
                        pred.update(value_start=starts[0],write_weights=weights[starts[0]].tolist())
                    else:
                        pred.update(write_summary=stats)
                    answers.append(pred)
                assert versions==[[t._version for t in pair] for pair in banks]
                result[label]=answers
            out.append(result)
            if index<2 or (index+1)%4==0 or index+1==len(ds[c['bench']]):
                print('evaluated',c['name'],index+1,'/',len(ds[c['bench']]),'passages',len(result),'conditions',flush=True)
    assert int(opt.state[head]['step'])==offset and digest(pilot)==c['pilot'] and digest(ck)==ref['sha']
    for hook in handles:hook.remove()
    return dict(contract=c,out=out,sha=c['pilot'],device=torch.cuda.get_device_name() if dev.type=='cuda' else 'cpu')

def check(c):
    native.original.check(dict(c,source=digest(native.original.__file__),app=native.original.NAME))
    assert c['source']==digest(__file__) and c['app']==NAME and c['bench'] in ('B','R')
    assert c['offset']=={'R':17408,'B':2736}[c['bench']] and c['fresh']==(c['bench']=='B') and c['steps']==0
    assert c['conditions']==[list(item) for item in GROUPS[c['group']]]
    assert c['alpha']==0.15 and c['modes']==['delta'] and c['seed_shuffle']==SEED
    assert c['data']==digest('/stream256.json' if Path('/stream256.json').exists() else native.T/'panels.json')
    assert c['origin_source']==digest(native.__file__)
    assert c['analysis_sha']==digest(Path(__file__).with_name('selectivity258_analysis.py'))

@app.function(image=image,**dict(m.opts,gpu='A100',max_containers=6,timeout=960,scaledown_window=5))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    ds=json.loads(Path('/stream256.json').read_bytes())
    folder=ROOT/c['name']
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/'result.json'
    if path.exists():
        result=json.loads(path.read_bytes())
        assert result['contract']==c
        return result['seconds']
    ref=origin(c)
    par=c['parent']
    print('loading',c['name'],c['offset'],torch.cuda.get_device_name(),flush=True)
    obj=work(a.b.load(ref['origin']['origin']['recipe']),c,ds,prev.ROOT/ref['origin']['name']/'step576.pt',ROOT.parent/par['app']/par['name']/'resume.pt',folder,s.base.artifacts.commit)
    obj['seconds']=time.monotonic()-start
    path.write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    print('finished',c['name'],obj['seconds'],flush=True)
    return obj['seconds']

@app.function(image=image,cpu=1,memory=4096,volumes=m.opts['volumes'],timeout=1450,retries=0,scaledown_window=5)
def coordinate():
    """One remote CPU owner for submission, receipts and postflight reasoning."""
    from scripts.selectivity258_analysis import analyze
    vol=s.base.artifacts
    vol.reload()
    ROOT.mkdir(exist_ok=True,parents=True)
    plan=Path('/batch258.json')
    jobs=json.loads(plan.read_bytes())
    assert len(jobs)==len({(j['bench'],j['group']) for j in jobs})==len({j['name'] for j in jobs})==6
    for j in jobs:
        check(j)
        assert digest('/control258.json')==j['control_sha'] and digest('/tok258.json')==j['tokenizer_sha']
    if (ROOT/'STATUS.json').exists():
        raise RuntimeError('Existing study receipts, no automatic duplicate submission')
    status=dict(batch=digest(plan),state='submitting',calls={},failures={},completed={})
    def record():
        (ROOT/'STATUS.json').write_text(json.dumps(status,indent=2))
        vol.commit()
    record()
    calls={}
    for j in jobs:
        name=j['name']
        try:
            calls[name]=run.spawn(j)
            status['calls'][name]=calls[name].object_id
            print('submitted',name,calls[name].object_id,flush=True)
        except Exception as exc:
            status['failures'][name]=str(exc)[:500]
    status['state']='evaluating'
    record()
    for name,call in calls.items():
        try:
            status['completed'][name]=call.get(timeout=1160)
        except Exception as exc:
            status['failures'][name]=str(exc)[:500]
            print('failure',name,repr(exc)[:450],flush=True)
        record()
    vol.reload()
    try:
        assert len(status['completed'])==6 and not status['failures'],status['failures']
        status['state']='scoring'
        record()
        status['artifacts']=analyze(ROOT,jobs,Path('/stream256.json'),Path('/control258.json'),Path('/tok258.json'))
        status['state']='complete'
    except Exception as e:
        status['state']='audit_failed'
        status['error']=repr(e)[:800]
        record()
        raise
    record()
    print('verified',len(jobs),'jobs',status['state'],flush=True)
    return status['state']
