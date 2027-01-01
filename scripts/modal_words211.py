"""One wide neural bank. Controlled sequence, persistence and selection pilots."""
from scripts import modal_invariance201 as par
from architectures.taal.qwen import memory_shapes as ms
from jaxtyping import Bool, Float, Int
from scripts.modal_invariance201 import diag,first,prev,a,s,h,m,torch,json,time,digest,Path,modal,F
from unittest.mock import patch
import random,math
NAME='taal-211-words'
ROOT=par.ROOT.parent/NAME
T=par.T.parent/'211_words'
app=modal.App(NAME,include_source=False)
from scripts import modal_joint206 as base
from scripts import modal_ruler209 as old
image=old.image.add_local_file(T/'words.json','/words211.json')

def origin(c):
    while 'ref' not in c:c=c['parent']
    return c['ref']

def check(c):
    assert c['source']==digest(__file__) and c['app']==NAME
    assert c['name'].replace('-','').isalnum() and c['steps']==1296
    assert c['arm'] in ['A','B','C','D','E','F2']
    if c['arm'] in ('A','C'):
        base.check(c['parent'])
        assert c['parent']['name']=='wide-joint-binary'
    elif c['arm'] in ('B','D'):
        old.check(c['parent'])
        assert c['parent']['name']=='f-qwen-qv-a'
    else:
        assert c['parent']['arm'] in list('ABCD')
        check(c['parent'])

def attach(model,dev):
    mods=torch.nn.ModuleList()
    handles=[]
    for block in model.model.layers:
        for proj in [block.self_attn.q_proj,block.self_attn.v_proj]:
            adapter=torch.nn.Sequential(torch.nn.Linear(proj.in_features,8,bias=False),torch.nn.Linear(8,proj.out_features,bias=False)).to(dev)
            torch.nn.init.zeros_(adapter[1].weight)
            mods.append(adapter)
            def hook(layer,args,out,adapter=adapter):
                return out+adapter(args[0].float()).to(out.dtype)
            handles.append(proj.register_forward_hook(hook))
    return mods,handles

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
    if len(mem)==28:assert offset==c['offset']
    del state
    params=[t for group in opt.param_groups for t in group['params']]
    assert not any(t.requires_grad for t in model.parameters())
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
            return out
        with patch.object(a,'recall',recall):
            z: ms.Logits = a.logits(model,mem,r,(None,banks,None),q,prior,size)
        x: Float[torch.Tensor, "R S_logits H*d_m"] = torch.stack(parts).mean(0)
        rep: Float[torch.Tensor, "R S_logits D_model"] = F.normalize(F.linear(x,head),dim=-1)
        aux: ms.Logits = 32*(rep@vocab.T)
        scores: ms.Logits = z+aux
        scores[:,0]=aux[:,0]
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
    curriculum=c['arm'] in ('E','F2')
    stage=1
    probe=[x for k,rows in ds['dev'].items() if not k.startswith('swap') and k.split('-')[1]!='4' for x in rows[:2]]
    @torch.no_grad()
    def evaluate(data):
        nonlocal n
        records=[]
        for off in range(len(data)):
            bs=data[off:off+1]
            n=len(bs[0]['rows'])
            w,k,_,_=write(bs)
            scores,aux,rep,y,mask,_,x=read(bs,w,k)
            forced: Int[torch.Tensor, "R S_logits"] = scores.argmax(-1)
            pred=y[:,:0]
            for _ in range(9):
                step: Int[torch.Tensor, "R"] = read(bs,w,k,pred)[0][:,-1].argmax(-1)
                pred=torch.cat([pred,step[:,None]],1)
                if (pred==eos).any(1).all():break
            for u,v,f,ok in zip(y.tolist(),pred.tolist(),forced.tolist(),mask.tolist()):
                length=sum(ok)
                records.append([u[:length],v[:v.index(eos)+1] if eos in v else v,f[:length]])
        n=1
        return records
    logs=[]
    checks={}
    path=p/'resume.pt'
    if path.exists():
        obj=torch.load(path,map_location='cpu',weights_only=True)
        assert obj['contract']==c
        with torch.no_grad():
            head.copy_(obj['head'])
            for key,t in changed.items():t.copy_(obj['changed'][key])
        ad.load_state_dict(obj['adapter'])
        extra.load_state_dict(obj['extra'])
        opt.load_state_dict(obj['opt'])
        logs,checks,stage=obj['logs'],obj['checks'],obj['stage']
        del obj
    def snapshot():
        torch.save(dict(stage=stage,contract=c,head=head.detach(),adapter=ad.state_dict(),extra=extra.state_dict(),changed={k:t.detach() for k,t in changed.items()},opt=opt.state_dict(),logs=logs,checks=checks),p/'temp.pt')
        (p/'temp.pt').replace(path)
        commit()
    rates={k:g['lr'] for k,g in zip(groups,opt.param_groups)}
    counts={k:sum(t.numel() for t in g['params']) for k,g in zip(groups,opt.param_groups)}
    print('start',c['name'],offset,rates,counts,flush=True)
    if not checks:checks['0']=evaluate(probe[:1])
    for i in range(len(logs),c['steps']):
        opt.zero_grad(set_to_none=True)
        typ=str(stage) if curriculum else ('single' if c['arm'] in ('A','B') else 'mix')
        b=ds[typ][i]
        original=b['rows']
        mrows=len(original)
        rows=original
        if c['arm']=='F2':
            negatives=original[::-1] if mrows==2 else ds[typ][(i+1)%len(ds[typ])]['rows']
            rows=original+[dict(q=row['q'],y=neg['y']) for row,neg in zip(original,negatives)]
        bs=[dict(b,rows=rows)]
        n=len(rows)
        banks,keys,_,_=write(bs)
        scores,aux,rep,y,mask,halt,x=read(bs,banks,keys)
        valid=mask&(y!=eos)
        penalty=0.
        if n>mrows:
            tokenloss=F.cross_entropy(scores.transpose(1,2),y,reduction='none')
            costs=(tokenloss*valid).sum(1)/valid.sum(1)
            rival=costs[mrows:].flip(0)
            penalty=.25*F.softplus(1+costs[:mrows]-rival).mean()
        scores,y,mask,halt,valid=[v[:mrows] for v in (scores,y,mask,halt,valid)]
        bce: Float[torch.Tensor, ""] = F.binary_cross_entropy_with_logits(halt[mask],(y[mask]==eos).float())
        ce: Float[torch.Tensor, ""] = F.cross_entropy(scores[valid],y[valid])
        loss=ce+bce+penalty
        loss.backward()
        detail={}
        if i%36==0 or i==1:
            for name,g in zip(groups,opt.param_groups):
                detail[name]=torch.stack([v.grad.norm() for v in g['params'] if v.grad is not None]).norm().item()
                assert detail[name]>0 or i!=1,(name,detail)
        norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        hits: Bool[torch.Tensor, "N_valid"] = (scores[valid].argmax(-1)==y[valid])
        logs.append([ce.item(),bce.item(),norm.item(),hits.sum().item(),hits.numel(),bool(hits.all() and ((halt[mask]>0)==(y[mask]==eos)).all()),detail,b['count'],float(penalty.detach()) if n>mrows else 0.])
        if i in (0,1) or (i+1)%72==0:print('update',c['name'],i+1,logs[-1],flush=True)
        if (i+1)%216==0 or i+1==c['steps']:
            checks[str(i+1)]=evaluate(probe)
            print('check',c['name'],i+1,sum(u==v for u,v,f in checks[str(i+1)]),flush=True)
            if curriculum:
                gate=evaluate(ds['gate'][str(stage)])
                block=min(stage,2)
                complete=sum(all(u==v for u,v,f in gate[j:j+block]) for j in range(0,len(gate),block))
                checks['gate'+str(i+1)]=[stage,complete,gate]
                print('gate',c['arm'],i+1,stage,complete,flush=True)
                if complete>=10:stage=min(stage*2,4)
            snapshot()
    assert int(opt.state[head]['step'])==offset+len(logs)
    if logs:
        assert torch.equal(torch.load(path,map_location='cpu',weights_only=True)['head'],head.detach().cpu())
    out={}
    for key,rows in {**ds['dev'],**{'final-'+k:v for k,v in ds['final'].items()}}.items():
        out[key]=evaluate(rows)
        print('eval',c['name'],key,sum(u==v for u,v,f in out[key]),len(rows),flush=True)
    for hook in handles:hook.remove()
    assert digest(ck)==ref['sha'] and digest(pilot)==c['pilot']
    return dict(contract=c,logs=logs,checks=checks,offset=offset,out=out,sha=digest(path) if logs else c['pilot'],rates=rates,counts=counts)
@app.function(image=image,**dict(m.opts,gpu="A100",max_containers=4,timeout=6300))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    assert digest('/words211.json')==c['data']
    ds=json.loads(Path('/words211.json').read_bytes())
    ref=origin(c)
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=True)
    if (p/'result.json').exists():
        result=json.loads((p/'result.json').read_bytes())
        assert result['contract']==c
        return result
    root=base.ROOT if c['arm'] in ['A','C'] else old.ROOT if c['arm'] in ['B','D'] else ROOT
    obj=work(a.b.load(ref['origin']['origin']['recipe']),c,ds,prev.ROOT/ref['origin']['name']/'step576.pt',root/c['parent']['name']/'resume.pt',p,s.base.artifacts.commit)
    obj['seconds']=time.monotonic()-start
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
