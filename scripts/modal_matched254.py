"""Matched F continuation. Work derived from study 218 with 144-update probes."""
from architectures.taal.qwen import memory_shapes as ms
from jaxtyping import Bool, Float, Int
from scripts.modal_binding218 import first,prev,a,s,h,m,torch,json,time,digest,Path,modal,F,diag,origin,attach,extra_loss,patch
from scripts import modal_write253 as u,modal_binding218 as fit
D=u.D.parent/'254_matched'
ROOT=fit.ROOT.parent/'taal-254-matched-rewrites'
app=modal.App(ROOT.name,include_source=False)
image=u.image.add_local_file(D/'stream.json','/stream254.json')
def select(ds,i,stage,arm):
    b=ds['train'][i]
    ctx=b['ctx'].copy()
    for options in b['parts']:
        j,x=options[int(arm[-1])-1]
        ctx[j:j+len(x)]=x
    return dict(ctx=ctx,rows=b['rows'],count=len(b['rows']))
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
    stage=1
    probe=ds['probe']
    @torch.no_grad()
    def evaluate(data,mode="native"):
        # Encode once, ask independent questions of different lengths using exactly those banks.
        nonlocal n,route_test
        assert mode in ('native','qwen_scores','vocab_scores','neutral_kv')
        route_test=mode
        records=[]
        n=1
        for b in data:
            w,k,_,_=write([b])
            for row in b['rows']:
                bs=[dict(rows=[row])]
                scores,aux,rep,y,mask,halt,x=read(bs,w,k)
                assert torch.isfinite(scores).all() and torch.isfinite(halt).all()
                forced: Int[torch.Tensor, "R S_logits"] = scores.argmax(-1)
                scores[:,:,eos]=-1e5
                content: Int[torch.Tensor, "R S_logits"] = scores.argmax(-1)
                pred: Int[torch.Tensor, "R S_prefix"] = y[:,:0]
                for _ in range(9):
                    step: Float[torch.Tensor, "R vocab_size"] = read(bs,w,k,pred)[0][:,-1]
                    assert torch.isfinite(step).all()
                    pred=torch.cat([pred,step.argmax(-1)[:,None]],1)
                    if pred[0,-1].item()==eos:break
                records.append([y[0].tolist(),pred[0].tolist(),forced[0].tolist(),content[0,:-1].tolist()])
        route_test='native'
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
    def snapshot(step):
        torch.save(dict(stage=stage,contract=c,head=head.detach(),adapter=ad.state_dict(),extra=extra.state_dict(),changed={k:t.detach() for k,t in changed.items()},opt=opt.state_dict(),logs=logs,checks=checks),p/'temp.pt')
        (p/'temp.pt').replace(path)
        if step==432:
            import shutil
            dest=p/('step'+str(step)+'.pt')
            shutil.copyfile(path,dest)
        commit()
    rates={k:g['lr'] for k,g in zip(groups,opt.param_groups)}
    counts={k:sum(t.numel() for t in g['params']) for k,g in zip(groups,opt.param_groups)}
    print('start',c['name'],offset,rates,counts,flush=True)
    if len(mem)==28:
        assert sum(counts.values())==57837913
        assert rates=={'head':0.00015,'adapter':0.0003,'stop':0.005,'memory-lora':3e-05,'memory-core':3e-05,'qwen-lora':3e-05}
    def panel(label):
        result={}
        for key,rows in ds['final'].items():
            result[key]=evaluate(rows)
            print('eval',label,key,sum(z[0]==z[1] for z in result[key]),len(result[key]),flush=True)
        return result
    if not checks:
        checks['0']=evaluate(probe)
    for i in range(len(logs),c['steps']):
        opt.zero_grad(set_to_none=True)
        b=select(ds,i,stage,c['arm'])
        rows=b['rows']
        mrows=len(rows)
        bs=[dict(b,rows=rows)]
        n=len(rows)
        banks,keys,_,_=write(bs)
        scores,aux,rep,y,mask,halt,x=read(bs,banks,keys)
        valid=mask&(y!=eos)
        bce: Float[torch.Tensor, ""] = F.binary_cross_entropy_with_logits(halt[mask],(y[mask]==eos).float())
        ce: Float[torch.Tensor, ""] = F.cross_entropy(scores[valid],y[valid])
        auxloss=ce.new_zeros(())
        # Hardest continue position of each answer vs its true end.
        end=halt[mask&(y==eos)]
        neg: Float[torch.Tensor, "R"] = halt.masked_fill(~valid,-torch.inf).max(1).values
        auxloss: Float[torch.Tensor, ""] = .5*(F.softplus(1-end)+F.softplus(1+neg)).mean()
        additional=extra_loss(c['arm'],b,scores,aux,y,valid)
        loss=ce+bce+auxloss+additional
        loss.backward()
        detail={}
        if i%36==0 or i==1:
            for name,g in zip(groups,opt.param_groups):
                detail[name]=torch.stack([v.grad.norm() for v in g['params'] if v.grad is not None]).norm().item()
                assert detail[name]>0 or i!=1,(name,detail)
        norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        if i<2:assert int(opt.state[head]['step'])==offset+i+1
        hits: Bool[torch.Tensor, "N_valid"] = (scores[valid].argmax(-1)==y[valid])
        logs.append([ce.item(),bce.item(),norm.item(),hits.sum().item(),hits.numel(),bool(hits.all() and ((halt[mask]>0)==(y[mask]==eos)).all()),detail,b['count'],len(b['ctx']),auxloss.item(),additional.item()])
        if i in (0,1) or (i+1)%72==0:print('update',c['name'],i+1,logs[-1],flush=True)
        if (i+1)%144==0 or i+1==c['steps']:
            checks[str(i+1)]=evaluate(probe)
            assert int(opt.state[head]['step'])==offset+i+1
            print('probe',c['arm'],i+1,sum(z[0]==z[1] for z in checks[str(i+1)]),flush=True)
            if i+1==432:
                checks['middle']={tag:evaluate(bs) for tag,bs in ds['final'].items() if tag.startswith('dev-')}
            snapshot(i+1)
    assert int(opt.state[head]['step'])==offset+len(logs)
    if logs:
        assert torch.equal(torch.load(path,map_location='cpu',weights_only=True)['head'],head.detach().cpu())
    out=panel('after')
    checks['all']=evaluate(ds['diag']['all'])
    assert int(opt.state[head]['step'])==offset+c['steps']
    assert all(torch.isfinite(u).all() for u in params)
    print('finished',c['name'],offset+c['steps'],flush=True)
    for hook in handles:hook.remove()
    assert digest(ck)==ref['sha'] and digest(pilot)==c['pilot']
    return dict(contract=c,logs=logs,checks=checks,offset=offset,out=out,sha=digest(path) if logs else c['pilot'],rates=rates,counts=counts)

def sources():
    return dict(u.sources(),training=digest(fit.__file__),matched=digest(__file__))
def inputs(c):
    assert c['sources']==sources() and digest('/stream254.json')==c['data']
    s.base.artifacts.reload()
    ref=origin(c)
    par=c['parent']
    ck=prev.ROOT/ref['origin']['name']/'step576.pt'
    src=ROOT.parent/par['app']/par['name']/'resume.pt'
    assert digest(ck)==ref['sha'] and digest(src)==c['pilot']=='f25f02e3e8252817cadcca4068077cc410a5b9d59c811cc5f7d5a9752aca6394'
    return u.load('/stream254.json'),ck,src,ref['origin']['origin']['recipe']
def save(folder,obj,start):
    obj['seconds']=time.monotonic()-start
    path=folder/'result.json'
    with path.open('x') as f:json.dump(obj,f,allow_nan=False)
    s.base.artifacts.commit()
    return obj
@app.function(image=image,**dict(m.opts,gpu='A100-40GB',max_containers=3,timeout=2330,retries=0))
def train(c):
    start=time.monotonic()
    ds,ck,src,recipe=inputs(c)
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    obj=work(a.b.load(recipe),c,ds,ck,src,p,s.base.artifacts.commit)
    assert len(obj['logs'])==864 and len(obj['out'])==6
    return save(p,obj,start)
def launch(fn,jobs,tag):
    with (D/(tag+'.intent')).open('x') as f:f.write(json.dumps(jobs))
    calls=[]
    for c in jobs:
        call=fn.spawn(c)
        print(c['name'],call.object_id,flush=True)
        (D/(c['name']+'.call')).write_text(call.object_id)
        calls.append((call,c))
    for call,c in calls:
        obj=call.get(timeout=2600)
        raw=b''.join(s.base.artifacts.read_file('output/'+ROOT.name+'/'+c['name']+'/result.json'))
        assert json.loads(raw)==obj and obj['contract']==c
        f=D/(c['name']+'.json')
        f.write_bytes(raw)
        print('verified',c['name'],digest(f),obj['seconds'],flush=True)
@app.local_entrypoint()
def main():
    jobs=u.load(D/'jobs.json')
    assert digest(D/'jobs.json')==(D/'tested').read_text()
    assert all(c['sources']==sources() and c['data']==digest(D/'stream.json') for c in jobs)
    launch(train,jobs,'training')
