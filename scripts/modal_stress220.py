"""Factorial filler stress and adapted readout controls from a shared checkpoint."""
from scripts import modal_invariance201 as par
from architectures.taal.qwen import memory_shapes as ms
from jaxtyping import Bool, Float, Int
from scripts.modal_invariance201 import diag,first,prev,a,s,h,m,torch,json,time,digest,Path,modal,F
from unittest.mock import patch
import random,math
NAME='taal-220-binding-stress'
ROOT=par.ROOT.parent/NAME
T=par.T.parent/'220_stress'
app=modal.App(NAME,include_source=False)
from scripts import modal_joint206 as base
from scripts import modal_ruler209 as old
from scripts import modal_words211 as parent
from scripts import modal_replay212 as replay
image=parent.image.add_local_file(T/'stream.json','/stream220.json')

extra_path=T.parent/'223_confirmation/dev4.json'
image=image.add_local_file(extra_path,'/dev4.json')
def add_long(ds,path):
    assert digest(path)=='1ccc07f76ca88cc1261e2a6025134f8a4b3d0054a5fdff0dae5d166673e00b3d'
    extra=json.loads(Path(path).read_bytes())
    long={'long-'+k:v for k,v in extra.items()}
    assert not set(ds['final']).intersection(long)
    ds['final'].update(long)
    return ds

def origin(c):
    while 'ref' not in c:c=c['parent']
    return c['ref']

def check(c):
    assert c['source']==digest(__file__) and c['app']==NAME
    from scripts import modal_diversity216,modal_nouns217,modal_binding218,modal_controls219
    prev=c['parent']
    assert c['steps']==648 and c['name']==choices[c['arm']]
    assert digest(modal_controls219.__file__)==c['control_source']
    if c['arm'].startswith('copy'):
        modal_controls219.check(prev)
        assert prev['steps']==864 and prev['name']=='ordered-copy'
    else:
        ref={k.NAME:k for k in [modal_diversity216,modal_nouns217,modal_binding218]}[prev['app']]
        ref.check(prev)
        assert c['offset']==prev['offset']+prev['steps']
        assert c['offset'] in (13304,15032,14168,15896)

choices={'essay':'f-essay','mixed':'f-mixed','qwen':'f-kv-without-vocab','direct':'f-vocab-without-kv','copy-essay':'copy-essay','copy-mixed':'copy-mixed'}

def select(ds,i,stage,arm):
    b=ds['train'][i]
    use_repeat=b['noise'] and arm in ('mixed','copy-mixed')
    ctx=b['background' if use_repeat else 'ctx'].copy()
    v=b['options']['all']
    for pos,part in zip(b['pos'],v['parts'],strict=True):
        ctx[pos:pos+len(part)]=part
    return dict(ctx=ctx,rows=v['rows'],count=len(b['pos']),negative=b['negative'])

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
    assert offset==c['offset']
    if len(mem)==28:
        assert [int(st['step']) for st in opt.state.values()]==[int(st['step']) for st in state['opt']['state'].values()]
        assert all('exp_avg' in st and 'exp_avg_sq' in st for st in opt.state.values())
        print('AdamW restored',offset,len(opt.state),flush=True)
    del state
    params=[t for group in opt.param_groups for t in group['params']]
    assert not any(t.requires_grad for t in model.parameters())
    assert r['path']=='neural' and not r['width'] and r['chunk']==512 and r['inject']=='kv'
    route_test='native'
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
            if c['arm']=='direct':
                return torch.zeros_like(out)
            return out
        with patch.object(a,'recall',recall):
            cfg=dict(r,inject='direct') if c['arm']=='direct' else r
            z: ms.Logits = a.logits(model,mem,cfg,(None,banks,None),q,prior,size)
        x: Float[torch.Tensor, "R S_logits H*d_m"] = torch.stack(parts).mean(0)
        rep: Float[torch.Tensor, "R S_logits D_model"] = F.normalize(F.linear(x,head),dim=-1)
        aux: ms.Logits = 32*(rep@vocab.T)
        scores: ms.Logits = z+aux
        scores[:,0]=aux[:,0]
        # Zero contribution keeps the inactive head's optimizer counter aligned.
        if c['arm']=='qwen':scores=z+aux*0.
        if c['arm']=='direct':scores=aux.clone()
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
                pred=y[:,:0]
                for _ in range(9):
                    step=read(bs,w,k,pred)[0][:,-1]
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
        if step==324:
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
        additional=ce.new_zeros(())
        loss=ce+bce+auxloss+additional
        loss.backward()
        detail={}
        if i%36==0 or i==1:
            for name,g in zip(groups,opt.param_groups):
                detail[name]=torch.stack([v.grad.norm() for v in g['params'] if v.grad is not None]).norm().item()
                assert detail[name]>0 or i!=1 or (c['arm']=='qwen' and name=='head'),(name,detail)
        norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        if i<2:assert int(opt.state[head]['step'])==offset+i+1
        hits: Bool[torch.Tensor, "N_valid"] = (scores[valid].argmax(-1)==y[valid])
        logs.append([ce.item(),bce.item(),norm.item(),hits.sum().item(),hits.numel(),bool(hits.all() and ((halt[mask]>0)==(y[mask]==eos)).all()),detail,b['count'],len(b['ctx']),auxloss.item(),additional.item()])
        if i in (0,1) or (i+1)%72==0:print('update',c['name'],i+1,logs[-1],flush=True)
        if (i+1)%162==0 or i+1==c['steps']:
            checks[str(i+1)]=evaluate(probe)
            assert int(opt.state[head]['step'])==offset+i+1
            print('probe',c['arm'],i+1,sum(z[0]==z[1] for z in checks[str(i+1)]),flush=True)
            snapshot(i+1)
    assert int(opt.state[head]['step'])==offset+len(logs)
    if logs:
        assert torch.equal(torch.load(path,map_location='cpu',weights_only=True)['head'],head.detach().cpu())
    opt.zero_grad(set_to_none=True)
    opt.state[head]['step']=opt.state[head]['step'].clone()
    last_counter=opt.state[head]['step']
    opt.state.clear()
    scores=aux=rep=x=y=loss=ce=bce=banks=halt=neg=end=auxloss=None
    import gc
    gc.collect()
    profile=[]
    out=panel('after')
    checks['all']=evaluate(ds['diag']['all'])
    checks['cross']={key:evaluate(batch) for key,batch in ds['cross'].items()}
    # Fixed five decode steps. Measure actual bank payload and generation on fresh independent reads.
    from scripts.modal_controls219 import now,size
    with torch.no_grad():
        for key,batch in ds['final'].items():
            if not key.startswith('dev-multikey'):continue
            for b in batch[:7]:
                if dev.type=='cuda':torch.cuda.reset_peak_memory_stats()
                start=now(dev)
                w,k,_,_=write([b])
                after=now(dev)
                nb=size(w)
                pred=h.tensor(model,[[]])
                for j in range(5):
                    logits=read([b],w,k,pred)[0][:,-1]
                    token=logits.argmax(-1)
                    pred=torch.cat([pred,token[:,None]],1)
                    if j==0:one=now(dev)
                end=now(dev)
                profile.append(dict(key=key,tokens=len(b['ctx']),mb=nb/1e6,first=one-start,prefill=after-start,decode=(end-one)/4,
                                    peak=torch.cuda.max_memory_allocated()/1e6 if dev.type=='cuda' else 0))
                del w,logits
    checks['profile']=profile
    assert int(last_counter)==offset+c['steps']
    assert all(torch.isfinite(u).all() for u in params)
    print('finished',c['name'],offset+c['steps'],flush=True)
    for hook in handles:hook.remove()
    assert digest(ck)==ref['sha'] and digest(pilot)==c['pilot']
    return dict(contract=c,logs=logs,checks=checks,offset=offset,out=out,sha=digest(path) if logs else c['pilot'],rates=rates,counts=counts)
def copy_work(model,c,ds,folder,commit,ck):
    from scripts import modal_controls219 as ctrl
    r=c['parent']['recipe']
    mem,opt,_=a.setup(model,r)
    assert digest(ck)==c['pilot']
    logs,_=h.restore(ck,c['parent'],mem,opt)
    assert len(logs)==c['parent']['steps']
    print('restored copy',c['name'],len(logs),flush=True)
    import sys
    job=dict(c,recipe=r)
    def get_example(data,i,stage,arm):
        return select(data,i,stage,c['arm'])
    with patch.object(ctrl.fit,'select',get_example):
        logs=ctrl.train(model,job,ds,folder,commit,mem,opt)
    del opt
    out=ctrl.evaluate(model,job,ds,mem)
    cross=ctrl.evaluate(model,job,dict(final=ds['cross']),mem,'cross')
    return dict(contract=c,out=out,cross=cross,logs=logs,sha=digest(folder/f"step{c['steps']}.pt"))

@app.function(image=image,**dict(m.opts,gpu="A100",max_containers=6,timeout=7200))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    assert digest('/stream220.json')==c['data']
    ds=add_long(json.loads(Path('/stream220.json').read_bytes()),'/dev4.json')
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=True)
    if (p/'result.json').exists():
        result=json.loads((p/'result.json').read_bytes())
        assert result['contract']==c
        return result
    root=ROOT.parent/c['parent']['app']
    print('validated data',c['name'],flush=True)
    if c['arm'].startswith('copy'):
        obj=copy_work(a.b.load(c['parent']['recipe']),c,ds,p,s.base.artifacts.commit,root/c['parent']['name']/'step864.pt')
    else:
        ref=origin(c)
        obj=work(a.b.load(ref['origin']['origin']['recipe']),c,ds,prev.ROOT/ref['origin']['name']/'step576.pt',root/c['parent']['name']/'resume.pt',p,s.base.artifacts.commit)
    obj['seconds']=time.monotonic()-start
    assert len(obj['logs'])==c['steps']
    if not c['arm'].startswith('copy'):
        assert (p/'step324.pt').exists() and digest(p/'resume.pt')==obj['sha']
        obj['mid_sha']=digest(p/'step324.pt')
    json.dumps(obj,allow_nan=False)
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
