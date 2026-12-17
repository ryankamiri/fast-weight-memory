"""One wide neural bank. Controlled sequence, persistence and selection pilots."""
from scripts import modal_invariance201 as par
from scripts.modal_invariance201 import diag,first,prev,a,s,h,m,torch,json,time,digest,Path,modal,F
from unittest.mock import patch
import random,math
NAME='taal-209-ruler-adaptation'
ROOT=par.ROOT.parent/NAME
T=par.T.parent/'209_ruler'
app=modal.App(NAME,include_source=False)
from scripts import modal_joint206 as base
image=base.image.add_local_file(T/'data.json','/ruler209.json')

def check(c):
    base.check(c['parent'])
    assert c['parent']['name']=='wide-joint-binary' and c['source']==digest(__file__)
    assert c['app']==NAME and c['name'].replace('-','').isalnum()
    assert c['arm'] in list('ABCDEF') and c['steps']==1296
    assert c['distribution'] in list('ABC')
    if c['arm'] in 'ABC':assert c['arm']==c['distribution']

def render(ds,b,dist,eos):
    ids=ds[b['typ']][b['start']:b['start']+b['n']]
    v=b['v'][:b.get(dist,7)]
    patch_ids=b['pre']+v+b['end']
    ids[b['pos']:b['pos']+len(patch_ids)]=patch_ids
    assert len(ids)==b['n'] and b['pos']%512+len(patch_ids)<=512
    return dict(ctx=ids,rows=[dict(q=b['q'],y=v+[eos])])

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
    ref=c['parent']['parent']['parent']['parent']['ref']
    mem,r=first.setup(model,ref,ck)
    assert digest(pilot)==c['pilot']
    state=torch.load(pilot,map_location='cpu',weights_only=True)
    assert state['contract']==c['parent']
    vocab=mem[0].copy_path.vocab
    ad=diag.Adapter(vocab,mem[0].w,'address')
    ad.load_state_dict(state['adapter'])
    head=torch.nn.Parameter(state['head'].to(model.device).clone())
    opt=torch.optim.AdamW([head])
    opt.add_param_group(dict(params=list(ad.parameters())))

    dev=model.device
    torch.manual_seed(209)
    d=mem[0].w
    r=dict(r,controller='off')
    extra=torch.nn.ParameterDict(dict(halt=torch.nn.Parameter(state['extra']['halt'].to(dev).clone())))
    opt.add_param_group(dict(params=list(extra.parameters())))
    opt.load_state_dict(state['opt'])
    offset=int(opt.state[head]['step'])
    if len(mem)==28:assert offset==2504
    arm='binary'
    variant=c['arm']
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
    params=[t for group in opt.param_groups for t in group['params']]
    assert not any(t.requires_grad for t in model.parameters())
    n=1
    def write(bs,track=False):
        ids=h.tensor(model,[b['ctx'] for b in bs])

        loc=ad.address(ids,vocab)
        count=0
        keys=[];history=[]; changes=[]
        def step(w,mu,k,v,eta,beta):
            nonlocal count
            i=count//len(mem)
            count+=1
            k=F.normalize(k+.15*loc[:,:,512*i:512*(i+1)],dim=-1)

            if not i:
                u,t=w
                w=(torch.cat([u,u.roll(1,-2)],-1),F.normalize(torch.cat([t,t.roll(1,-1)],-2),dim=-2))
            new,vel=a.update(w,mu,k,v@ad.value,eta,beta,'dot')
            if track or arm=='preserve':
                if len(history)<=i:history.append([])
                history[i].append(new)
            if track:
                changes.append(torch.cat([(u-t).flatten(1) for u,t in zip(new,w)],1)[:,::97])
            return new,vel
        with patch.object(s.bank.m,'step',step):
            _,banks,cache=a.encode(model,mem,r,ids)
        assert count==len(mem)*(ids.size(1)//512) and cache is None
        return banks,keys,history,changes
    def read(bs,banks,keys,prior=None):
        rows=[t for b in bs for t in b['rows']]
        q=h.tensor(model,[t['q'] for t in rows])
        L=max(len(t['y']) for t in rows)
        y=h.tensor(model,[t['y']+[r['eos']]*(L-len(t['y'])) for t in rows])
        mask=torch.arange(L,device=dev)[None,:]<h.tensor(model,[len(t['y']) for t in rows])[:,None]
        if prior is None:prior=y[:,:-1]
        size=prior.size(1)+1
        addr=ad.address(torch.cat([q,prior],1),vocab)
        parts=[]; sims=[]
        def recall(l,u,raw,w,route,recipe):
            z=F.normalize(l.address(raw+l.lora[0](u),0)+.15*addr,dim=-1)
            x,t=(F.normalize(t,dim=-2) for t in l.initial)
            init=(torch.cat([x,x.roll(1,-2)],-1),F.normalize(torch.cat([t,t.roll(1,-1)],-2),dim=-2))
            def apply(weights):
                return a.read(z,tuple(t.repeat_interleave(n,0) for t in weights))
            val=apply(w)
            delta=F.rms_norm(val-a.read(z,init),(d,),eps=1e-12)
            out=(delta.transpose(1,2)*F.silu(l.gate(u)).unsqueeze(-1)).flatten(2)
            parts.append(out[:,-size:])
            return out
        with patch.object(a,'recall',recall):
            z=a.logits(model,mem,r,(None,banks,None),q,prior,size)
        x=torch.stack(parts).mean(0)
        rep=F.normalize(F.linear(x,head),dim=-1)
        aux=32*(rep@vocab.T)
        scores=z+aux
        scores[:,0]=aux[:,0]
        halt=None
        if arm=='binary':
            # Separate binary decision. No access to answer length during inference.
            v=extra['halt']
            halt=16*(F.normalize(x,dim=-1)@v[:-9]+v[-9:][:size])
            scores[:,:,r['eos']]=-1e5
            if r['eos']==151645:scores[:,:,151643]=-1e5
            if not torch.is_grad_enabled():
                scores[:,:,r['eos']]=torch.where(halt>0,1e5,-1e5)
        return scores,aux,rep,y,mask,halt,x
    eos=r['eos']
    def sample(b):return render(ds,b,c['distribution'],eos)
    @torch.no_grad()
    def evaluate(data):
        nonlocal n
        records=[]
        for off in range(0,len(data),2):
            bs=data[off:off+2]
            n=len(bs[0]['rows'])
            w,k,_,_=write(bs)
            scores,aux,rep,y,mask,_,x=read(bs,w,k)
            forced=scores.argmax(-1)
            pred=y[:,:0]
            for _ in range(9):
                step=read(bs,w,k,pred)[0][:,-1].argmax(-1)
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
        logs,checks=obj['logs'],obj['checks']
        del obj
    def snapshot():
        torch.save(dict(contract=c,head=head.detach(),adapter=ad.state_dict(),extra=extra.state_dict(),changed={k:t.detach() for k,t in changed.items()},opt=opt.state_dict(),logs=logs,checks=checks),p/'temp.pt')
        (p/'temp.pt').replace(path)
        commit()
    rates={k:g['lr'] for k,g in zip(groups,opt.param_groups)}
    counts={k:sum(t.numel() for t in g['params']) for k,g in zip(groups,opt.param_groups)}
    print('start',c['name'],offset,rates,counts,flush=True)
    if not checks:checks['0']=evaluate(list(map(sample,ds['dev'][:8])))
    for i in range(len(logs),c['steps']):
        opt.zero_grad(set_to_none=True)
        bs=[sample(ds['train'][i])]
        banks,keys,_,_=write(bs)
        scores,aux,rep,y,mask,halt,x=read(bs,banks,keys)
        valid=mask&(y!=eos)
        bce=F.binary_cross_entropy_with_logits(halt[mask],(y[mask]==eos).float())
        ce=F.cross_entropy(scores[valid],y[valid])
        loss=ce+bce
        loss.backward()
        detail={}
        if i%36==0 or i==1:
            for name,g in zip(groups,opt.param_groups):
                detail[name]=torch.stack([v.grad.norm() for v in g['params'] if v.grad is not None]).norm().item()
                assert detail[name]>0 or i!=1,(name,detail)
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        hits=(scores[valid].argmax(-1)==y[valid])
        logs.append([ce.item(),bce.item(),norm.item(),hits.sum().item(),hits.numel(),bool(hits.all() and ((halt>0)==(y==eos)).all()),detail])
        if i in (0,1) or (i+1)%72==0:print('update',c['name'],i+1,logs[-1],flush=True)
        if (i+1)%216==0 or i+1==c['steps']:
            checks[str(i+1)]=evaluate(list(map(sample,ds['dev'][:16])))
            print('check',c['name'],i+1,sum(u==v for u,v,f in checks[str(i+1)]),flush=True)
            snapshot()
    assert int(opt.state[head]['step'])==offset+len(logs)
    assert torch.equal(torch.load(path,map_location='cpu',weights_only=True)['head'],head.detach().cpu())
    out={key:evaluate(list(map(sample,ds[key]))) for key in ['dev','confirm']}
    rows=ds['train'][max(0,c['steps']-16):c['steps']]
    out['train']=sum((evaluate([sample(b)]) for b in rows),[])
    out['compound']=evaluate(ds['compound'])
    for hook in handles:hook.remove()
    assert digest(ck)==ref['sha'] and digest(pilot)==c['pilot']
    return dict(contract=c,logs=logs,checks=checks,offset=offset,out=out,sha=digest(path),rates=rates,counts=counts)
@app.function(image=image,**dict(m.opts,gpu="A100",max_containers=3,timeout=4600))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    assert digest('/ruler209.json')==c['data']
    ds=json.loads(Path('/ruler209.json').read_bytes())
    ref=c['parent']['parent']['parent']['parent']['ref']
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=True)
    if (p/'result.json').exists():
        result=json.loads((p/'result.json').read_bytes())
        assert result['contract']==c
        return result
    obj=work(a.b.load(ref['origin']['origin']['recipe']),c,ds,prev.ROOT/ref['origin']['name']/'step576.pt',base.ROOT/'wide-joint-binary'/'resume.pt',p,s.base.artifacts.commit)
    obj['seconds']=time.monotonic()-start
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
