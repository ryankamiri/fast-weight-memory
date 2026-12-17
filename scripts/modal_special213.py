"""One wide neural bank. Controlled sequence, persistence and selection pilots."""
from scripts import modal_invariance201 as par
from scripts.modal_invariance201 import diag,first,prev,a,s,h,m,torch,json,time,digest,Path,modal,F
from unittest.mock import patch
import random,math
NAME='taal-213-specialists'
ROOT=par.ROOT.parent/NAME
T=par.T.parent/'213_specialists'
app=modal.App(NAME,include_source=False)
from scripts import modal_joint206 as base
from scripts import modal_ruler209 as old
from scripts import modal_words211 as parent
from scripts import modal_replay212 as replay
image=parent.image.add_local_file(T/'stream.json','/stream213.json')

def origin(c):
    while 'ref' not in c:c=c['parent']
    return c['ref']

def check(c):
    assert c['source']==digest(__file__) and c['app']==NAME
    assert c['arm'] in ['single','two','four','mix','curriculum','endpoint','eos','control']
    assert c['name']=='words-'+c['arm'] and c['steps']==1296
    if c['arm'] in ('endpoint','eos','control'):
        replay.check(c['parent'])
        assert c['parent']['name']=='e-replay-2-to-4' and c['offset']==8984
    else:
        parent.check(c['parent'])
        assert c['parent']['name']=='b-single-f' and c['offset']==5096

def select(ds,i,stage,arm):
    stopping=arm in ('endpoint','eos','control')
    count=(1 if i%5==4 else 2) if stopping else dict(single=1,two=2,four=4,mix=ds['mix'][i],curriculum=stage)[arm]
    b=ds['train'][i]
    ctx=b['ctx'].copy()
    for pos,part in list(zip(b['pos'],b['parts']))[:count]:
        ctx[pos:pos+len(part)]=part
    return dict(ctx=ctx,rows=b['rows'][:count if stopping else 1],count=count)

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
        assert count==len(mem)*((ids.size(1)+511)//512) and cache is None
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
            if c['arm']=='eos' and (torch.is_grad_enabled() or native):
                return scores,aux,rep,y,mask,halt,x
            scores[:,:,r['eos']]=-1e5
            if r['eos']==151645:scores[:,:,151643]=-1e5
            if not torch.is_grad_enabled():
                scores[:,:,r['eos']]=torch.where(halt>0,1e5,-1e5)
        return scores,aux,rep,y,mask,halt,x
    eos=r['eos']
    native=False
    stage=1
    probe=ds['probe']
    @torch.no_grad()
    def evaluate(data):
        nonlocal n
        records=[]
        for off in range(len(data)):
            bs=data[off:off+1]
            n=len(bs[0]['rows'])
            w,k,_,_=write(bs)
            scores,aux,rep,y,mask,_,x=read(bs,w,k)
            forced=scores.argmax(-1)
            scores[:,:,eos]=-1e5
            content=scores.argmax(-1)
            pred=y[:,:0]
            for _ in range(9):
                step=read(bs,w,k,pred)[0][:,-1].argmax(-1)
                pred=torch.cat([pred,step[:,None]],1)
                if (pred==eos).any(1).all():break
            for u,v,f,ok,raw in zip(y.tolist(),pred.tolist(),forced.tolist(),mask.tolist(),content.tolist()):
                length=sum(ok)
                records.append([u[:length],v[:v.index(eos)+1] if eos in v else v,f[:length],raw[:length-1]])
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
    def snapshot(step):
        torch.save(dict(stage=stage,contract=c,head=head.detach(),adapter=ad.state_dict(),extra=extra.state_dict(),changed={k:t.detach() for k,t in changed.items()},opt=opt.state_dict(),logs=logs,checks=checks),p/'temp.pt')
        (p/'temp.pt').replace(path)
        if step==648 or (c['arm']=='curriculum' and checks['gate'+str(step)][0]!=stage):
            import shutil
            dest=p/('step'+str(step)+'.pt')
            shutil.copyfile(path,dest)
        commit()
    rates={k:g['lr'] for k,g in zip(groups,opt.param_groups)}
    counts={k:sum(t.numel() for t in g['params']) for k,g in zip(groups,opt.param_groups)}
    print('start',c['name'],offset,rates,counts,flush=True)
    def panel(label):
        result={}
        for key,rows in ds['final'].items():
            result[key]=evaluate(rows)
            print('eval',label,key,sum(z[0]==z[1] for z in result[key]),len(result[key]),flush=True)
        return result
    if not checks:
        checks['0']=evaluate(probe)
        if c['arm'] in ('control','single'):checks['before']=panel('before')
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
        bce=F.binary_cross_entropy_with_logits(halt[mask],(y[mask]==eos).float())
        ce=F.cross_entropy(scores[valid],y[valid])
        auxloss=ce.new_zeros(())
        if c['arm']=='endpoint':
            # Hardest continue position of each answer vs its true end.
            end=halt[mask&(y==eos)]
            neg=halt.masked_fill(~valid,-torch.inf).max(1).values
            auxloss=.5*(F.softplus(1-end)+F.softplus(1+neg)).mean()
        if c['arm']=='eos':
            # Full vocabulary NLL including EOS plus the same binary classifier.
            total=F.cross_entropy(scores[mask],y[mask])
            auxloss=total-ce
        loss=ce+bce+auxloss
        loss.backward()
        detail={}
        if i%36==0 or i==1:
            for name,g in zip(groups,opt.param_groups):
                detail[name]=torch.stack([v.grad.norm() for v in g['params'] if v.grad is not None]).norm().item()
                assert detail[name]>0 or i!=1,(name,detail)
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        hits=(scores[valid].argmax(-1)==y[valid])
        logs.append([ce.item(),bce.item(),norm.item(),hits.sum().item(),hits.numel(),bool(hits.all() and ((halt[mask]>0)==(y[mask]==eos)).all()),detail,b['count'],len(b['ctx']),auxloss.item()])
        if i in (0,1) or (i+1)%72==0:print('update',c['name'],i+1,logs[-1],flush=True)
        if (i+1)%216==0 or i+1==c['steps']:
            checks[str(i+1)]=evaluate(probe)
            if c['arm']=='curriculum':
                gate=evaluate(ds['gate'][str(stage)])
                block=min(stage,2)
                complete=sum(all(row[0]==row[1] for row in gate[j:j+block]) for j in range(0,len(gate),block))
                checks['gate'+str(i+1)]=[stage,complete,gate]
                print('gate',i+1,stage,complete,flush=True)
                if complete>=10:stage=min(stage*2,4)
            print('probe',c['arm'],i+1,sum(z[0]==z[1] for z in checks[str(i+1)]),flush=True)
            snapshot(i+1)
    assert int(opt.state[head]['step'])==offset+len(logs)
    if logs:
        assert torch.equal(torch.load(path,map_location='cpu',weights_only=True)['head'],head.detach().cpu())
    out=panel('after')
    if c['arm']=='eos':
        native=True
        checks['native']=panel('native')
    for hook in handles:hook.remove()
    assert digest(ck)==ref['sha'] and digest(pilot)==c['pilot']
    return dict(contract=c,logs=logs,checks=checks,offset=offset,out=out,sha=digest(path) if logs else c['pilot'],rates=rates,counts=counts)
@app.function(image=image,**dict(m.opts,gpu="A100",max_containers=8,timeout=7200))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    assert digest('/stream213.json')==c['data']
    ds=json.loads(Path('/stream213.json').read_bytes())
    ref=origin(c)
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=True)
    if (p/'result.json').exists():
        result=json.loads((p/'result.json').read_bytes())
        assert result['contract']==c
        return result
    root=replay.ROOT if c['arm'] in ('endpoint','eos','control') else parent.ROOT
    obj=work(a.b.load(ref['origin']['origin']['recipe']),c,ds,prev.ROOT/ref['origin']['name']/'step576.pt',root/c['parent']['name']/'resume.pt',p,s.base.artifacts.commit)
    obj['seconds']=time.monotonic()-start
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
