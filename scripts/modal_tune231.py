"""Controlled tests of question and story sensitivity in neural-only F."""
from architectures.taal.qwen import memory_shapes as ms
from jaxtyping import Bool, Float, Int
from scripts.modal_nouns217 import first,prev,a,s,h,m,torch,json,time,digest,Path,modal,F,diag,attach,origin,parent
from unittest.mock import patch
NAME='taal-231-tune'
ROOT=parent.ROOT.parent/NAME
T=parent.T.parent/'231_protect'
app=modal.App(NAME,include_source=False)
image=parent.image.add_local_file(T/'stream.json','/stream231.json')
image=image.add_local_file(T/'gate.pt','/gate231.pt')
def now(device):
    if device.type=='cuda':torch.cuda.synchronize()
    return time.monotonic()
def size(x):
    return x.numel()*x.element_size() if torch.is_tensor(x) else sum(map(size,x)) if isinstance(x,(tuple,list)) else 0
def train(model,c,ds,folder,commit,mem,opt):
    r=c['recipe']
    log=[]
    for j in [c['steps'],c['steps']//2]:
        ck=folder/f'step{j}.pt'
        if ck.exists():
            log,_=h.restore(ck,c,mem,opt)
            assert len(log)==j
            break
    for i in range(len(log),c['steps']):
        b=fit.select(ds,i,1,'all')
        rows=b['rows']
        x: Int[torch.Tensor, "B T"] = h.tensor(model,[b['ctx']])
        q: Int[torch.Tensor, "R S_query"] = h.tensor(model,[r0['q'] for r0 in rows])
        L=max(len(row['y']) for row in rows)
        y: Int[torch.Tensor, "R S_target"] = h.tensor(
            model, [row["y"] + [-100] * (L - len(row["y"])) for row in rows]
        )
        opt.zero_grad(set_to_none=True)
        mat,_,_=a.encode(model,mem,r,x)
        z=a.logits(model,mem,r,(mat.expand(len(rows),-1,-1,-1),None,None),q,y[:,:-1].clamp_min(0),L)
        loss: Float[torch.Tensor, ""] = F.cross_entropy(z.flatten(0,1),y.flatten())
        loss.backward()
        norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
            mem.parameters(), 1.0, error_if_nonfinite=True
        )
        watched=mem[0].head167[-1].weight
        old=watched.detach().clone()
        opt.step()
        delta=(watched.detach()-old).abs().max().item()
        log.append([loss.item(),norm.item(),delta])
        if i<2 or (i+1)%72==0:print('update',c['name'],i+1,log[-1],flush=True)
        if i+1 in (c['steps']//2,c['steps']):
            assert any(l[-1]>0 for l in log)
            sha=h.save(folder,c,mem,opt,log,{})
            commit()
            ck=folder/f'step{i+1}.pt'
            assert sha==digest(ck) and h.restore(ck,c,mem,opt)[0]==log
    opt.zero_grad(set_to_none=True)
    return log
@torch.no_grad()
def generate(model,r,mode,b,mem=None,verify=False):
    dev=model.device
    win=512 if mode=='rolling-512' else None
    x: Int[torch.Tensor, "B T"] = h.tensor(model,[b['ctx']])
    row=b['rows'][0]
    q: Int[torch.Tensor, "R S_query"] = h.tensor(model,[row['q']])
    if dev.type=='cuda':torch.cuda.reset_peak_memory_stats()
    start=now(dev)
    if mem is not None:
        st=a.encode(model,mem,r,x)
        nb=size(st)
    else:
        cache=None
        for off in range(0,x.size(1),512):
            block=x[:,off:off+512]
            mask: Bool[torch.Tensor, "1 1 S S_kv"] | None = (
                region(min(win, off) + block.size(1), win, dev)[:, :, -block.size(1) :] if win else None
            )
            pos: Int[torch.Tensor, "1 S"] = torch.arange(off,off+block.size(1),device=dev)[None]
            cache=model.model(input_ids=block,past_key_values=cache,attention_mask=mask,position_ids=pos,use_cache=True).past_key_values
            if win:
                for layer in cache.layers:
                    layer.keys=layer.keys[:,:,-win:].clone()
                    layer.values=layer.values[:,:,-win:].clone()
        nb=sum(size((l.keys,l.values)) for l in cache.layers)
    enc=now(dev)
    ids=[]
    for j in range(9):
        if mem is not None:
            z: Float[torch.Tensor, "vocab_size"] = a.logits(model,mem,r,st,q,h.tensor(model,[ids]),1)[0,-1]
        else:
            cur=q if not j else h.tensor(model,[ids[-1:]])
            off=x.size(1)+(q.size(1)+j-1 if j else 0)
            pos=torch.arange(off,off+cur.size(1),device=dev)[None]
            mask=region(cache.get_seq_length()+cur.size(1),win,dev)[:,:,-cur.size(1):] if win else None
            out=model(input_ids=cur,past_key_values=cache,position_ids=pos,attention_mask=mask,use_cache=True,logits_to_keep=1)
            cache=out.past_key_values
            if win:
                for layer in cache.layers:
                    layer.keys=layer.keys[:,:,-win:].clone()
                    layer.values=layer.values[:,:,-win:].clone()
            z=out.logits[0,-1]
            if verify:
                full: Int[torch.Tensor, "B T"] = h.tensor(model,[b['ctx']+row['q']+ids])
                ref=model(input_ids=full,attention_mask=region(full.size(1),win,dev) if win else None,use_cache=False,logits_to_keep=1).logits[0,-1]
                torch.testing.assert_close(z,ref,atol=1e-4,rtol=1e-4)
        assert z.isfinite().all()
        ids.append(int(z.argmax()))
        if j==0:first=now(dev)
        if ids[-1] in (r['eos'],151643):break
    end=now(dev)
    return dict(ids=ids,gold=row['y'],mb=nb/1e6,first=first-start,prefill=enc-start,
                decode=(end-first)/(len(ids)-1) if len(ids)>1 else None,
                peak=torch.cuda.max_memory_allocated()/1e6 if dev.type=='cuda' else 0)

def fullrun(model,c,ds,eos):
    out={}; stats={}
    for tag in c['panels']:
        out[tag]=[];stats[tag]=[]
        for i,b in enumerate(ds[tag]):
            z=generate(model,dict(eos=eos),'full-attention',b,verify=model.device.type=='cpu')
            stats[tag].append(z)
            out[tag].append([z['ids']])
            if i==0 or (i+1)%8==0:print('full',tag,i+1,len(b['ctx']),z['mb'],flush=True)
    return dict(contract=c,logs=[],out=out,stats=stats,sha=c['pilot'],positions=model.config.max_position_embeddings)
def work(model,c,ds,ck,pilot,p,commit):
    if c['name'].startswith('A'):return fullrun(model,c,ds,151645 if len(model.model.layers)==28 else 500)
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
    del state
    params=[t for group in opt.param_groups for t in group['params']]
    assert not any(t.requires_grad for t in model.parameters())
    assert r['path']=='neural' and not r['width'] and r['chunk']==512 and r['inject']=='kv'
    route_test="native"
    n=1
    if c.get('detector'):
        file=Path('/gate231.pt') if dev.type=='cuda' else T/'gate.pt'
        assert digest(file)==c['detector']
        nn=torch.nn
        detector=nn.Sequential(nn.Embedding(4096,12),nn.Flatten(1),nn.Linear(12*5,24),nn.SiLU(),nn.Linear(24,1)).to(dev)
        detector.load_state_dict(torch.load(file,map_location=dev,weights_only=True)['net'])
        detector.eval().requires_grad_(False)
    gain=None
    fitlog=[]
    if c.get('gain'):gain=torch.tensor(c['gain'],device=dev)
    gstats=[]
    def gates(ids):
        if mode not in ('heuristic','chunk','token'):return None
        seq=ids[0]
        if mode=='heuristic':
            marker=seq.new_tensor(ds['marker'])
            p=(F.pad(seq,(0,3)).unfold(0,4,1)==marker).all(-1).float()
        else:
            p=detector(F.pad(seq,(1,3)).unfold(0,5,1)%4096).flatten().sigmoid()
        # Expand detections to include the key, value and nearby context.
        p=F.max_pool1d(F.pad(p[None,None],(36,8)),45,1).flatten()
        chunks=list(p.split(512))
        gstats.append([float(x.max()) for x in chunks])
        return chunks
    def write(bs,track=False,freeze=False):
        ids: Int[torch.Tensor, "B T"] = h.tensor(model,[b['ctx'] for b in bs])

        gs=gates(ids)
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
            if freeze and i>=c['cuts'][0]:return w,mu
            if mode=='oracle' and i not in bs[0]['oracle']:return w,mu
            if i>=8:
                if mode=='grad':beta=0.
                if mode in ('moment','norm'):eta=0.
                if mode=='norm':beta=0.
            if gs is not None and mode=='token':
                v=v*gs[i][None,None,:,None]
            new: ms.Weights
            vel: ms.Momentum
            new,vel=a.update(w,mu,k,v@ad.value,eta,beta,'dot')
            if gs is not None:
                alpha=gs[i].max()
                if gain is not None:
                    hi,lo=gain.sigmoid().unbind()
                    alpha=lo+(hi-lo)*alpha
                new=tuple(x+alpha*(y-x) for x,y in zip(w,new))
                vel=tuple(x+alpha*(y-x) for x,y in zip(mu,vel))
            if track and i+1 in c['cuts']:
                snapshots.setdefault(i+1,[]).append(tuple(z.clone() for z in new))
            if False or arm=='preserve':
                if len(history)<=i:history.append([])
                history[i].append(new)
            if False:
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
    logs=[]
    mode='native'
    snapshots={}
    if c.get('tune'):
        # Frozen F. Learn acceptance rates for high and low evidence chunks.
        for par in params:par.requires_grad_(False)
        gain=torch.nn.Parameter(torch.tensor([2.2,-5.],device=dev))
        tune=torch.optim.AdamW([gain],lr=.15,weight_decay=0.)
        mode=c['modes'][0]
        for i in range(c['tune']):
            b=ds['gatefit'][-8+i%8]
            tune.zero_grad(set_to_none=True)
            bank=write([b])[0]
            losses=[]
            for row in b['rows']:
                scores,_,_,y,_,halt,_=read([dict(rows=[row])],bank,[])
                ok=y!=eos
                losses.append(F.cross_entropy(scores[ok],y[ok])+F.binary_cross_entropy_with_logits(halt,(y==eos).float()))
            early,late=torch.stack(losses).view(2,2).mean(1)
            value=(early+late)/2+.25*torch.maximum(early,late)
            value.backward()
            norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_([gain],1.,error_if_nonfinite=True)
            tune.step()
            fitlog.append([early.item(),late.item(),norm.item(),gain.tolist()])
            if i%4==0:print('calibration',i,fitlog[-1],flush=True)
        assert max(y[2] for y in fitlog)>0
        torch.save(dict(gain=gain.detach(),opt=tune.state_dict(),parent=c['pilot'],cursor=len(fitlog),contract=c),p/'gate.pt')
        restored=torch.load(p/'gate.pt',map_location=dev,weights_only=True)
        assert torch.equal(gain,restored['gain'])
        commit()
    if c['steps'] and c['fresh']:
        import random

        for group,tag in zip(opt.param_groups,groups):
            group['lr']=dict(head=.00012,adapter=.00024,stop=.001).get(tag,2.4e-5)*c['rate']
        for i in range(c['steps']):
            rng=random.Random(offset+i)
            pool=ds['ownTrain' if i<96 or i%4==0 else 'balanced']
            j=2*rng.randrange(len(pool)//2)
            batch=pool[j:j+2]
            n=2
            opt.zero_grad(set_to_none=True)
            banks=write(batch)[0]
            terms=[]
            for task in (['owner'] if c['phase']=='owner' else ['owner','person','rows']):
                scores,aux,_,y,mask,halt,_=read([dict(rows=b[task]) for b in batch],banks,[])
                ce: Float[torch.Tensor, ""] = F.cross_entropy(scores[:,0],y[:,0])
                stop: Float[torch.Tensor, ""] = F.binary_cross_entropy_with_logits(halt,(y==eos).float())
                z=aux[:,0]
                term=ce+stop
                if c['phase'] in ('contrast','combined') and task!='person':
                    for other in [z.roll(2,0),z.view(2,2,-1).flip(1).flatten(0,1)]:
                        term=term+.5*F.softplus(1-(z-other).gather(1,y[:,:1])).mean()
                terms.append(term)
            loss=sum(terms)/len(terms)
            if c.get('replay') and i%3==0:
                n=1
                rb=[ds['replay'][(i//3)%len(ds['replay'])]]
                rs,_,_,ry,_,rh,_=read(rb,write(rb)[0],[])
                loss=loss+.5*(F.cross_entropy(rs[:,0],ry[:,0])+F.binary_cross_entropy_with_logits(rh,(ry==eos).float()))
                n=2
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            assert int(opt.state[head]['step'])==offset+i+1
            logs.append([ce.item(),stop.item(),norm.item(),int((scores[:,0].argmax(-1)==y[:,0]).sum())])
            if i<2 or (i+1)%48==0:print('update',c['name'],i+1,logs[-1],flush=True)
        n=1
    elif c['steps']:
        for g,tag in zip(opt.param_groups,groups):
            g['lr']={'head':3e-5,'stop':.0005,'adapter':3e-5}.get(tag,5e-6)
            for param in g['params']:
                param.requires_grad_(tag in ['head','stop'] or (c['shared'] and tag!='memory-core'))
        for i,b in enumerate(ds['train'][:c['steps']]):
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                banks=write([b])[0]
            losses=[]
            for row in b['rows']:
                scores,_,_,y,mask,halt,_=read([dict(rows=[row])],banks,[])
                valid=y!=eos
                err: Float[torch.Tensor, "N_valid"] = F.cross_entropy(
                    scores[valid], y[valid], reduction="none"
                )
                weights: Float[torch.Tensor, "N_valid"] = torch.ones_like(err)
                if c['suffix']:weights[row['boundary']:]=3
                ce=(err*weights).sum()/weights.sum()
                stop=F.binary_cross_entropy_with_logits(halt,(y==eos).float())+.5*(F.softplus(1-halt[:,-1])+F.softplus(1+halt[:,:-1].amax(1))).mean()
                ((ce+stop)/len(b['rows'])).backward()
                losses.append([ce.item(),stop.item()])
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            assert int(opt.state[head]['step'])==offset+i+1
            logs.append([losses,norm.item()])
            if i<2 or (i+1)%16==0:print('update',c['name'],i+1,norm.item(),flush=True)
    if c['steps']:
        assert len(logs)==c['steps']
        torch.save(dict(contract=c,head=head.detach(),adapter=ad.state_dict(),extra=extra.state_dict(),changed={k:t.detach() for k,t in changed.items()},opt=opt.state_dict(),logs=logs,rng=torch.get_rng_state()),p/'temp.pt')
        (p/'temp.pt').replace(p/'resume.pt')
        commit()
    out={}
    with torch.no_grad():
        for tag in c['panels']:
            for j,b in enumerate(ds[tag]):
                for mode in c['modes']:
                    banks=write([b])[0]
                    label=tag if len(c['modes'])==1 else tag+'_'+mode
                    answers=[]
                    for row in b['rows']:
                        bs=[dict(rows=[dict(q=row['q'],y=[eos])])]
                        pred: Int[torch.Tensor, "1 S_prefix"] = torch.empty(
                            (1, 0), device=dev, dtype=torch.long
                        )
                        for _ in range(9):
                            z=read(bs,banks,[],pred)[0][:,-1]
                            assert torch.isfinite(z).all()
                            pred=torch.cat([pred,z.argmax(-1)[:,None]],1)
                            if pred[0,-1].item()==eos:break
                        answers.append(pred[0].tolist())
                    out.setdefault(label,[]).append(answers)
                if j==0 or (j+1)%8==0:print('evaluated',c['name'],tag,j+1,flush=True)
    assert digest(pilot)==c['pilot'] and digest(ck)==ref['sha']
    for hook in handles:hook.remove()
    return dict(contract=c,logs=logs,out=out,gstats=gstats,fitlog=fitlog,gate_sha=digest(p/'gate.pt') if fitlog else None,sha=digest(p/'resume.pt') if logs else c['pilot'])
def check(c):
    assert c['source']==digest(__file__) and c['app']==NAME and c['name'].isalnum()
    assert 0<=c['steps']<=384 and (not c['steps'] or 'confirm' not in c['panels'])
    while c['parent']['app']==NAME:
        assert c['offset']==c['parent']['offset']+c['parent']['steps']
        c=c['parent']
    assert c['pilot']=={2736:'d6500d97501a59932f317de68015d177624666d85c2316762f04d7f587b869c2',17472:'1571bf5e51ba0eda356ce6380f4c2aa79e4b6ac841727a6dd7d188e4c8f49b04',17408:'f25f02e3e8252817cadcca4068077cc410a5b9d59c811cc5f7d5a9752aca6394'}[c['offset']]
@app.function(image=image,**dict(m.opts,gpu='A100',max_containers=10,timeout=4200))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    assert digest('/stream231.json')==c['data']
    ds=json.loads(Path('/stream231.json').read_bytes())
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
