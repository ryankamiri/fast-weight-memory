"""Controlled tests of question and story sensitivity in neural-only F."""
from scripts.modal_nouns217 import first,prev,a,s,h,m,torch,json,time,digest,Path,modal,F,diag,attach,origin,parent
from unittest.mock import patch
NAME='taal-238-sparse'
ROOT=parent.ROOT.parent/NAME
T=parent.T.parent/'238_sparse'
app=modal.App(NAME,include_source=False)
image=parent.image.add_local_file(T/'cases.json','/stream238.json')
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
    vocab=mem[0].copy_path.vocab
    ad=diag.Adapter(vocab,mem[0].w,'address')
    if not reset:ad.load_state_dict(state['adapter'])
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
    for par in params:par.requires_grad_(route=='Seven')
    if route=='Seven':
        for i,layer in enumerate(mem):
            layer.active=(i*4//len(mem)==(2 if c['bench']=='R' else 3)) if len(mem)==28 else i==1
    active=sum(int(l.active) for l in mem)
    assert len(mem)!=28 or active==(7 if route=='Seven' else 28)
    def gated(w,mu,k,v,eta,beta):
        return a.update(w,mu,k,v,eta,beta,'dot')
    def write(bs,track=False,freeze=False):
        ids=h.tensor(model,[b['ctx'] for b in bs])

        loc=ad.address(ids,vocab)
        count=0
        keys=[];history=[]; changes=[]
        def step(w,mu,k,v,eta,beta):
            nonlocal count
            i=count//active
            count+=1
            k=F.normalize(k+(0. if route_test=='no_address' else .15)*loc[:,:,r['chunk']*i:r['chunk']*(i+1)],dim=-1)

            if not i:
                u,t=w
                w=(torch.cat([u,u.roll(1,-2)],-1),F.normalize(torch.cat([t,t.roll(1,-1)],-2),dim=-2))
            return gated(w,mu,k,v@ad.value,eta,beta)
        with patch.object(s.bank.m,'step',step):
            _,banks,cache=a.encode(model,mem,r,ids)
        assert count==active*((ids.size(1)+r['chunk']-1)//r['chunk']) and cache is None
        if route=='Seven':
            assert sum(b is not None for b in banks)==active
            banks=[w if w is not None else () for w in banks]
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
            z=F.normalize(l.address(raw+l.lora[0](u),0)+(0. if route_test=='no_address' else .15)*addr,dim=-1)
            x,t=(F.normalize(t,dim=-2) for t in l.initial)
            init=(torch.cat([x,x.roll(1,-2)],-1),F.normalize(torch.cat([t,t.roll(1,-1)],-2),dim=-2))
            def apply(weights):
                return a.read(z,tuple(t.repeat_interleave(n,0) for t in weights))
            val=apply(w) if w else a.read(z,init)
            delta=F.rms_norm(val-a.read(z,init),(d,),eps=1e-12)
            out=(delta.transpose(1,2)*F.silu(l.gate(u)).unsqueeze(-1)).flatten(2)
            parts.append(out[:,-size:])
            if route_test in ('neutral_kv','no_slots'):
                return torch.zeros_like(out)
            return out
        with patch.object(a,'recall',recall):
            z=a.logits(model,mem,r,(None,banks,None),q,prior,size)
        x=torch.stack(parts).mean(0)
        rep=F.normalize(F.linear(x,head),dim=-1)
        aux=32*(rep@vocab.T)
        scores=z+aux
        scores[:,0]=aux[:,0]
        if route_test=='qwen_scores':scores=z.clone()
        if route_test=='vocab_scores':scores=aux.clone()
        halt=None
        if arm=='binary':
            # Separate binary decision. No access to answer length during inference.
            v=extra['halt']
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
        prior=torch.empty((1,0),device=dev,dtype=torch.long)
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
    moments=int(opt.state[extra['halt']]['step'])
    def predict(b):
        return gen(write([b])[0],b['rows'][0])
    @torch.no_grad()
    def panel():
        answers=[]
        for j,b in enumerate(ds[bench+'eval']):
            answers.append(predict(b))
            if j==0 or (j+1)%20==0:print('evaluated',c['name'],len(logs),j+1,flush=True)
        return answers
    if route=='Dense':
        with torch.no_grad():
            for j,b in enumerate(ds[bench+'dense']):
                out.append(predict(b))
                if not j or (j+1)%25==0:print('density',c['name'],j+1,flush=True)
    elif route=='Shared':
        cap=9
        with torch.no_grad():
            for j,pair in enumerate(ds['shared']):
                banks=[write([b])[0] for b in pair]
                result=[]
                for side,own in enumerate(banks):
                    row=pair[side]['rows'][0]
                    targets=[b['rows'][0]['y'][0] for b in pair]
                    assert len(set(targets))==2
                    variants={'native':own,'reset':reset(own)}
                    for k in range(4):
                        variants[str(k+1)]=[banks[1-side][i] if i*4//len(mem)==k else w for i,w in enumerate(own)]
                    rec={}
                    for key,w in variants.items():
                        z=read([dict(rows=[dict(q=row['q'],y=[eos])])],w,[])[0][0,0]
                        assert torch.isfinite(z).all()
                        rec[key]=[float(z[targets[side]]-z[targets[1-side]]),int(z.argmax())]
                    rec['gen']=gen(own,row)
                    result.append(rec)
                out.append(result)
                if not j or (j+1)%12==0:print('shared',c['name'],j+1,flush=True)
    else:
        # One shared update schedule per benchmark, preserved Adam state.
        for group in opt.param_groups:group['lr']*=c['factor']
        out={'before':panel()}
        for i,b in enumerate(ds[bench+'fit'][:c['steps']]):
            opt.zero_grad(set_to_none=True)
            scores,_,_,y,_,halt,_=read([b],write([b])[0],[])
            ce=F.cross_entropy(scores[0,:-1],y[0,:-1])
            stop=F.binary_cross_entropy_with_logits(halt,(y==eos).float())
            loss=ce+stop
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            if route=='NoDirect':assert head.grad is None
            if route=='NoLoRA':assert all(v.grad is None for v in mods.parameters())
            opt.step()
            assert int(opt.state[extra['halt']]['step'])==moments+i+1
            logs.append([i+1,ce.item(),stop.item(),norm.item(),int(torch.equal(scores[0,:-1].argmax(1),y[0,:-1]))])
            if i<2 or (i+1)%24==0:print('update',c['name'],logs[-1],flush=True)
            if (i+1)%96==0 or i+1==c['steps']:
                assert all(torch.isfinite(v).all() for v in params)
                torch.save(dict(contract=c,updates=i+1,rng=torch.get_rng_state(),head=head.detach(),adapter=ad.state_dict(),extra=extra.state_dict(),changed={k:t.detach() for k,t in changed.items()},opt=opt.state_dict(),logs=logs),p/'temp.pt')
                (p/'temp.pt').replace(p/'resume.pt')
                commit()
                if i+1==c['steps']:
                    with torch.no_grad():
                        st=torch.load(p/'resume.pt',map_location='cpu',weights_only=True)
                        assert st['contract']==c and st['updates']==len(logs)
                        probe=predict(ds[bench+'eval'][0])
                        for k,v in changed.items():v.copy_(st['changed'][k])
                        ad.load_state_dict(st['adapter'])
                        extra.load_state_dict(st['extra'])
                        head.copy_(st['head'])
                        opt.load_state_dict(st['opt'])
                        del st
                        assert probe==predict(ds[bench+'eval'][0])
                out[str(i+1)]=panel()
        assert len(logs)==c['steps'] and max(x[3] for x in logs)>0
    assert digest(pilot)==c['pilot'] and digest(ck)==ref['sha']
    for hook in handles:hook.remove()
    return dict(contract=c,logs=logs,out=out,sha=digest(p/'resume.pt') if logs else c['pilot'],device=torch.cuda.get_device_name() if dev.type=='cuda' else 'cpu')
def check(c):
    assert c['source']==digest(__file__) and c['app']==NAME and c['name'].isalnum()
    assert c['phase'] in ('Seven','Dense','Shared') and c['steps']==(192 if c['phase']=='Seven' else 0)
    while c['parent']['app']==NAME:
        assert c['offset']==c['parent']['offset']+(c['parent']['steps'] if c['fresh'] else 0)
        c=c['parent']
    assert c['pilot']=={2736:'d6500d97501a59932f317de68015d177624666d85c2316762f04d7f587b869c2',17472:'1571bf5e51ba0eda356ce6380f4c2aa79e4b6ac841727a6dd7d188e4c8f49b04',17408:'f25f02e3e8252817cadcca4068077cc410a5b9d59c811cc5f7d5a9752aca6394'}[c['offset']]
@app.function(image=image,**dict(m.opts,gpu='A100',max_containers=10,timeout=4200))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    assert digest('/stream238.json')==c['data']
    ds=json.loads(Path('/stream238.json').read_bytes())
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
