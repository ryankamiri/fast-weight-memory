"""Matched variable-length EOS and stop-gain continuations on RULER compounds."""
from architectures.taal.qwen import memory_shapes as ms
from jaxtyping import Bool, Float, Int
from scripts.modal_nouns217 import first,prev,a,s,h,m,torch,json,time,digest,Path,modal,F,diag,attach,origin,parent
from unittest.mock import patch
NAME='conam-260-matched-stop-training'
GAINS=dict(A_EOS=0,B_Gain1=1,C_Gain4=4,D_Gain8=8,E_Gain16=16,F_Gain32=32)
ROOT=parent.ROOT.parent/NAME
T=parent.T.parent/'260_stopping'
app=modal.App(NAME,include_source=False)
image=parent.image.add_local_file(T/'data.json','/stream260.json')
def work(model,c,ds,ck,pilot,p,commit):

    ref=origin(c)
    fresh=c['fresh']
    assert not fresh
    reset=False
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

    gain=c['gain']
    arm='eos' if not gain else 'binary'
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
    n=1
    info={}
    rates=[]
    del state
    for par in params:par.requires_grad_(True)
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
            k=F.normalize(k+.15*loc[:,:,r['chunk']*i:r['chunk']*(i+1)],dim=-1)

            if not i:
                u,t=w
                w=(torch.cat([u,u.roll(1,-2)],-1),F.normalize(torch.cat([t,t.roll(1,-1)],-2),dim=-2))
            return gated(w,mu,k,v@ad.value,eta,beta)
        with patch.object(s.bank.m,'step',step):
            _,banks,cache=a.encode(model,mem,r,ids)
        assert count==len(mem)*((ids.size(1)+r['chunk']-1)//r['chunk']) and cache is None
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
        if r['eos']==151645:scores[:,:,151643]=-1e5
        if arm=='binary':
            # Separate binary decision. No access to answer length during inference.
            v: Float[torch.Tensor, "H*d_m+9"] = extra['halt']
            halt=gain*(F.normalize(x,dim=-1)@v[:-9]+v[-9:][torch.arange(size,device=dev).clamp(max=8)])
            scores[:,:,r['eos']]=-1e5
            if not torch.is_grad_enabled():
                scores[:,:,r['eos']]=torch.where(halt>0,1e5,-1e5)
        return scores,aux,rep,y,mask,halt,x
    eos=r['eos']
    halt_param: Float[torch.Tensor, "H*d_m+9"] = extra['halt']
    def forward(b, banks, prior: Int[torch.Tensor, "1 S_prefix"] | None = None) -> ms.Readout:
        return read([b],banks,[],prior)
    @torch.no_grad()
    def evaluate(items):
        outputs=[]
        for b in items:
            banks=write([b])[0]
            row=b['rows'][0]
            # The common nine-step cap never uses target length.
            prompt=dict(rows=[dict(q=row['q'],y=[eos])])
            prefix: Int[torch.Tensor, "1 S_prefix"] = torch.empty((1,0),device=dev,dtype=torch.long)
            for step in range(9):
                z=forward(prompt,banks,prefix)[0][0,-1]
                assert torch.isfinite(z).all()
                pred=int(z.argmax())
                prefix=torch.cat((prefix,z.argmax().reshape(1,1)),1)
                if pred==eos: break
            scores,_,_,y,_,halt,_=forward(b,banks)
            content: Float[torch.Tensor, "S_logits vocab_size"] = scores[0].clone()
            content[:,eos]=-1e5
            margin: Float[torch.Tensor, "S_logits"] = (
                scores[0, :, eos] - content.amax(-1) if halt is None else halt[0]
            )
            assert torch.isfinite(margin).all()
            outputs.append(dict(pred=prefix[0].tolist(),forced=scores[0].argmax(-1).tolist(),
                                raw=content.argmax(-1).tolist(),margin=margin.tolist()))
        return outputs
    def check_panel(items):
        outcomes=evaluate(items)
        return dict(hits=sum(q['pred']==b['rows'][0]['y'] for q,b in zip(outcomes,items)),out=outcomes)
    def save():
        torch.save(dict(contract=c,updates=len(logs),rng=torch.get_rng_state(),
                        head=head.detach(),adapter=ad.state_dict(),extra=extra.state_dict(),
                        changed={k:t.detach() for k,t in changed.items()},opt=opt.state_dict(),
                        logs=logs,checks=checks),p/'temp.pt')
        (p/'temp.pt').replace(path)
        commit()
    def restore():
        saved=torch.load(path,map_location='cpu',weights_only=True)
        assert saved['contract']==c and saved['updates']==len(saved['logs'])
        with torch.no_grad():
            for k,v in changed.items():v.copy_(saved['changed'][k])
            ad.load_state_dict(saved['adapter'])
            extra.load_state_dict(saved['extra'])
            head.copy_(saved['head'])
        opt.load_state_dict(saved['opt'])
        torch.set_rng_state(saved['rng'])
        return saved['logs'],saved['checks']
    def final_panel():
        return {tag:check_panel(ds[tag]) for tag in ('standard','paired')}
    path=p/'resume.pt'
    logs=[];checks={}
    if path.exists():
        logs,checks=restore()
    else:
        if c['name']=='A_EOS':
            arm='binary'
            gain=16
            checks['parent']=final_panel()
            print('parent verified',c['name'],checks['parent']['standard']['hits'],flush=True)
        gain=c['gain']
        arm='eos' if gain==0 else 'binary'
        with torch.no_grad():halt_param.zero_()
        opt.state.pop(halt_param,None)
    assert len(ds['fit'])==c['steps']
    print('start',c['name'],offset,gain,'steps',len(logs),'rates',[g['lr'] for g in opt.param_groups],flush=True)
    for i in range(len(logs),c['steps']):
        opt.zero_grad(set_to_none=True)
        b=ds['fit'][i]
        scores,_,_,y,_,halt,_=forward(b,write([b])[0])
        assert scores.size(1)==y.size(1) and y[0,-1]==eos
        ce: Float[torch.Tensor, ""] = F.cross_entropy(scores[0,:-1],y[0,:-1])
        if gain:
            stop: Float[torch.Tensor, ""] = F.binary_cross_entropy_with_logits(halt,(y==eos).float())
            loss: Float[torch.Tensor, ""] = ce+stop
        else:
            stop=F.cross_entropy(scores[0,-1:],y[0,-1:])
            loss=F.cross_entropy(scores[0],y[0])
        loss.backward()
        assert (halt_param.grad is not None)==bool(gain)
        hn=halt_param.grad.norm().item() if gain else 0.
        norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        assert int(opt.state[head]['step'])==offset+i+1
        if gain:assert int(opt.state[halt_param]['step'])==i+1
        logs.append([i+1,loss.item(),ce.item(),stop.item(),norm.item(),hn])
        if i<2 or (i+1)%40==0:print('update',c['name'],logs[-1],flush=True)
        if i+1 in (80,160,c['steps']):
            checks[str(i+1)]={k:check_panel(ds[k]) for k in ('dev','probe')}
            print('check',c['name'],i+1,[v['hits'] for v in checks[str(i+1)].values()],flush=True)
            save()
    assert len(logs)==c['steps'] and max(row[4] for row in logs)>0
    assert all(torch.isfinite(x).all() for x in params)
    logs,checks=restore()
    assert check_panel(ds['dev'][:1])['out']==checks[str(c['steps'])]['dev']['out'][:1]
    out=final_panel()
    assert digest(pilot)==c['pilot'] and digest(ck)==ref['sha']
    for hook in handles:hook.remove()
    return dict(contract=c,logs=logs,checks=checks,out=out,sha=digest(path),
                offset=offset,device=str(dev),rates=[g['lr'] for g in opt.param_groups],
                gpu=torch.cuda.get_device_name() if dev.type=='cuda' else 'cpu')

def check(c):
    assert c['source']==digest(__file__) and c['app']==NAME and c['steps']==320
    assert c['bench']=='R' and not c['fresh'] and c['offset']==17408
    assert c['pilot']=='f25f02e3e8252817cadcca4068077cc410a5b9d59c811cc5f7d5a9752aca6394'
    assert c['gain']==GAINS[c['name']]
    assert c['data']==digest('/stream260.json' if Path('/stream260.json').exists() else T/'data.json')

@app.function(image=image,**dict(m.opts,gpu='A100',max_containers=6,timeout=1080,retries=0,scaledown_window=5))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    assert digest('/stream260.json')==c['data']
    ds=json.loads(Path('/stream260.json').read_bytes())
    folder=ROOT/c['name']
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/'result.json'
    if path.exists():
        result=json.loads(path.read_bytes())
        assert result['contract']==c
        return result
    ref=origin(c)
    par=c['parent']
    print('loading',c['name'],c['offset'],torch.cuda.get_device_name(),flush=True)
    obj=work(a.b.load(ref['origin']['origin']['recipe']),c,ds,prev.ROOT/ref['origin']['name']/'step576.pt',ROOT.parent/par['app']/par['name']/'resume.pt',folder,s.base.artifacts.commit)
    obj['seconds']=time.monotonic()-start
    path.write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    print('finished',c['name'],obj['seconds'],flush=True)
    return obj

@app.local_entrypoint()
def launch():
    plan=T/'batch.json'
    assert digest(plan)==(T/'batch.tested').read_text().strip()
    jobs=json.loads(plan.read_bytes())
    assert len(jobs)==6 and set(x['name'] for x in jobs)==set(GAINS)
    for c in jobs:check(c)
    calls=[]
    for c in jobs:
        receipt=T/(c['name']+'.call')
        call=modal.FunctionCall.from_id(receipt.read_text().strip()) if receipt.exists() else run.spawn(c)
        receipt.write_text(call.object_id)
        calls.append((c,call))
        print('submitted',c['name'],call.object_id,flush=True)
    failures=[]
    volume=modal.Volume.from_name('taal-runs')
    for c,call in calls:
        try:
            obj=call.get(timeout=1190)
            name=c['name']
            raw=b''.join(volume.read_file("output/"+NAME+"/"+name+"/result.json"))
            assert obj==json.loads(raw) and obj['contract']==c
            dest=T/(name+'.json')
            assert not dest.exists() or dest.read_bytes()==raw
            dest.write_bytes(raw)
            (T/(name+'.sha256')).write_text(digest(dest))
            print('verified',name,obj['seconds'],digest(dest),flush=True)
        except Exception as exc:
            failures.append((c['name'],repr(exc)[:350]))
            print('failure',failures[-1],flush=True)
    assert not failures,failures
