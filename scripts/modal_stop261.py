"""EOS versus a binary stopping head prior to specialist training, with a fresh pair."""
import hashlib
from unittest.mock import patch

from architectures.taal.qwen import memory_shapes as ms
from jaxtyping import Bool, Float, Int
from scripts.modal_nouns217 import first,prev,a,s,h,m,torch,json,time,digest,Path,modal,F,diag,attach,origin,parent

NAME='conam-261-stop-before-specialization'
ARMS={'fresh-eos':(True,0),'fresh-binary':(True,16),
      'prebinary-eos':(False,0),'prebinary-binary':(False,16)}
ROOT=parent.ROOT.parent/NAME
T=parent.T.parent/'261_stop_origins'
app=modal.App(NAME,include_source=False)
image=parent.image.add_local_file(T/'data.json','/stream261.json')

def fingerprint(values):
    result=hashlib.sha256()
    for t in values:
        result.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return result.hexdigest()

def work(model,c,ds,ck,pilot,p,commit):
    ref=origin(c)
    dev=model.device
    torch.manual_seed(c['seed'])
    model.eval().requires_grad_(False)
    if c['fresh']:
        assert ck is None and pilot is None
        r=ref['origin']['origin']['recipe']
        base=dict(recipe=r,mode='V')
        mem,tmp,history=first.e.init(model,base)
        assert not history
        first.cap.widen(mem,tmp)
        first.w.add(model,mem,tmp,base)
        mem.eval().requires_grad_(False)
        del tmp
        state=None
    else:
        mem,r=first.setup(model,ref,ck)
        assert digest(pilot)==c['pilot']
        state=torch.load(pilot,map_location='cpu',weights_only=True)
        assert state['contract']==c['parent'] and 'extra' not in state
        assert torch.equal(state['head'],state['stop'])
    r=dict(r,controller='off')
    vocab: Float[torch.Tensor, "vocab_size D_model"] = mem[0].copy_path.vocab
    ad=diag.Adapter(vocab,mem[0].w,'address')
    head: Float[torch.Tensor, "D_model H*d_m"] = torch.nn.Parameter(mem[0].decode182.weight.detach().clone())
    opt=torch.optim.AdamW([head],lr=.0005)
    opt.add_param_group(dict(params=list(ad.parameters()),lr=.00015))
    if state is not None:
        ad.load_state_dict(state['adapter'])
        with torch.no_grad():head.copy_(state['head'])
        opt.load_state_dict(state['opt'])
        assert all('exp_avg_sq' in x for x in opt.state.values())
        assert int(opt.state[head]['step'])==c['offset']
    del state
    offset=c['offset']
    extra=torch.nn.ParameterDict(dict(halt=torch.nn.Parameter(torch.zeros(head.shape[1]+9,device=dev))))
    opt.add_param_group(dict(params=list(extra.parameters()),lr=.005))
    changed={}
    def add(subset,rate):
        assert subset and not (set(changed)&set(subset))
        changed.update(subset)
        opt.add_param_group(dict(params=[t.requires_grad_(True) for t in subset.values()],lr=rate))
    add({k:t for k,t in mem.named_parameters() if '.lora.' in k},.000025 if c['fresh'] else .00003)
    add({k:t for k,t in mem.named_parameters() if k.split('.')[1] in ('initial','lr','decay','gate','scale','bias')},
        .0005 if c['fresh'] else .00003)
    torch.manual_seed(209)
    mods,handles=attach(model,dev)
    add({'qwen.'+k:t for k,t in mods.named_parameters()},.000015 if c['fresh'] else .00003)
    params=[t for group in opt.param_groups for t in group['params']]
    assert len(set(map(id,params)))==len(params)
    if len(mem)==28:assert [len(group['params']) for group in opt.param_groups]==[1,3,1,168,280,112]
    assert not any(t.requires_grad for t in model.parameters())
    assert r['path']=='neural' and not r['width'] and r['chunk']==512 and r['inject']=='kv'
    for par in params:par.requires_grad_(True)
    initial=fingerprint(params)
    d=mem[0].w
    n=1
    gain=c['gain']
    arm='binary' if gain else 'eos'
    rates=[g['lr'] for g in opt.param_groups]
    def digest_row(b):
        return hashlib.sha256(json.dumps([b['ctx'],b['rows'][0]],sort_keys=True).encode()).hexdigest()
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
                                identity=digest_row(b),
                                raw=content.argmax(-1).tolist(),margin=margin.tolist()))
        return outputs
    def check_panel(items):
        outcomes=evaluate(items)
        return dict(hits=sum(q['pred']==b['rows'][0]['y'] for q,b in zip(outcomes,items)),out=outcomes)
    def save():
        torch.save(dict(contract=c,initial=initial,updates=len(logs),rng=torch.get_rng_state(),
                        head=head.detach(),adapter=ad.state_dict(),extra=extra.state_dict(),
                        changed={k:t.detach() for k,t in changed.items()},opt=opt.state_dict(),
                        logs=logs,checks=checks),p/'temp.pt')
        (p/'temp.pt').replace(path)
        commit()
    def restore():
        saved=torch.load(path,map_location='cpu',weights_only=True)
        assert saved['contract']==c and saved['updates']==len(saved['logs']) and saved['initial']==initial
        with torch.no_grad():
            for k,v in changed.items():v.copy_(saved['changed'][k])
            ad.load_state_dict(saved['adapter'])
            extra.load_state_dict(saved['extra'])
            head.copy_(saved['head'])
        opt.load_state_dict(saved['opt'])
        torch.set_rng_state(saved['rng'])
        return saved['logs'],saved['checks']
    path=p/'resume.pt'
    logs=[];checks={}
    if path.exists():
        logs,checks=restore()
    assert len(ds['fit'])==c['steps']
    print('start',c['name'],offset,gain,'steps',len(logs),'rates',[g['lr'] for g in opt.param_groups],flush=True)
    for i in range(len(logs),c['steps']):
        for idx,g in enumerate(opt.param_groups):
            g['lr']=rates[idx]*(min((i+1)/12.,1.) if c['fresh'] and idx in (0,3,4) else 1.)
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
        if i<2 or (i+1)%48==0:print('update',c['name'],logs[-1],flush=True)
        if i+1 in c['milestones']:
            checks[str(i+1)]={k:check_panel(ds[k]) for k in ('dev','probe')}
            print('check',c['name'],i+1,[v['hits'] for v in checks[str(i+1)].values()],flush=True)
            if i+1==c['mid']:
                checks[str(i+1)]['single']=check_panel(ds['single'])
            save()
    assert len(logs)==c['steps'] and max(row[4] for row in logs)>0
    assert all(torch.isfinite(x).all() for x in params)
    logs,checks=restore()
    assert check_panel(ds['dev'][:1])['out']==checks[str(c['steps'])]['dev']['out'][:1]
    assert int(opt.state[head]['step'])==offset+c['steps']
    out={k:check_panel(ds[k]) for k in ('single','cross','external')}
    if not c['fresh']:assert digest(pilot)==c['pilot'] and digest(ck)==ref['sha']
    for hook in handles:hook.remove()
    return dict(contract=c,initial=initial,final=fingerprint(params),logs=logs,checks=checks,out=out,sha=digest(path),
                offset=offset,device=str(dev),rates=[g['lr'] for g in opt.param_groups],
                gpu=torch.cuda.get_device_name() if dev.type=='cuda' else 'cpu')


def check(c):
    assert c['source']==digest(__file__) and c['app']==NAME and c['steps']==768
    assert (c['fresh'],c['gain'])==ARMS[c['name']] and c['seed']==17201
    assert c['offset']==(0 if c['fresh'] else 1856)
    assert c['milestones']==[192,384,576,768] and c['mid']==384
    assert c['parent']['name']=='order-reversal'
    assert c['pilot']==(None if c['fresh'] else '94de19fe30bda8750de610151642a8ad2940f4069e71d0bb6409da04cdf21fca')
    assert c['data']==digest('/stream261.json' if Path('/stream261.json').exists() else T/'data.json')

@app.function(image=image,**dict(m.opts,gpu='A100',max_containers=4,timeout=1200,retries=0,scaledown_window=5))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    assert digest('/stream261.json')==c['data']
    ds=json.loads(Path('/stream261.json').read_bytes())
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
    ck=None if c['fresh'] else prev.ROOT/ref['origin']['name']/'step576.pt'
    pilot=None if c['fresh'] else ROOT.parent/par['app']/par['name']/'step1856.pt'
    obj=work(a.b.load(ref['origin']['origin']['recipe']),c,ds,ck,pilot,folder,s.base.artifacts.commit)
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
    assert len(jobs)==4 and set(x['name'] for x in jobs)==set(ARMS)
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
            obj=call.get(timeout=1450)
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
