"""Matched development fits. Fresh adapters only, with no parent checkpoint input."""
from scripts import modal_stress220 as source
from architectures.taal.qwen import memory_shapes as ms
from jaxtyping import Bool, Float, Int
from scripts.modal_stress220 import first,diag,attach,a,s,h,m,torch,json,time,digest,Path,modal,F,patch
from scripts import modal_length222 as data
NAME='taal-243-matched-pilots'
ROOT=a.ROOT.parent/NAME
T=source.T.parent/'242_group4'
app=modal.App(NAME,include_source=False)
image=source.parent.image.add_local_file(data.T/'stream.json','/words243.json').add_local_file(T.parent/'228_original/multi.json','/stories243.json')

def work(model,c,ds,p,commit):
    dev=model.device
    torch.manual_seed(17201)
    model.eval().requires_grad_(False)
    r=c['recipe']
    kind=c['arm']
    scale=c['scale']
    groups=[]
    def include(ps,lr):
        groups.append(dict(params=[v.requires_grad_(True) for v in ps],lr=lr*scale))
    if kind=='copy':
        mem,tmp,_=a.setup(model,r)
        for g in tmp.param_groups:
            active=[v for v in g['params'] if v.requires_grad]
            if active:include(active,g['lr'])
    elif kind!='full':
        base=dict(recipe=r,mode='V')
        mem,tmp,_=first.e.init(model,base)
        first.cap.widen(mem,tmp)
        first.w.add(model,mem,tmp,base)
        mem.eval().requires_grad_(False)
        vocab=mem[0].copy_path.vocab
        ad=diag.Adapter(vocab,mem[0].w,'address')
        head=mem[0].decode182.weight
        extra={'halt':torch.nn.Parameter(torch.zeros(head.shape[1]+9,device=dev))}
        include([head],.00015)
        include(ad.parameters(),.0003)
        include(extra.values(),.005)
        include([t for k,t in mem.named_parameters() if '.lora.' in k or k.split('.')[1] in ('initial','lr','decay','gate','scale','bias')],.00003)
        r=dict(r,controller='off')
        d=mem[0].w
    mods,handles=attach(model,dev)
    include(mods.parameters(),.00003)
    opt=torch.optim.AdamW(groups)
    params=[v for g in groups for v in g['params']]
    assert len(set(map(id,params)))==len(params)
    arm='binary'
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
            k=F.normalize(k+(0 if kind=="no-id" else .15)*loc[:,:,512*i:512*(i+1)],dim=-1)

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
            z: ms.HeadRead = F.normalize(
                l.address(raw + l.lora[0](u), 0) + (0 if kind == "no-id" else 0.15) * addr, dim=-1
            )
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
            halt=16*(F.normalize(x,dim=-1)@v[:-9]+v[-9:][torch.arange(size,device=dev).clamp(max=8)])
            scores[:,:,r['eos']]=-1e5
            if r['eos']==151645:scores[:,:,151643]=-1e5
            if not torch.is_grad_enabled():
                scores[:,:,r['eos']]=torch.where(halt>0,1e5,-1e5)
        return scores,aux,rep,y,mask,halt,x
    eos=r['eos']
    def predict(b,prior=None,encoded=None):
        nonlocal n
        n=len(b['rows'])
        row=b['rows'][0]
        if kind not in ('copy','full'):
            banks=encoded if encoded is not None else write([b])[0]
            logits,_,_,y,mask,halt,_=read([b],banks,[],prior)
            return logits,y,mask,halt
        q: Int[torch.Tensor, "R S_query"] = h.tensor(model,[t['q'] for t in b['rows']])
        L=max(len(t['y']) for t in b['rows'])
        y: Int[torch.Tensor, "R S_target"] = h.tensor(
            model, [t["y"] + [-100] * (L - len(t["y"])) for t in b["rows"]]
        )
        if prior is None:prior=y[:,:-1].clamp_min(0)
        x: Int[torch.Tensor, "B T"] = h.tensor(model,[b['ctx']])
        last=prior.size(1)+1
        if kind=='copy':
            mat=a.encode(model,mem,r,x)[0]
            z=a.logits(model,mem,r,(mat.expand(n,-1,-1,-1),None,None),q,prior,last)
        else:
            z=model(input_ids=torch.cat((x.expand(n,-1),q,prior),1),use_cache=False,logits_to_keep=last).logits.float()
        return z,y,y!=-100,None
    @torch.no_grad()
    def evaluate(rows):
        out=[]
        for b in rows:
            enc=write([b])[0] if kind not in ('copy','full') else None
            hits=[]
            for row in b['rows']:
                pred=[]
                for _ in range(9):
                    z=predict(dict(b,rows=[row]),torch.tensor([pred],device=dev,dtype=torch.long),enc)[0][0,-1]
                    assert z.isfinite().all()
                    pred.append(z.argmax().item())
                    if pred[-1] in (eos,151643):break
                hits.append([row['y'],pred])
            out.append(hits)
        return out
    logs=[]
    path=p/'resume.pt'
    if path.exists():
        st=torch.load(path,map_location='cpu',weights_only=True)
        assert st['contract']==c
        with torch.no_grad():
            for t,v in zip(params,st['params'],strict=True):t.copy_(v)
        opt.load_state_dict(st['opt'])
        logs=st['logs']
        del st
    for i in range(len(logs),c['steps']):
        b=ds['train'][i]
        opt.zero_grad(set_to_none=True)
        z,y,mask,halt=predict(b)
        if halt is None:loss=F.cross_entropy(z[mask],y[mask])
        else:
            valid=mask&(y!=eos)
            loss: Float[torch.Tensor, ""] = F.cross_entropy(
                z[valid], y[valid]
            ) + F.binary_cross_entropy_with_logits(halt[mask], (y[mask] == eos).float())
            loss=loss+.5*(F.softplus(1-halt[mask&(y==eos)])+F.softplus(1+halt.masked_fill(~valid,-torch.inf).max(1).values)).mean()
        loss.backward()
        norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        assert norm.item()>0
        watch=next(t for t in params if t.grad is not None and t.grad.abs().max().item()>0)
        old=watch.detach().clone()
        opt.step()
        assert not torch.equal(old,watch)
        del old
        logs.append([loss.item(),norm.item(),len(b['ctx']),len(b['rows'])])
        del loss,z,y,mask,halt
        if i<2 or (i+1)%48==0:print('update',c['name'],i+1,logs[-1],flush=True)
        if (i+1)%192==0 or i+1==c['steps']:
            torch.save(dict(contract=c,params=[v.detach() for v in params],opt=opt.state_dict(),logs=logs),p/'temp.pt')
            (p/'temp.pt').replace(path)
            commit()
    result=dict(contract=c,logs=logs,fit=evaluate(ds['tiny']),dev=evaluate(ds['dev']),sha=digest(path))
    for handle in handles:handle.remove()
    return result

def pilot(ds,bench):
    if bench=='word':
        items=[i for i,v in enumerate(ds['train']) if len(v['pos'])==4 and len(v['ctx'])==1024]
        tiny=[]
        for i in items:
            b=data.select(ds,i,1,'task-short')
            ys=[r['y'][:-1] for r in b['rows']]
            if len(set(map(len,ys)))!=1 or len(set(tuple(y) for y in ys))!=4:continue
            alt=b['ctx'].copy()
            for j,y in enumerate(ys):
                pos=[k for k in range(len(alt)) if b['ctx'][k:k+len(y)]==y]
                if len(pos)!=1:break
                alt[pos[0]:pos[0]+len(y)]=ys[(j+1)%4]
            else:
                tiny.extend([b,dict(ctx=alt,rows=[dict(r,y=ys[(j+1)%4]+[151645]) for j,r in enumerate(b['rows'])])])
            if len(tiny)==4:break
        dev=ds['final']['dev-multikey_1-1k'][:8]
        large=next(data.select(ds,i,1,'task-extended') for i,v in enumerate(ds['train']) if len(v['ext'])>=3900 and len(v['pos'])==4)
    else:
        def sample(row,key,shift):
            rooms=ds['rooms']
            remap=dict(zip(rooms,rooms[shift:]+rooms[:shift]))
            return dict(ctx=[remap.get(x,x) for x in row[key]],rows=[dict(q=row['q'],y=[remap.get(x,x) for x in row['y']])])
        tiny=[sample(row,'bare',shift) for row in ds['train']['qa1-1k'][:2] for shift in (0,1)]
        dev=[sample(row,'short',0) for row in ds['dev']['qa1-1k'][:16]]
        large=sample(ds['train']['qa1-2k'][0],'ctx',0)
    assert len(tiny)==4 and all(x['rows'][0]['y']!=y['rows'][0]['y'] for x,y in zip(tiny[::2],tiny[1::2]))
    return dict(train=[large]+(tiny*48)[:191],tiny=tiny,dev=dev)

def check(c):
    assert c['app']==NAME and c['source']==digest(__file__) and c['steps']==192
    assert c['arm'] in ['joint','direct','no-id','qwen','full','copy'] and c['scale'] in (.5,1.)
    assert c['name']==c['bench']+'-'+c['arm']+('-low' if c['scale']==.5 else '-high')
    assert c['bench'] in ['word','story'] and c['name']!='story-copy'
    assert c['data']==digest('/words243.json' if c['bench']=='word' else '/stories243.json') if Path('/words243.json').exists() else c['data']==digest(data.T/'stream.json' if c['bench']=='word' else T.parent/'228_original/multi.json')

@app.function(image=image,**dict(m.opts,gpu='A100-80GB',max_containers=22,timeout=1050))
def run(c):
    start=time.monotonic()
    check(c)
    p=ROOT/c['name']
    p.mkdir(exist_ok=True,parents=True)
    ds=pilot(json.loads(Path('/words243.json' if c['bench']=='word' else '/stories243.json').read_bytes()),c['bench'])
    result=work(a.b.load(c['recipe']),c,ds,p,s.base.artifacts.commit)
    result['seconds']=time.monotonic()-start
    (p/'result.json').write_text(json.dumps(result,allow_nan=False))
    s.base.artifacts.commit()
    return result
