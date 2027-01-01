"""Matched benchmark fits. Fresh adapters only, with no parent checkpoint input."""
from scripts import modal_stress220 as source
from architectures.taal.qwen import memory_shapes as ms
from jaxtyping import Bool, Float, Int
from scripts.modal_stress220 import first,diag,attach,a,s,h,m,torch,json,time,digest,Path,modal,F,patch
from scripts import modal_length222 as data
NAME='taal-244-matched-training'
ROOT=a.ROOT.parent/NAME
T=source.T.parent/'242_group4'
app=modal.App(NAME,include_source=False)
image=source.parent.image.add_local_file(T/'layouts.json','/words244.json').add_local_file(T.parent/'228_original/multi.json','/stories244.json')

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
    if not path.exists() and c.get('prev'):
        import shutil
        parent=ROOT/c['prev']/'resume.pt'
        assert digest(parent)==c['parent_hash']
        shutil.copyfile(parent,p/'temp.pt')
        (p/'temp.pt').replace(path)
    if path.exists():
        st=torch.load(path,map_location='cpu',weights_only=True)
        if st['contract']!=c:
            assert c.get('prev')==st['contract']['name'] and len(st['logs'])==c['start']
            for k in ['arm','scale','data','recipe','source','bench']:assert st['contract'][k]==c[k]
        with torch.no_grad():
            for t,v in zip(params,st['params'],strict=True):t.copy_(v)
        opt.load_state_dict(st['opt'])
        logs=st['logs']
        torch.set_rng_state(st['cpu'])
        if dev.type=='cuda':torch.cuda.set_rng_state(st['cuda'])
        assert max(int(v['step']) for v in opt.state.values())==len(logs)
        del st
    assert len(logs)>=c.get('start',0)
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
            torch.save(dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state() if dev.type=="cuda" else None,contract=c,params=[v.detach() for v in params],opt=opt.state_dict(),logs=logs),p/'temp.pt')
            (p/'temp.pt').replace(path)
            commit()
    result=dict(contract=c,logs=logs,fit=evaluate(ds['tiny']),dev=evaluate(ds['dev']),sha=digest(path))
    for handle in handles:handle.remove()
    return result

import random
STAGES=[288,864,1344,1824,2448,2736]
def dataset(ds,c):
    end=c['steps']
    if c['bench']=='word':
        train=[data.select(ds,i,1,'task-extended') for i in range(end)]
        dev=ds['final']['dev-multikey_1-1k'][:8]+ds['final']['dev-multikey_1-2k'][:8]
    else:
        rng=random.Random(244)
        train=[]
        for i in range(end):
            task='qa2' if i>=2448 and i%3 else 'qa1'
            row=rng.choice(ds['train'][task+('-1k' if i%2 else '-2k')])
            if i<288: form='bare'
            elif i<1344:form='short'
            elif i<1824:form=rng.choice(['gap64','gap192','gap300'])
            else:form='ctx'
            rooms=ds['rooms'].copy()
            rng.shuffle(rooms)
            remap=dict(zip(ds['rooms'],rooms))
            ctx=[remap.get(x,x) for x in row[form]]
            rows=[dict(q=row['q'],y=[remap.get(x,x) for x in row['y']])]
            train.append(dict(ctx=ctx,rows=rows))
        form={288:'bare',864:'short',1344:'short',1824:'gap192'}.get(end,'ctx')
        dev=[]
        for k in ['qa1-1k','qa1-2k']:
            items=[r for r in ds['dev'][k] if end!=1344 or r['rep']]
            assert len(items)>=8
            dev.extend(dict(ctx=row[form],rows=[dict(q=row['q'],y=row['y'])]) for row in items[:32])
    return dict(train=train,tiny=train[-8:],dev=dev)

def check(c):
    assert c['app']==NAME and c['source']==digest(__file__)
    stages=STAGES if c['bench']=='story' else list(range(864,5185,864))
    assert c['steps'] in stages and c['start']==([0]+stages)[stages.index(c['steps'])]
    prefix=c['bench']+'-'+c['arm']+'-'
    assert c['arm'] in ['joint','direct','no-id','qwen','full','copy'] and c['bench'] in ('word','story')
    assert c['name']==prefix+str(c['steps'])
    if c['start']:assert c['prev']==prefix+str(c['start']) and len(c['parent_hash'])==64
    assert c['scale'] in [.5,1.] and c['recipe']['host']=='q3'

@app.function(image=image,**dict(m.opts,gpu='A100-80GB',max_containers=11,timeout=3300))
def run(c):
    start=time.monotonic()
    check(c)
    s.base.artifacts.reload()
    path='/words244.json' if c['bench']=='word' else '/stories244.json'
    assert c['data']==digest(path)
    ds=dataset(json.loads(Path(path).read_bytes()),c)
    p=ROOT/c['name']
    p.mkdir(exist_ok=True,parents=True)
    result=work(a.b.load(c['recipe']),c,ds,p,s.base.artifacts.commit)
    result['seconds']=time.monotonic()-start
    (p/'result.json').write_text(json.dumps(result,allow_nan=False))
    s.base.artifacts.commit()
    return result
