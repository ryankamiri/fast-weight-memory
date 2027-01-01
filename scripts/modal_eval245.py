"""Matched benchmark fits. Fresh adapters only, with no parent checkpoint input."""
from scripts import modal_stress220 as source
from architectures.taal.qwen import memory_shapes as ms
from jaxtyping import Bool, Float, Int
from scripts.modal_stress220 import first,diag,attach,a,s,h,m,torch,json,time,digest,Path,modal,F,patch
from scripts import modal_length222 as data
from scripts import modal_training244 as fit,modal_controls219 as ctrl
from scripts.modal_controls219 import size,now,region
import copy
NAME='taal-245-confirm-mechanism'
T=fit.T
ROOT=a.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
image=source.parent.image
for file in ('reserve','final','all','probes','edits'):
    image=image.add_local_file(T/(file+'.json'),'/'+file+'245.json')

@torch.no_grad()
def reader(model,c,state,ck=None):
    dev=model.device
    torch.manual_seed(227 if c.get('fresh') and c['format']=='archive' else 17201)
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
    elif kind not in ('full','rolling-512'):
        base=source.origin(c['parent'])['origin']['origin'] if c['format']=='archive' else dict(recipe=r,mode='V')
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
    if c['format']=='base':
        return None,None,None
    if c['format']=='copy':
        h.restore(ck,c['parent'],mem,tmp)
        return mem,None,None
    mods,handles=attach(model,dev)
    include(mods.parameters(),.00003)
    opt=torch.optim.AdamW(groups)
    params=[v for g in groups for v in g['params']]
    assert len(set(map(id,params)))==len(params)
    if c['format']=='fresh':
        assert state['contract']==c['parent']
        for v,x in zip(params,state['params'],strict=True):v.copy_(x)
    else:
        assert state['contract']==c['parent']
        if not c['fresh']:
            mem,r=first.setup(model,source.origin(c['parent']),ck)
            r=dict(r,controller='off')
        mapping=dict(mem.named_parameters())
        mapping.update({'qwen.'+k:t for k,t in mods.named_parameters()})
        for k,v in state['changed'].items():mapping[k].copy_(v)
        head=state['head'].to(dev)
        ad.load_state_dict(state['adapter'])
        extra['halt'].copy_(state['extra']['halt'])
    if kind in ('full','copy'):return mem if kind=='copy' else None,None,None
    if c.get('seven'):
        for i,l in enumerate(mem):l.active=i//7==(2 if c['bench']=='word' else 3)
    active=sum(l.active for l in mem)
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
            i=count//active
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
        assert count==active*((ids.size(1)+511)//512) and cache is None
        return [w or () for w in banks]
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
            val: ms.HeadRead = apply(w) if w else a.read(z,init)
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

    def ask(banks,q,pred):
        row=dict(q=q,y=[eos])
        return read([dict(rows=[row])],banks,[],h.tensor(model,[pred]) if pred else torch.empty((1,0),device=dev,dtype=torch.long))[0][0,-1]
    return mem,write,ask

def trim(cache,win):
    if win:
        for l in cache.layers:
            l.keys=l.keys[:,:,-win:].clone()
            l.values=l.values[:,:,-win:].clone()
    return cache

@torch.no_grad()
def run_panel(model,c,inputs,state=None,ck=None):
    mem,write,ask=reader(model,c,state,ck)
    dev=model.device
    win=512 if c['arm']=='rolling-512' else None
    cap=9 if c['bench']=='word' else 32
    recipe=c['recipe']
    eos=recipe['eos']
    def encode(b):
        if write:return write([b])
        x: Int[torch.Tensor, "B T"] = h.tensor(model,[b['ctx']])
        if mem is not None:return a.encode(model,mem,recipe,x)[0]
        cache=None
        for i in range(0,x.size(1),512):
            part=x[:,i:i+512]
            pos=torch.arange(i,i+part.size(1),device=dev)[None]
            mask: Bool[torch.Tensor, "1 1 S S_kv"] | None = (
                region(min(win, i) + part.size(1), win, dev)[:, :, -part.size(1) :] if win else None
            )
            cache=trim(model.model(input_ids=part,past_key_values=cache,position_ids=pos,attention_mask=mask,use_cache=True).past_key_values,win)
        return cache
    def decode(st,b,row):
        pred=[]
        q: Int[torch.Tensor, "R S_query"] = h.tensor(model,[row['q']])
        t0=now(dev)
        cache=copy.deepcopy(st) if mem is None else None
        tc=now(dev)
        for j in range(cap):
            if write:z=ask(st,row['q'],pred)
            elif mem is not None:
                prior=torch.tensor([pred],device=dev,dtype=torch.long)
                z=a.logits(model,mem,recipe,(st,None,None),q,prior,1)[0,-1]
            else:
                cur=q if not j else h.tensor(model,[pred[-1:]])
                off=len(b['ctx'])+(q.size(1)+j-1 if j else 0)
                pos: Int[torch.Tensor, "1 S"] = torch.arange(off,off+cur.size(1),device=dev)[None]
                mask: Bool[torch.Tensor, "1 1 S S_kv"] | None = (
                    region(cache.get_seq_length() + cur.size(1), win, dev)[:, :, -cur.size(1) :]
                    if win
                    else None
                )
                o=model(input_ids=cur,past_key_values=cache,position_ids=pos,attention_mask=mask,use_cache=True,logits_to_keep=1)
                cache=trim(o.past_key_values,win)
                z=o.logits[0,-1]
            assert torch.isfinite(z).all()
            pred.append(int(z.argmax()))
            if j==0:first=now(dev)
            if pred[-1] in (151643,eos):break
        return dict(ids=pred,first=first-t0,clone=tc-t0,total=now(dev)-t0)
    out=[]
    for i,b in enumerate(inputs):
        if dev.type=='cuda':torch.cuda.reset_peak_memory_stats()
        t0=now(dev)
        st=encode(b)
        pre=now(dev)-t0
        rows=[decode(st,b,row) for row in b['rows']]
        if i==0 and len(rows)>1:assert rows[0]['ids']==decode(st,b,b['rows'][0])['ids']
        nb=size(st) if mem is not None else sum(size((l.keys,l.values)) for l in st.layers)
        record=dict(key=b['key'],pred=rows,bytes=nb,prefill=pre,peak=torch.cuda.max_memory_allocated() if dev.type=='cuda' else 0)
        if 'pair' in b:
            donor=encode(b['pair'])
            record['paired']=[decode(donor,b,r)['ids'] for r in b['rows']]
            record['swap']=[]
            for block in range(4):
                lo=block*7
                for donorblock in [donor,[()]*len(st),st]:
                    patchstate=st[:lo]+donorblock[lo:lo+7]+st[lo+7:]
                    record['swap'].append([decode(patchstate,b,r)['ids'] for r in b['rows']])
        if 'early' in b:
            early=encode(dict(ctx=b['ctx'][:b['early']]))
            record['early']=[decode(early,b,r)['ids'] for r in b['rows']]
            if 'probe' in b:
                def project(x):
                    return torch.cat([v.flatten()[::max(1,v.numel()//128)][:128] for layer in x for v in layer]).float()
                record['feat']=torch.stack([project(early),project(st)]).cpu()
        out.append(record)
        del st
        if i==0 or i%64==63:print('scored',c['name'],i+1,flush=True)
    return out

def probe(rows,cases):
    # Fit separate ridge solutions conditioned on the queried key.
    x=torch.stack([row.pop('feat') for row in rows]).double().cpu()
    keys,y,other,alt=torch.tensor([b['probe'] for b in cases]).T
    labels=F.one_hot(y,4).double()
    result={}
    for start in range(2):
        center=x[:512,start].mean(0)
        scale=x[:512,start].std(0).clamp_min(1e-7)
        z=F.normalize((x-center)/scale,dim=-1)
        train=z[:512,start]
        k=(train@train.T)*(keys[:512,None]==keys[None,:512])
        def kernel(vec,q):
            return (vec@train.T)*(q[:,None]==keys[None,:512])
        ys=labels[:512]
        val=kernel(z[512:640,start],keys[512:640])
        solutions=[]
        for reg in (.01,.1,1.,10.):
            w=torch.linalg.solve(k+reg*torch.eye(512),ys)
            acc=int(((val@w).argmax(1)==y[512:640]).sum())
            solutions.append((acc,reg,w))
        acc,reg,w=max(solutions,key=lambda a:a[:2])
        for end in range(start,2):
            test=z[640:,end]
            q=keys[640:]
            feature=kernel(test,q)
            pred=(feature@w).argmax(1)
            shuffled=(kernel(test.roll(5,0),q)@w).argmax(1)
            wrong=(kernel(test,other[640:])@w).argmax(1)
            result[str(start)+str(end)]=dict(reg=reg,val=acc,pred=pred.tolist(),correct=int((pred==y[640:]).sum()),shuffled=int((shuffled==y[640:]).sum()),wrong_key=int((wrong==y[640:]).sum()),other_correct=int((wrong==alt[640:]).sum()),query_only=int((torch.stack([ys[keys[:512]==q0].sum(0).argmax() for q0 in q])==y[640:]).sum()))
    return result

def panel(c,loader):
    name=c['panel']
    if name=='words':
        out=[]
        for file in ['all','final']:
            for key,group in loader(file).items():
                if file=='final' and key.startswith('multi'):continue
                for i,b in enumerate(group):
                    if i%4==c['part']:out.append(dict(b,key=[key,i]))
        return out
    if name=='stories':
        return [dict(ctx=b['ctx'],rows=[dict(q=b['q'])],key=[k,i]) for k,bs in loader('reserve').items() for i,b in enumerate(bs)]
    if name=='shortcut':
        return [dict(b,key=[task]+b['key']) for task,bs in loader('edits').items() if task in ('ownership','time') for b in bs]
    if name in ('density','edits'):return loader('edits')[name]
    return loader('probes')[c['bench']+name]

def check(c):
    assert c['source']==digest(__file__) and c['app']==NAME
    assert c['name'].replace('-','').isalnum()
    assert c['panel'] in ('words','stories','shortcut','density','edits','probe','swap','writes')
    assert c['format'] in ('archive','fresh','base','copy')
    if c['format']!='base':assert len(c['sha'])==64
    assert c['part'] in range(4)
    assert c['bench'] in ('word','story')

@app.function(image=image,**dict(m.opts,gpu='A100-80GB',max_containers=24,timeout=2350))
def run(c):
    start=time.monotonic()
    check(c)
    s.base.artifacts.reload()
    def load(file):
        f=Path('/'+file+'245.json')
        assert digest(f)==c['data'][file]
        return json.loads(f.read_bytes())
    inputs=panel(c,load)
    state=ck=None
    if c['format']!='base':
        par=c['parent']
        parent=ROOT.parent/par['app']/par['name']
        if c['format']=='copy':
            ck=parent/f"step{par['steps']}.pt"
            assert digest(ck)==c['sha']
        else:
            assert digest(parent/'resume.pt')==c['sha']
            state=torch.load(parent/'resume.pt',map_location='cpu',weights_only=True)
            state.pop('opt',None)
            if c['format']=='archive' and not c['fresh']:
                ck=source.prev.ROOT/source.origin(par)['origin']['name']/'step576.pt'
    print('verified inputs',c['name'],len(inputs),flush=True)
    model=a.b.load(c['recipe'])
    rows=run_panel(model,c,inputs,state,ck)
    stats=probe(rows,inputs) if c['panel']=='probe' else None
    result=dict(contract=c,out=rows,probe=stats,seconds=time.monotonic()-start,device=torch.cuda.get_device_name(),dtype=str(model.dtype))
    folder=ROOT/c['name']
    folder.mkdir(exist_ok=True,parents=True)
    (folder/'result.json').write_text(json.dumps(result,allow_nan=False))
    s.base.artifacts.commit()
    return result
