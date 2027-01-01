"""Ordered S benchmark specialists, isolated development and confirmation."""
from scripts import modal_specialists154 as h
from jaxtyping import Float, Int
from scripts.modal_specialists154 import s,u,g,torch,json,modal,Path,F,time
import random,math
NAME='taal-156-primary'
DIR=h.DIR.parent/'156_primary'
ROOT=h.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
image=h.image.add_local_file(DIR/'rotated.json','/pilot156.json')
final_image=h.image.add_local_file(DIR/'confirm.json','/confirm156.json')
DATA=['8bd6748aef4a684df01922e6173651aaa50ea16141eee7ce92d692223612ff7d', '33b8201da4479e84f8c0a1d897aa0bb6be7a422c5e916e159c67dae4028b8466']
parents={'A':'a495b7aaec88cd5afce039cad3f9ee3327a076f01669c132d87f2980e14b041e','C':'b41be9e327683f0a6866ccc32dd8f9bc4d1e819a0d8cdac3672f8b8f73f30868'}
prior={x['arm']:x for x in [{'arm': 'A', 'sha': '08744c04640dda6dcecf8ddf89709b37e1ba7c95f7d6cb38b182ded7d7d3a496', 'parent': 'A-fast-extend/step288.pt'}, {'arm': 'C', 'sha': 'c06f6f72e706ed513af3001d4e3c56a20f109aca333997b62d54048603917be6', 'parent': 'C-pair-extend/step128.pt'}]}
def contract(name,policy,rate=.25,steps=96,parent=None,sha=None,offset=0,final=False,local=False,n=8):
    arm=name[0]
    assert arm in parents and (not final or not steps) and (not parent or sha)
    return dict(name=name,arm=arm,policy=policy,adaptive=arm=='C',decay=.25 if arm=='C' else 1.,
        source=s.base.digest(__file__),base=s.base.digest(h.__file__),model=s.files['model.safetensors'],
        limit=10,steps=steps,rate=rate,parent=parent or prior[arm]['parent'],sha=sha or prior[arm]['sha'],
        offset=offset,final=final,data=DATA[int(final)],local=local,n=n)
def schedule(c,train):
    seen={}
    out=[]
    for i in range(c['steps']):
        pol=c['policy']
        if c['arm']=='A':
            task=['single_1','single_2','multikey_1','multikey_2'][i//2%4]
            if pol!='balanced' and i//2%2==0:task='multikey_2'
            if pol in ['copy','dense']:task='multikey_2'
            if pol=='repair':task=['single_2','multikey_1','multikey_2','multikey_2'][i//2%4]
            k=f'niah_{task}-{1+i%2}k'
        else:
            types={'all':[1,2,3],'protect':[1,1,2,3,3],'recent':[1,1,2,3],'replay':[1],'qa2':[1,2,2,2],'mixed':[1,2,3,2],'even':[1,2],'qa3':[1,2,3,3],'short':[1,2,2,2],'qa2only':[2],'qa1heavy':[1,1,1,2]}
            j=types[pol][i%len(types[pol])]
            length=2 if j==3 or c.get('longonly') else 1 if pol=='short' else 1+(i//len(types[pol]))%2
            k=f'qa{j}-{length}k'
        index=(seen.get(k,0)+c['offset'])%len(train[k])
        seen[k]=seen.get(k,0)+1
        out.append((k,index))
    return out

def init(model,c,small=False):
    if c['policy']=='full':return None,None,None
    mem,opt,recipe=h.setup(model,c,True)
    if not small:
        path=(h.ROOT if c['sha']==parents[c['arm']] else h.ROOT.parent/'taal-155-ordered-specialists' if c['sha']==prior[c['arm']]['sha'] else ROOT)/c['parent']
        assert s.base.digest(path)==c['sha']
        ck=torch.load(path,map_location='cpu',weights_only=True)
        assert ck['contract']['arm']==c['arm']
        mem.load_state_dict(ck['mem'])
        opt.load_state_dict(ck['opt'])
    if c.get('freeze',False):
        mem.requires_grad_(False)
        mem[0].copy_path.requires_grad_(True)
        mem[0].gate_time.requires_grad_(True)
    for group in opt.param_groups:group['lr']=group['peak']*c['rate']
    cp=mem[0].copy_path
    cp.temp=c.get('temp',1.)
    if c.get('code')=='random':
        rng=torch.Generator(device=model.device).manual_seed(156)
        cp.address=F.normalize(torch.randn(cp.vocab.shape,device=model.device,generator=rng),dim=-1)
    elif c.get('code')=='center':
        cp.address=F.normalize(cp.vocab-cp.vocab.mean(0),dim=-1)
    else:cp.address=cp.vocab
    return mem,opt,recipe

# Group the independent copy windows for faster frozen host inference.
def offsets(model,cp,x,c):
    windows=[]
    for i in range(0,x.size(1),104):
        start=max(i-16,0)
        windows.append((i,start,x[:,start:i+112]))
    out=0.
    for base in range(0,len(windows),16):
        group=windows[base:base+16]
        length=max(v.size(1) for _,_,v in group)
        ids=torch.cat([F.pad(v,(0,length-v.size(1))) for _,_,v in group],0)
        scores,toks=cp.features(model,ids)
        scores=scores.clone()
        scores[:,:,0]=scores[:,:,0]*cp.temp
        for (i,start,v),score,tokens in zip(group,scores.split(x.size(0)),toks.split(x.size(0))):
            size=v.size(1)
            score,tokens=score[:,:size],tokens[:,:size]
            lo=max(i-start,1)
            hi=min(i-start+104,size)
            if hi<=lo:continue
            p: Int[torch.Tensor, "size"] = torch.arange(size,device=x.device)
            delta=p[lo:hi,None]-p[None,:]
            mask=(delta>=1)&(delta<=12)
            keys: Float[torch.Tensor, "B C D_addr"] = F.normalize(
                score[:, None, :, 0].masked_fill(~mask[None], -torch.inf).softmax(-1) @ cp.address[v], dim=-1
            )
            w=score[:,lo:hi,1:]
            if c.get('local',False):
                top=F.max_pool1d(w.transpose(1,2),17,stride=1,padding=8).transpose(1,2)
                weights=(w-top).exp()*w.sigmoid()
            else:weights=w.softmax(1)
            weight=c['decay']**((x.size(1)-1-start-p[lo:hi])/128.)
            shifted: Float[torch.Tensor, "B 8 C D_model"] = (
                F.pad(tokens, (0, 0, 0, 7)).unfold(1, 8, 1).permute(0, 3, 1, 2)[:, :, lo:hi]
            )
            out=out+(keys*weights*weight[None,:,None]).transpose(1,2)[:,None]@shifted
    return out

def copy_step(model,mem,opt,recipe,c,r):
    opt.zero_grad(set_to_none=True)
    cp=mem[0].copy_path
    mat=offsets(model,cp,h.tensor(model,[r['ctx']]),c)
    scores,tokens=cp.features(model,h.tensor(model,[r['q']]))
    addr=(scores[:,-24:,0]*cp.temp).softmax(1)[:,None]@cp.address[h.tensor(model,[r['q']])[:,-24:]]
    y=h.tensor(model,r['y'][:-1])
    vec=(addr[:,None]@mat[:,:len(y)]).squeeze(2)
    z=recipe['copy_gain']*cp.gain.detach().clamp(-2,2).exp()*(F.normalize(vec,dim=-1)@cp.vocab.T)
    loss: Float[torch.Tensor, ""] = F.cross_entropy(z[0],y)
    loss.backward()
    norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
        cp.where.parameters(), 1.0, error_if_nonfinite=True
    )
    before=cp.where.weight.detach().clone()
    opt.step()
    return dict(loss=loss.item(),answer=loss.item(),stop=None,grad=norm.item(),delta=(cp.where.weight-before).abs().max().item(),gate=None)

def rotate_step(model,mem,opt,recipe,c,r):
    # All six cyclic relabelings, or one hashed pair. No target enters the forward pass.
    rooms=[5163,50802,9780,14852,13551,13829]
    if model.config.vocab_size==256:rooms=[i%256 for i in rooms]
    opt.zero_grad(set_to_none=True)
    count=c['rotations']
    losses=[]
    gates=[]
    for z in range(0,count,2):
        batch=[]
        for rot in (z,z+1):
            shift=rot if count==6 else (0 if rot==0 else 1+r['ix']%5)
            sub={x:rooms[(j+shift)%6] for j,x in enumerate(rooms)}
            def mapped(a):return [sub.get(v,v) for v in a]
            start=r['boundary']
            batch.append((r['ctx'][:start]+mapped(r['ctx'][start:]),mapped(r['q']),mapped(r['y'])))
        x,q,y=[h.tensor(model,list(v)) for v in zip(*batch)]
        st,gate=g.state(model,mem,recipe,c,x,q)
        logits=s.read(model,mem,recipe,st,q,y[:,:-1],y.size(1))
        loss=F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction='none').view(2,-1)
        objective=loss.mean()
        if c.get('contrast'):
            # Compare each correct answer to its paired counterfactual, only for training.
            own=logits[:,0].gather(1,y[:,:1]).flatten()
            other=logits[:,0].gather(1,y.flip(0)[:,:1]).flatten()
            objective=objective+c['contrast']*F.softplus(other-own+1.).mean()
        (objective*2/count).backward()
        losses.append(loss.detach())
        gates.append(gate.detach())
        del st,gate,loss,logits
    norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
        mem.parameters(), 1.0, error_if_nonfinite=True
    )
    p=mem[0].copy_path.where.weight
    old=p.detach().clone()
    opt.step()
    values=torch.cat(losses)
    return dict(loss=values.mean().item(),answer=values[:,:-1].mean().item(),stop=values[:,-1].mean().item(),
                grad=norm.item(),delta=(p-old).abs().max().item(),gate=torch.cat(gates).mean().item())

def fit(model,mem,opt,recipe,c,data,p,commit):
    logs=[]
    fn=copy_step if c['policy']=='copy' else rotate_step if c.get('rotations') else h.update
    for i,(k,j) in enumerate(schedule(c,data['train'])):
        r=data['train'][k][j]
        row=fn(model,mem,opt,recipe,c,r)
        logs.append(dict(step=i+1,task=k,ix=r['ix'],**row))
        if i%24==0 or i+1==c['steps']:print(c['name'],logs[-1],flush=True)
        if i+1 in (c['steps']//2,c['steps']):
            assert any(z['delta']>0 for z in logs)
            sha=h.save(p,c,mem,opt,logs,{})
            commit()
            h.restore(p/f'step{i+1}.pt',c,mem,opt)
    return logs,sha

def panel(c,dev):
    return {k:(v if c['final'] else v[:c['n'] if k.endswith(('1k','2k')) else max(2,c['n']//4)]) for k,v in dev.items() if k.startswith('niah')==(c['arm']=='A')}

def generate(model,mem,c,x,q,mode,st=None,limit=10):
    ids=lambda a:torch.tensor([a],device=model.device)
    question=ids(q)
    if mode=='full':
        inp=ids(x+q)
        cache=None
    else:
        mat,banks=st
        if mode=='banks':mat=None
        if mode=='copy':banks=None
        if mat is not None:
            cp=mem[0].copy_path
            scores,tokens=cp.features(model,question)
            addr=(scores[:,-24:,0]*cp.temp).softmax(1)[:,None]@cp.address[question[:,-24:]]
            v=(addr[:,None]@mat).squeeze(2)
            boost=c['copy_gain']*cp.gain.clamp(-2,2).exp()*(F.normalize(v,dim=-1)@cp.vocab.T)
    gen=[]
    for j in range(limit):
        if mode=='full':
            a=model(input_ids=inp,past_key_values=cache,use_cache=True,logits_to_keep=1)
            cache=a.past_key_values
            z=a.logits[:,-1]
        else:
            z=s.segment(model,mem,ids(q+gen),banks)[:,-1]
            if mat is not None and j<8:z=z+boost[:,j]
        assert z.isfinite().all()
        token=int(z.argmax())
        if token in [151643,151645]:return gen,True
        gen.append(token)
        if mode=='full':inp=ids([token])
    return gen,False

def execute(c,final):
    start=time.monotonic()
    assert final==c['final'] and c['source']==s.base.digest(__file__) and c['base']==s.base.digest(h.__file__)
    src=Path('/confirm156.json' if final else '/pilot156.json')
    assert s.base.digest(src)==c['data']==DATA[int(final)]
    data=json.loads(src.read_text())
    model=u.load_model().eval().requires_grad_(False)
    mem,opt,recipe=init(model,c)
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    tok=s.old.Tokenizer.from_file('/q3tok.json')
    g.b.offsets=offsets
    u.generate=generate
    logs,sha=[],None
    if c['steps']:logs,sha=fit(model,mem,opt,recipe,c,data,p,s.base.artifacts.commit)
    seconds=time.monotonic()-start
    answers=h.evaluate(model,mem,recipe,c,tok,panel(c,data if final else data['dev']))
    obj=dict(contract=c,logs=logs,sha=sha,answers=answers,seconds=time.monotonic()-start,train_seconds=seconds)
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj

opts=dict(cpu=3,memory=24576,gpu='A100-40GB',timeout=2600,volumes=s.old.core.volumes,retries=0,max_containers=10,single_use_containers=True)
@app.function(image=image,**opts)
def pilot(c):return execute(c,False)
@app.function(image=final_image,**opts)
def verify(c):return execute(c,True)
