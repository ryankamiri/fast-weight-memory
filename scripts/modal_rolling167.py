"""Ordered S and independent rolling passage KV. Study 167."""
from jaxtyping import Bool, Float, Int
from scripts.modal_arch166 import w,m,s,h,u,torch,modal,Path,json,time,F,digest
from scripts.modal_sweep166 import region
import random
DIR=w.DIR.parent/'167_rolling'
NAME='taal-167-rolling'
ROOT=w.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
image=w.image.add_local_file(DIR/'panels.json','/panels167.json')
nn=torch.nn

@torch.no_grad()
def prefill(model,x,width):
    if not width:return None
    # Never include the question. Keep compact copies, no views into full KV.
    cache=None
    for off in range(0,x.size(1),512):
        z=x[:,off:off+512]
        n=z.size(1)
        pos=torch.arange(off,off+n,device=x.device)
        mask=region(min(width,off)+n,width,x.device)[:,:,-n:,:]
        out=model.model(input_ids=z,attention_mask=mask,position_ids=pos[None],past_key_values=cache,use_cache=True)
        cache=out.past_key_values
        for layer in cache.layers:
            layer.keys=layer.keys[:,:,-width:].clone()
            layer.values=layer.values[:,:,-width:].clone()
    return [(l.keys,l.values) for l in cache.layers],x.size(1),width

def reader(model, mem, ids: Int[torch.Tensor, "B S"], state, cache, last):
    x: Float[torch.Tensor, "B S D_model"] = model.model.embed_tokens(ids)
    write=False
    route: Float[torch.Tensor, "B 1 S 1"] | None = s.bank.mix(mem,x,False) if state else None
    b,t=ids.shape
    pos: Int[torch.Tensor, "S"] = torch.arange(t,device=x.device)+(cache[1] if cache else 0)
    rope: tuple[Float[torch.Tensor, "1 S d_head"], Float[torch.Tensor, "1 S d_head"]] = (
        model.model.rotary_emb(x, pos[None])
    )
    mask: Bool[torch.Tensor, "S S_kv"] = (pos[:,None]>=pos[None,:]).repeat(1,2)
    new=[]
    for i,l in enumerate(model.model.layers):
        a=l.self_attn
        u: Float[torch.Tensor, "B S D_model"] = l.input_layernorm(x)
        raw: list[Float[torch.Tensor, "B S D_proj"]] = [p(u) for p in (a.q_proj,a.k_proj,a.v_proj)]
        def heads(z: Float[torch.Tensor, "B S D_proj"]) -> Float[torch.Tensor, "B h S d_head"]:
            return z.view(b, t, -1, a.head_dim).transpose(1, 2)
        q: Float[torch.Tensor, "B h_q S d_head"]
        k: Float[torch.Tensor, "B h_kv S_kv d_head"]
        v: Float[torch.Tensor, "B h_kv S_kv d_head"]
        q,k,v=map(heads,raw)
        q,k=s.mone.apply_rotary_pos_emb(a.q_norm(q),a.k_norm(k),*rope)
        if state is not None:
            h,unused=s.bank.layer(mem[i],u,raw,rope,state[i],a.head_dim,write,route)
            if write:new.append(s)
            else:
                mk: Float[torch.Tensor, "B h_kv S d_head"] = a.k_norm(heads(a.k_proj(h)))
                _,mk=s.mone.apply_rotary_pos_emb(mk,mk,*rope)
                k=torch.cat([k,mk],2)
                v=torch.cat([v,heads(a.v_proj(h))],2)
        if cache:
            past,_,width=cache
            pk,pv=past[i]
            n=pk.size(2)
            k=torch.cat([pk,k],2)
            v=torch.cat([pv,v],2)
            mask=region(n+t,width,x.device)[0,0,-t:]
            if state is not None:
                mask=torch.cat([mask,pos[:,None]>=pos[None,:]],1)
        copies=q.size(1)//k.size(1)
        y: Float[torch.Tensor, "B h_q S d_head"] = F.scaled_dot_product_attention(q,k.repeat_interleave(copies,1),v.repeat_interleave(copies,1),
            attn_mask=mask if k.size(2)>t else None,is_causal=k.size(2)==t,scale=a.scaling)
        x=x+a.o_proj(y.transpose(1,2).flatten(2))
        x=x+l.mlp(l.post_attention_layernorm(x))
    if write:return new
    y=model.model.norm(x[:,-last:])
    return model.lm_head(y+mem[0].head167(y)+getattr(mem[0],"bias167",0.)).float()

def setup(model,c):
    t=dict(family='fresh',path=c['path'],adaptive=False,runseed=c['seed'],random_code=True,decay=1.)
    mem,opt,cfg=w.setup(model,t,True)
    d=model.config.hidden_size
    head=nn.Sequential(nn.Linear(d,8,bias=False),nn.Linear(8,d,bias=False)).to(model.device)
    nn.init.zeros_(head[-1].weight)
    mem[0].head167=head
    opt.add_param_group(dict(params=list(head.parameters()),peak=.001))
    # All trained arms receive the same small output adapter.
    kind=c['controller']
    dim={'position':10,'token':14,'question':46,'constant':10,'none':0}[kind]
    if dim:
        net=nn.Linear(dim,1,bias=False) if dim==10 else nn.Sequential(nn.Linear(dim,32),nn.SiLU(),nn.Linear(32,1))
        nn.init.zeros_(net.weight if dim==10 else net[-1].weight)
        if dim>10:nn.init.zeros_(net[-1].bias)
        mem[0].stop167=net.to(model.device)
        opt.add_param_group(dict(params=list(net.parameters()),peak=.02,weight_decay=0.))
    if kind=='constant':
        mem[0].bias167=nn.Parameter(torch.zeros(d,device=model.device))
        opt.add_param_group(dict(params=[mem[0].bias167],peak=.01))
    return mem,opt,(cfg,t)

def encode(model,mem,ct,c,x,q):
    cfg,t=ct
    mat,banks=w.state(model,mem,cfg,t,x,q) if c['path']!='local' else (None,None)
    return mat,banks,prefill(model,x,c['width'])

def logits(model,mem,ct,c,st,q,prior,last):
    mat,banks,cache=st
    z=reader(model,mem,torch.cat([q,prior],1),banks,cache,last)
    end=prior.size(1)+1
    a=end-last
    if mat is not None and a<8:
        b=w.bonus(model,mem,ct[0],mat,q)[:,a:end]
        z=z+F.pad(b,(0,0,0,last-b.size(1)))
    kind=c['controller']
    if kind!='none':
        feat=torch.eye(10,device=q.device)[None,a:end]
        if kind in ['token','question']:
            vals,idx=z.detach().topk(2,-1)
            score=torch.cat([vals/20,(vals[:,:,:1]-vals[:,:,1:])/10,((idx[:,:,:1]>=15)&(idx[:,:,:1]<=24)).float()],-1)
            feat=torch.cat([feat,score],-1)
            if kind=='question':
                emb: Float[torch.Tensor, "B S D_model"] = model.model.embed_tokens(q)
                summary=F.rms_norm(emb,(emb.size(-1),)).mean(1)[:,:32]
                feat=torch.cat([feat,summary[:,None].expand(-1,last,-1)],-1)
        z=z.clone()
        z[:,:,c['eos']]+=64.*mem[0].stop167(feat).squeeze(-1)
    return z

def fit(model,c,data,p,commit):
    mem,opt,ct=setup(model,c)
    logs=[]
    checks={}
    for i,r in enumerate(data):
        factor=min(1.,(i+1)/12)*(.5 if i<len(data)*.75 else .15)*c['rate']
        for group in opt.param_groups:group['lr']=group['peak']*factor
        opt.zero_grad(set_to_none=True)
        x,q,y=[h.tensor(model,[r[f]]) for f in ['ctx','q','y']]
        st=encode(model,mem,ct,c,x,q)
        z=logits(model,mem,ct,c,st,q,y[:,:-1],y.size(1))
        losses=F.cross_entropy(z[0],y[0],reduction='none')
        loss: Float[torch.Tensor, ""] = losses.mean()
        loss.backward()
        norm: Float[torch.Tensor, ""] = nn.utils.clip_grad_norm_(mem.parameters(),1.,error_if_nonfinite=True)
        old=mem[0].head167[-1].weight.detach().clone()
        opt.step()
        logs.append(dict(step=i+1,loss=loss.item(),answer=losses[:-1].mean().item(),stop=losses[-1].item(),norm=norm.item(),delta=(old-mem[0].head167[-1].weight).abs().max().item()))
        if i<2 or (i+1)%32==0:print(c['name'],logs[-1],flush=True)
        del st,z,losses,loss
        if i+1 in (len(data)//2,len(data)):
            assert any(v['delta']>0 for v in logs)
            sha=h.save(p,c,mem,opt,logs,checks.copy())
            commit()
            ck=p/f'step{i+1}.pt'
            assert digest(ck)==sha and h.restore(ck,c,mem,opt)==(logs,checks)
            checks[str(i+1)]=sha
    opt.zero_grad(set_to_none=True)
    return mem,ct,logs,checks

@torch.no_grad()
def predict(model,mem,ct,c,r,tok,st=None):
    x,q=[h.tensor(model,[r[f]]) for f in ['ctx','q']]
    if st is None:st=encode(model,mem,ct,c,x,q)
    ids=[]
    stop=False
    for _ in range(10):
        z=logits(model,mem,ct,c,st,q,h.tensor(model,[ids]),1)[0,-1]
        assert z.isfinite().all()
        v=int(z.argmax())
        if v in [151643,c['eos']]:
            stop=True
            break
        ids.append(v)
    text=tok.decode(ids).strip()
    z=s.prior.grade(tok,'qa' if c['task']=='story' else 'niah',r,ids)
    if r.get('fmt'):z['hit']=text.startswith(r['gold'])
    return dict(z,stop=stop,finish=z['exact'] and stop)

def trainrows(c,ds,extra):
    if c['task']=='format':
        rows=extra['formats'].copy()
        random.Random(c['seed']).shuffle(rows)
        return rows[:c['steps']]
    schedule=w.plan(dict(family='fresh',arm='C' if c['task']=='story' else 'A',runseed=c['seed'],steps=c['steps']),ds['train'])
    return [ds['train'][k][j] for k,j in schedule]

def check(c):
    assert c['source']==digest(__file__) and c['width'] in (0,128) and c['steps']<=384
    assert c['name'].isalnum() or c['name'].replace('-','').isalnum()

@app.function(image=image,**dict(m.opts,timeout=4300,max_containers=12))
def run(c):
    check(c)
    start=time.monotonic()
    for f,key in [('/inputs159.json','data'),('/panels167.json','extra')]:assert digest(Path(f))==c[key]
    ds,extra=[json.loads(Path(v).read_text()) for v in ['/inputs159.json','/panels167.json']]
    tok=s.old.Tokenizer.from_file('/q3tok.json')
    model=u.load_model().eval().requires_grad_(False)
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    rows=trainrows(c,ds,extra)
    assert len(rows)==c['steps']
    mem,ct,logs,checks=fit(model,c,rows,p,s.base.artifacts.commit)
    train_seconds=time.monotonic()-start
    panels={'fit':rows[-8:]}
    if c['task']=='format':panels['format_dev']=extra['format_dev']
    else:
        for k,v in ds['test'].items():
            if k.startswith('qa' if c['task']=='story' else 'niah') and k.endswith(('1k','2k')):
                panels[k]=v[:8]
    ans={k:[predict(model,mem,ct,c,r,tok) for r in v] for k,v in panels.items()}
    obj=dict(contract=c,logs=logs,checks=checks,answers=ans,train_seconds=train_seconds,seconds=time.monotonic()-start,
             order=w.digest(rows),gpu=torch.cuda.get_device_name(),params=sum(p.numel() for p in mem.parameters() if p.requires_grad))
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
