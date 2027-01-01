"""Ordered S and independent rolling passage KV. Study 170."""
from jaxtyping import Bool, Float, Int
from scripts.modal_arch166 import w,m,s,h,u,torch,modal,Path,json,time,F,digest
from scripts.modal_sweep166 import region
import random
DIR=w.DIR.parent/'170_icml'
NAME='taal-170-icml'
ROOT=w.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
image=w.image.add_local_file(DIR/'data.json','/data170.json')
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
            if hasattr(mem[i],'penalty'):
                mask=mask.to(q.dtype).masked_fill(~mask,-torch.inf).masked_fill(mask,0.)
                bias=-F.softplus(mem[i].penalty)[:,None,None]
                mask=mask[None]+F.pad(bias.expand(-1,t,n),(0,mask.shape[-1]-n))
            if hasattr(mem[i],'prompt'):
                ak,av=mem[i].prompt.unbind()
                k=torch.cat([k,ak.unsqueeze(0).expand(b,-1,-1,-1)],2)
                v=torch.cat([v,av.unsqueeze(0).expand(b,-1,-1,-1)],2)
                mask=F.pad(mask,(0,ak.shape[1]),value=True)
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
    if c['host']=='q25':
        torch.manual_seed(c['seed'])
        cfg=u.w.config('one-paired')
        mem=nn.ModuleList([nn.Module() for l in model.model.layers])
        cp=s.copy.Copy(model)
        mem[0].copy_path=cp
        cp.address=F.normalize(torch.randn(cp.vocab.shape,device=model.device,generator=torch.Generator(device=model.device).manual_seed(c['seed'])),dim=-1)
        cp.temp=1.
        opt=torch.optim.AdamW([dict(params=list(cp.parameters()),peak=cfg['lr'])],betas=(.9,.95),weight_decay=.1)
    else:
        mem,opt,cfg=w.setup(model,t,True)
    if c['dim']:
        cp=mem[0].copy_path
        cp.address=F.normalize(cp.address[:,:c['dim']].contiguous(),dim=-1)
    if c['arm']=='mone':
        for layer in mem:layer.cfg.update(delta=False,clean=False)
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
    extra=[]
    for layer,block in zip(mem,model.model.layers):
        att=block.self_attn
        if c['arm']=='gate':
            layer.penalty=nn.Parameter(torch.zeros(att.q_proj.out_features//att.head_dim,device=model.device))
            extra.append(layer.penalty)
        if c['arm']=='static':
            layer.prompt=nn.Parameter(torch.randn(2,att.k_proj.out_features//att.head_dim,4,att.head_dim,device=model.device)*.05)
            extra.append(layer.prompt)
    if extra:opt.add_param_group(dict(params=extra,peak=.03,weight_decay=0.))
    return mem,opt,(cfg,t)

def encode(model,mem,ct,c,x,q):
    cfg,t=ct
    if c['arm']=='mone':
        return None,[(v,None) for v,mu in s.mone.encode(model,mem,x,128)],None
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

from scripts import modal_confirm167 as ref,modal_mone128 as q25
import math,re
from collections import Counter
def check(c):
    assert c['source']==digest(__file__) and c['name'].replace('-','').isalnum()
    assert c['steps'] in [0,192,256] and c['width'] in [0,128]
    assert c['host']=='q3' or c['arm'] in ['copy','full']
    assert c['width'] or c['arm'] not in ['gate','static']
def load(c):
    if c['host']=='q3':return u.load_model().eval().requires_grad_(False)
    folder=Path('/tmp/host170')
    folder.mkdir(exist_ok=True)
    pt=Path('/weights/mone128/model.safetensors')
    assert digest(pt)==q25.contract('locked')['model']
    (folder/'model.safetensors').symlink_to(pt)
    (folder/'config.json').write_text(q25.CONFIG)
    model=q25.Qwen2ForCausalLM.from_pretrained(folder,dtype=torch.float32,attn_implementation='sdpa').cuda().eval().requires_grad_(False)
    for block in model.model.layers:
        block.self_attn.q_norm=nn.Identity()
        block.self_attn.k_norm=nn.Identity()
    return model
def bm25(r,tok):
    ids=r['ctx']
    spans=[ids[i:i+96] for i in range(0,len(ids),72)]
    def words(seq):return Counter(re.findall('[a-z0-9]+',tok.decode(seq).lower()))
    docs=list(map(words,spans))
    q=words(r['q'])
    n=len(docs)
    avg=sum(sum(doc.values()) for doc in docs)/n
    idf={x:math.log((n+1)/(sum(x in doc for doc in docs)+.5)) for x in q}
    def score(doc):
        return sum(idf[x]*doc[x]*2.2/(doc[x]+1.2*(.25+.75*sum(doc.values())/avg)) for x in q)
    j=max(range(n),key=lambda i:score(docs[i]))
    return dict(r,ctx=spans[j])
def training(c,ds,raw):
    story=c['task']=='story'
    plan=w.plan(dict(family='fresh',arm='C' if story else 'A',runseed=c['seed'],steps=c['steps']),raw['train'])
    rows=[]
    for i,(k,j) in enumerate(plan):
        r=raw['train'][k][j]
        if c['mix']=='diverse' and i%2:r=ds['formats'][i//2]
        if c['mix']=='single':r=raw['train'][f'qa1-{1+i%2}k'][i//2]
        rows.append(r)
    return rows
def bytesof(x):
    if torch.is_tensor(x):return x.numel()*x.element_size()
    if isinstance(x,(list,tuple)):return sum(map(bytesof,x))
    return 0
def work(model,c,rows,panels,tok,p,commit):
    logs=[];checks={};out={};profile={}
    if rows:
        mem,ct,logs,checks=fit(model,c,rows,p,commit)
        profile['trained']=sum(t.numel() for t in mem.parameters() if t.requires_grad)
        if c['arm'] in ['static','gate']:
            profile['extra']=sum(t.numel() for k,t in mem.named_parameters() if k.endswith(('prompt','penalty')))
            profile['scale']=sum(float(t.detach().abs().mean()) for k,t in mem.named_parameters() if k.endswith(('prompt','penalty')))/len(mem)
    with torch.no_grad():
        for key,examples in panels.items():
            v=[]
            for r in examples:
                if not rows:
                    sub=bm25(r,tok) if c['arm']=='bm25' else r
                    z=ref.full(model,sub,'qa' if key.startswith('qa') else 'niah',tok)
                    z['inpassage']=r['gold'] in tok.decode(sub['ctx'])
                else:
                    st=encode(model,mem,ct,c,h.tensor(model,[r['ctx']]),h.tensor(model,[r['q']]))
                    if 'retained' not in profile:profile['retained']=list(map(bytesof,st))
                    z=predict(model,mem,ct,c,r,tok,st)
                    del st
                v.append(z)
            out[key]=v
            print(c['name'],key,len(v),sum(z['hit'] for z in v),flush=True)
    return dict(contract=c,logs=logs,checks=checks,answers=out,profile=profile)
@app.function(image=image,**dict(m.opts,max_containers=12,timeout=3200))
def run(c):
    check(c)
    start=time.monotonic()
    assert digest('/data170.json')==c['data'] and digest('/inputs159.json')==c['training']
    ds=json.loads(Path('/data170.json').read_text())
    raw=json.loads(Path('/inputs159.json').read_text())
    rows=training(c,ds,raw) if c['steps'] else []
    panels={k:ds[k] for k in c['panels']}
    tok=s.old.Tokenizer.from_file('/q3tok.json')
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    o=work(load(c),c,rows,panels,tok,p,s.base.artifacts.commit)
    o['seconds']=time.monotonic()-start
    (p/'result.json').write_text(json.dumps(o,allow_nan=False))
    s.base.artifacts.commit()
    return o
