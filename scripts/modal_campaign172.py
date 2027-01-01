"""Matched hypothesis tests on frozen Qwen3. No calls on import."""
import json, math, random, time
from pathlib import Path
from scripts import modal_icml170 as b
from jaxtyping import Bool, Float, Int, Shaped
from scripts.modal_icml170 import s,h,m,torch,F,nn,modal,digest,region
from scripts.modal_write171 import read,update
NAME='taal-172-neural-storage'
ROOT=b.ROOT.parent/NAME
D=b.DIR.parent/'172_campaign'
app=modal.App(NAME,include_source=False)
image=b.image.add_local_file(D/'data.json','/data172.json')

def check(c):
    assert c['source']==digest(__file__) and c['app']==NAME
    assert c['steps'] in [0,64,160,256,352] and c['width'] in (0,128)
    assert c['name'].replace('-','').isalnum()
    assert c['path'] in ('hybrid','neural','copy','local','full')
    assert c['chunk'] in (128,512) and c['slots'] in (2,4,8,16)
    assert c['inject'] in ('direct','kv','both') and c['levels'] in (8,16,28)
    assert c['address'] in ('fixed','table','shared','qwen')
    assert c['grams'] in ([1],[4],[1,4],[1,2,4])
    assert c['loss']=='dot' and c['mlp'] in ('silu','swiglu')
    assert c['task']=='compound' and c['host']=='q3'

def setup(model,c):
    mem,opt,ct=b.setup(model,c)
    def group(params,lr):
        opt.add_param_group(dict(params=list(params),peak=lr,weight_decay=0.))
    for i,layer in enumerate(mem):
        layer.cfg.update(route=c['banks']==2,banks=c['banks']==2)
        if c['mlp']=='silu':
            old=layer.initial
            layer.initial=nn.Parameter(old.detach()[[0,2]].clone())
            for g in opt.param_groups:
                g['params']=[layer.initial if p is old else p for p in g['params']]
        layer.active=c['path'] in ('neural','hybrid') and i>=len(mem)-c['levels']
        if not layer.active:
            for k,p in layer.named_parameters():
                if not k.startswith(('routing','copy_path','head167','stop167','prompt')):p.requires_grad_(False)
    mem[0].routing.requires_grad_(c['banks']==2)
    cp=mem[0].copy_path
    cp.requires_grad_(c['path'] in ('copy','hybrid'))
    if c['address']=='table':
        cp.table=nn.Parameter(cp.address)
        group([cp.table],.002)
    if c['address']=='shared':
        cp.transform=nn.Parameter(torch.eye(cp.address.size(1),device=model.device))
        group([cp.transform],.001)
    return mem,opt,ct

def address(cp, x: Int[torch.Tensor, "B S"], c) -> Float[torch.Tensor, "B S D_addr"]:
    chunks: list[Float[torch.Tensor, "B S d_part"]] = []
    for span,part in zip(c['grams'],torch.tensor_split(cp.address,len(c['grams']),dim=1)):
        if span==1:
            idx: Int[torch.Tensor, "B S"] = x
        else:
            window: Int[torch.Tensor, "B S span"] = F.pad(x,(span-1,0)).unfold(1,span,1)
            idx=window[...,0]
            for j in range(1,span):
                idx=idx*(1000003,1000033,1000037)[j-1]+window[...,j]
            idx=idx%len(part)
        chunks.append(part[idx])
    a: Float[torch.Tensor, "B S D_addr"] = torch.cat(chunks,-1)
    if c['address']=='table':return F.normalize(cp.table[x],dim=-1)
    if c['address']=='shared':return F.normalize(a@cp.transform,dim=-1)
    if c['address']=='qwen':return cp.vocab[x]
    return a

def copy_state(
    model, cp, x: Int[torch.Tensor, "B T"], c
) -> float | Float[torch.Tensor, "B slots D_addr D_model"]:
    slots=c['slots']
    # Core windows plus left key support and right value support.
    out: Float[torch.Tensor, "B slots D_addr D_model"] | float = 0.
    for start in range(0,x.size(1),104*8):
        windows=[]
        for i in range(start,min(x.size(1),start+104*8),104):
            left=max(i-16,0)
            windows.append((i-left,x[:,left:i+104+max(8,slots)]))
        width=max(v.size(1) for _,v in windows)
        ids: Int[torch.Tensor, "N_windows width"] = torch.cat(
            [F.pad(v, (0, width - v.size(1))) for _, v in windows]
        )
        scores: Float[torch.Tensor, "N_windows width D_score"]
        tokens: Float[torch.Tensor, "N_windows width D_model"]
        scores,tokens=cp.features(model,ids)
        a: Float[torch.Tensor, "N_windows width D_addr"] = address(cp,ids,c)
        for j,(off,v) in enumerate(windows):
            lo=max(1,off)
            hi=min(off+104,v.size(1))
            if hi<=lo:continue
            ix=slice(j*x.size(0),(j+1)*x.size(0))
            delta: Int[torch.Tensor, "C width"] = torch.arange(lo, hi, device=x.device)[
                :, None
            ] - torch.arange(width, device=x.device)
            sc: Float[torch.Tensor, "B width D_score"] = scores[ix]
            prior: Float[torch.Tensor, "B C width"] = (
                sc[:, None, :, 0].masked_fill(~((delta >= 1) & (delta <= 12))[None], -torch.inf).softmax(-1)
            )
            keys: Float[torch.Tensor, "B C D_addr"] = F.normalize(prior@a[ix],dim=-1)
            wt: Float[torch.Tensor, "B C 1"] = sc[:,lo:hi,1:].softmax(1)
            shifted: Float[torch.Tensor, "B slots C D_model"] = (
                F.pad(tokens[ix, : v.size(1)], (0, 0, 0, slots - 1))
                .unfold(1, slots, 1)
                .permute(0, 3, 1, 2)[:, :, lo:hi]
            )
            out=out+(keys*wt).transpose(1,2)[:,None]@shifted
    return out

def encode(model, mem, c, x: Int[torch.Tensor, "B T"]):
    banks=None
    if c['path'] in ('neural','hybrid'):
        banks=[(l.initial.unbind(),(0.,)*len(l.initial)) if l.active else None for l in mem]
        for z in x.split(c['chunk'],1):
            # Clean frozen passage pass, local rotary positions.
            hidden: Float[torch.Tensor, "B C D_model"] = model.model.embed_tokens(z)
            rope: tuple[Float[torch.Tensor, "1 C d_head"], Float[torch.Tensor, "1 C d_head"]] = (
                model.model.rotary_emb(hidden, torch.arange(z.size(1), device=x.device)[None])
            )
            route: Float[torch.Tensor, "B 1 C 1"] | None = s.bank.mix(mem,hidden,True)
            for i,block in enumerate(model.model.layers):
                layer=mem[i]
                if layer.active:
                    u: Float[torch.Tensor, "B C D_model"] = block.input_layernorm(hidden)
                    raw: list[Float[torch.Tensor, "B C D_proj"] | None] = [
                        None,
                        block.self_attn.k_proj(u),
                        block.self_attn.v_proj(u),
                    ]
                    _,banks[i]=s.bank.layer(layer,u,raw,rope,banks[i],block.self_attn.head_dim,True,route)
                if i<len(mem)-1:
                    hidden=block(hidden,position_embeddings=rope,use_cache=False)
                    if isinstance(hidden,tuple):hidden=hidden[0]
        banks=[st[0] if st else None for st in banks]
    mat: Float[torch.Tensor, "B slots D_addr D_model"] | None = (
        copy_state(model, mem[0].copy_path, x, c) if c["path"] in ("hybrid", "copy") else None
    )
    return mat,banks,b.prefill(model,x,c['width'])

def recall(
    layer,
    u: Float[torch.Tensor, "B S D_model"],
    q: Float[torch.Tensor, "B S D_q"],
    w,
    route: Float[torch.Tensor, "B 1 S 1"] | None,
    c,
) -> Float[torch.Tensor, "B S H*d_m"]:
    memory_q: Float[torch.Tensor, "B H S d_m"] = layer.address(q+layer.lora[0](u),0)
    ref: Float[torch.Tensor, "B H S d_m"] = read(memory_q,F.normalize(layer.initial,dim=-2).unbind())
    if c['banks']==2:
        a: Float[torch.Tensor, "B H S d_m"]
        bv: Float[torch.Tensor, "B H S d_m"]
        a,bv=[read(memory_q,tuple(p[:,i] for p in w)) for i in range(2)]
        z: Float[torch.Tensor, "B H S d_m"]
        z=(a+bv)/2-ref+(a-bv)*route/2
    else:z=read(memory_q,w)-ref
    if c['norm']:z=F.rms_norm(z,(layer.w,),eps=1e-12)
    return (z.transpose(1,2)*F.silu(layer.gate(u)).unsqueeze(-1)).flatten(2)

def reader(
    model, mem, ids: Int[torch.Tensor, "B S"], state, cache, last, c
) -> Float[torch.Tensor, "B S_logits vocab_size"]:
    x: Float[torch.Tensor, "B S D_model"] = model.model.embed_tokens(ids)
    write=False
    route: Float[torch.Tensor, "B 1 S 1"] | None = s.bank.mix(mem,x,False) if state else None
    b,t=ids.shape
    pos: Int[torch.Tensor, "S"] = torch.arange(t,device=x.device)+(cache[1] if cache else 0)
    rope: tuple[Float[torch.Tensor, "1 S d_head"], Float[torch.Tensor, "1 S d_head"]] = (
        model.model.rotary_emb(x, pos[None])
    )
    mask: Shaped[torch.Tensor, "*heads S S_kv"] = (pos[:,None]>=pos[None,:]).repeat(1,2)
    causal: Bool[torch.Tensor, "S S"] = mask[:,:t]
    for i,l in enumerate(model.model.layers):
        a=l.self_attn
        u: Float[torch.Tensor, "B S D_model"] = l.input_layernorm(x)
        raw: list[Float[torch.Tensor, "B S D_proj"]] = [p(u) for p in (a.q_proj,a.k_proj,a.v_proj)]
        def heads(z: Float[torch.Tensor, "B S D_proj"]) -> Float[torch.Tensor, "B h S d_head"]:
            return z.view(b, t, -1, a.head_dim).transpose(1, 2)
        q: Float[torch.Tensor, "B h_q S d_head"]
        k: Float[torch.Tensor, "B h_kv S d_head"]
        v: Float[torch.Tensor, "B h_kv S d_head"]
        q,k,v=map(heads,raw)
        q,k=s.mone.apply_rotary_pos_emb(a.q_norm(q),a.k_norm(k),*rope)
        kv=state is not None and state[i] is not None and c['inject']!='direct'
        mask=torch.cat([causal,causal],1) if kv else causal
        residual: Float[torch.Tensor, "B S D_model"] | float = 0.
        if state is not None and state[i] is not None:
            h: Float[torch.Tensor, "B S H*d_m"] = recall(mem[i],u,raw[0],state[i],route,c)
            if c['inject']!='kv':residual=h
            if kv:
                mk: Float[torch.Tensor, "B h_kv S d_head"] = a.k_norm(heads(a.k_proj(h)))
                _,mk=s.mone.apply_rotary_pos_emb(mk,mk,*rope)
                k=torch.cat([k,mk],2)
                v=torch.cat([v,heads(a.v_proj(h))],2)
        if cache:
            past,_,width=cache
            pk: Float[torch.Tensor, "B h_kv S_past d_head"]
            pv: Float[torch.Tensor, "B h_kv S_past d_head"]
            pk,pv=past[i]
            n=pk.size(2)
            k=torch.cat([pk,k],2)
            v=torch.cat([pv,v],2)
            mask=region(n+t,width,x.device)[0,0,-t:]
            if kv:
                mask=torch.cat([mask,pos[:,None]>=pos[None,:]],1)
            if hasattr(mem[i],'penalty'):
                mask=mask.to(q.dtype).masked_fill(~mask,-torch.inf).masked_fill(mask,0.)
                bias: Float[torch.Tensor, "h_q 1 1"] = -F.softplus(mem[i].penalty)[:,None,None]
                mask=mask[None]+F.pad(bias.expand(-1,t,n),(0,mask.shape[-1]-n))
            if hasattr(mem[i],'prompt'):
                ak: Float[torch.Tensor, "h_kv S_prompt d_head"]
                av: Float[torch.Tensor, "h_kv S_prompt d_head"]
                ak,av=mem[i].prompt.unbind()
                k=torch.cat([k,ak.unsqueeze(0).expand(b,-1,-1,-1)],2)
                v=torch.cat([v,av.unsqueeze(0).expand(b,-1,-1,-1)],2)
                mask=F.pad(mask,(0,ak.shape[1]),value=True)
        copies=q.size(1)//k.size(1)
        y: Float[torch.Tensor, "B h_q S d_head"] = F.scaled_dot_product_attention(q,k.repeat_interleave(copies,1),v.repeat_interleave(copies,1),
            attn_mask=mask if k.size(2)>t else None,is_causal=k.size(2)==t,scale=a.scaling)
        x=x+residual+a.o_proj(y.transpose(1,2).flatten(2))
        x=x+l.mlp(l.post_attention_layernorm(x))

    final_hidden: Float[torch.Tensor, "B S_logits D_model"] = model.model.norm(x[:,-last:])
    return model.lm_head(final_hidden+mem[0].head167(final_hidden)+getattr(mem[0],"bias167",0.)).float()


def logits(
    model, mem, c, st, q: Int[torch.Tensor, "B S_query"], prior: Int[torch.Tensor, "B S_prefix"], last
) -> Float[torch.Tensor, "B S_logits vocab_size"]:
    mat,banks,cache=st
    z: Float[torch.Tensor, "B S_logits vocab_size"] = reader(
        model, mem, torch.cat([q, prior], 1), banks, cache, last, c
    )
    end=prior.size(1)+1
    start=end-last
    if mat is not None and start<c['slots']:
        cp=mem[0].copy_path
        scores: Float[torch.Tensor, "B S_query D_score"]
        scores,_=cp.features(model,q)
        addr: Float[torch.Tensor, "B 1 D_addr"] = scores[:,-24:,0].softmax(1)[:,None]@address(cp,q[:,-24:],c)
        vec: Float[torch.Tensor, "B S_copy D_model"] = (addr[:,None]@mat[:,start:end]).squeeze(2)
        plus: Float[torch.Tensor, "B S_copy vocab_size"] = (
            32 * cp.gain.clamp(-2, 2).exp() * (F.normalize(vec, dim=-1) @ cp.vocab.T)
        )
        z=z+F.pad(plus,(0,0,0,last-plus.size(1)))
    if c['controller']=='question':
        feat: Float[torch.Tensor, "B S_logits D_feat"] = (
            F.one_hot(torch.arange(start, end, device=q.device).clamp_max(9), 10)
            .float()[None]
            .expand(q.size(0), -1, -1)
        )
        vals: Float[torch.Tensor, "B S_logits 2"]
        idx: Int[torch.Tensor, "B S_logits 2"]
        vals,idx=z.detach().topk(2,-1)
        score: Float[torch.Tensor, "B S_logits 4"] = torch.cat(
            [
                vals / 20,
                (vals[:, :, :1] - vals[:, :, 1:]) / 10,
                ((idx[:, :, :1] >= 15) & (idx[:, :, :1] <= 24)).float(),
            ],
            -1,
        )
        emb: Float[torch.Tensor, "B S_query D_model"] = model.model.embed_tokens(q)
        summary: Float[torch.Tensor, "B 32"] = F.rms_norm(emb,(emb.size(-1),)).mean(1)[:,:32]
        feat=torch.cat([feat,score,summary[:,None].expand(-1,last,-1)],-1)
        z=z.clone()
        z[:,:,c['eos']]+=64.*mem[0].stop167(feat).squeeze(-1)
    return z

def tensors(model,rs):
    return [h.tensor(model,[r[k] for r in rs]) for k in ['ctx','q','y']]

def learn(model,mem,opt,c,rs,i,paired):
    opt.zero_grad(set_to_none=True)
    for group in opt.param_groups:group['lr']=group['peak']*c['rate']*min(i/12,1.)
    x: Int[torch.Tensor, "B T"]
    q: Int[torch.Tensor, "B S_query"]
    y: Int[torch.Tensor, "B S_target"]
    x,q,y=tensors(model,rs)
    st=encode(model,mem,c,x)
    z: Float[torch.Tensor, "B S_target vocab_size"] = logits(model,mem,c,st,q,y[:,:-1],y.size(1))
    nll: Float[torch.Tensor, "B S_target"] = F.cross_entropy(
        z.flatten(0, 1), y.flatten(), reduction="none"
    ).view_as(y)
    obj: Float[torch.Tensor, ""] = nll.mean()
    if c['contrast'] and paired:
        other: Int[torch.Tensor, "B"] = torch.arange(len(rs),device=y.device)^1
        j: Int[torch.Tensor, "B"] = (y!=y[other]).float().argmax(1)
        ix: Int[torch.Tensor, "B"] = torch.arange(len(rs),device=y.device)
        diff: Float[torch.Tensor, "B"] = z[ix,j,y[ix,j]]-z[ix,j,y[other,j]]
        obj=obj+.25*F.softplus(1.-diff).mean()
        if c['banks']==2:
            r: Float[torch.Tensor, "B"] = s.bank.mix(mem,model.model.embed_tokens(q),False)[:,0,-1,0]
            obj=obj+.2*((r+r[other]).square()+1.-r.square()).mean()
    obj.backward()
    norm: Float[torch.Tensor, ""] = nn.utils.clip_grad_norm_(mem.parameters(),1.,error_if_nonfinite=True)
    watch: Float[torch.Tensor, "D_model rank"] = mem[0].head167[-1].weight
    old: Float[torch.Tensor, "D_model rank"] = watch.detach().clone()
    opt.step()
    log=dict(step=i,loss=obj.item(),answer=nll[:,:-1].mean().item(),end=nll[:,-1].mean().item(),norm=norm.item(),delta=(watch-old).abs().max().item())
    if i<=2 or i%32==0:print(c['name'],log,flush=True)
    return log

@torch.no_grad()
def generate(model, mem, c, tok, st, q: Int[torch.Tensor, "B S_query"], rs, limit=7):
    prev: Int[torch.Tensor, "B S_prefix"] = q[:,:0]
    done: Bool[torch.Tensor, "B"] = torch.zeros(len(rs),device=q.device,dtype=torch.bool)
    for j in range(limit):
        z: Float[torch.Tensor, "B vocab_size"] = logits(model,mem,c,st,q,prev,1)[:,0]
        assert z.isfinite().all()
        nxt: Int[torch.Tensor, "B"] = z.argmax(-1)
        done|=(nxt==c['eos'])|(nxt==151643)
        prev=torch.cat([prev,nxt[:,None]],1)
        if done.all():break
    out=[]
    for r,t in zip(rs,prev.tolist()):
        stop=next((i for i,u in enumerate(t) if u in (151643,c['eos'])),len(t))
        text=tok.decode(t[:stop]).strip()
        out.append(dict(key=r['key'],gold=r['gold'],text=text,ids=t[:stop],stop=stop<len(t),exact=text==r['gold'] and stop<len(t),hit=r['gold'] in text,kind=r['kind'],family=r['family'],pos=r['pos'],others=r['others']))
    return out

@torch.no_grad()
def test(model,mem,c,tok,rs,controls=False):
    results={}
    for j in range(0,len(rs),4):
        batch=rs[j:j+4]
        x,q,_=tensors(model,batch)
        mat,banks,cache=encode(model,mem,c,x)
        variants={'native':(mat,banks,cache)}
        if controls:
            # Groups of four: original questions 0,1 then same questions on swapped donor.
            if banks:
                variants['off']=(mat,None,cache)
                variants['donor']=(mat,[tuple(t.roll(2,0) for t in ws) if ws else None for ws in banks],cache)
                variants['unwritten']=(mat,[tuple(t[None].expand(len(batch),*t.shape) for t in l.initial.unbind()) if l.active else None for l in mem],cache)
            if mat is not None:
                variants['copyoff']=(None,banks,cache)
                variants['copydonor']=(mat.roll(2,0),banks,cache)
            if cache:variants['masked']=(mat,banks,None)
        for k,v in variants.items():
            results.setdefault(k,[]).extend(generate(model,mem,c,tok,v,q,batch))
    return results

def execute(model,c,ds,tok,p,commit,tiny=False):
    # One isolated process per arm.
    s.bank.m.read=read
    s.bank.m.step=lambda *args:update(*args,'dot')
    mem,opt,ct=setup(model,c)
    logs=[];checks={};answers={}
    if c.get('parent'):
        f=ROOT/c['parent']['name']/('step%d.pt'%c['parent']['steps'])
        assert digest(f)==c['sha']
        logs,checks=h.restore(f,c['parent'],mem,opt)
        checks[str(len(logs))]=c['sha']
    start=len(logs)
    def panel(k,name):
        answers[name]=test(model,mem,c,tok,ds[k],k=='diag')
        a=answers[name]['native']
        print(c['name'],name,len(a),sum(r['exact'] for r in a),flush=True)
    for i in range(start+1,c['steps']+1):
        stage,offset=('fit',0) if i<=64 else ('single',64) if i<=160 else ('pair',160) if i<=256 else ('four',256)
        j=((i-offset-1)*4)%len(ds[stage])
        rs=ds[stage][j:j+4]
        logs.append(learn(model,mem,opt,c,rs,i,stage in ('pair','four')))
        if not tiny and i in [48,64]:panel('fit',f'fit{i}')
        if not tiny and i==160:
            for k in ['familiar','unseen']:panel(k,k+'160')
        if not tiny and i==256:panel('two','two256')
        if i==c['steps'] or i==160 or (i==64 and c['steps']>64):
            assert any(z['delta']>0 for z in logs[start:])
            sha=h.save(p,c,mem,opt,logs,checks.copy())
            commit()
            ck=p/f'step{i}.pt'
            assert digest(ck)==sha and h.restore(ck,c,mem,opt)==(logs,checks)
            checks[str(i)]=sha
    opt.zero_grad(set_to_none=True)
    for k in c['panels']:panel(k,k)
    return dict(contract=c,logs=logs,checks=checks,answers=answers,trainable=sum(t.numel() for t in mem.parameters() if t.requires_grad),peak=torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0)

@app.function(image=image,**dict(m.opts,max_containers=12,timeout=2400))
def run(c):
    check(c)
    start=time.monotonic()
    assert digest('/data172.json')==c['data']
    ds=json.loads(Path('/data172.json').read_text())
    tok=s.old.Tokenizer.from_file('/q3tok.json')
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    o=execute(b.load(c),c,ds,tok,p,s.base.artifacts.commit)
    o['seconds']=time.monotonic()-start
    (p/'result.json').write_text(json.dumps(o,allow_nan=False))
    s.base.artifacts.commit()
    return o
