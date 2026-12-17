"""Matched hypothesis tests on frozen Qwen3. No calls on import."""
import json, math, random, time
from pathlib import Path
from scripts import modal_icml170 as b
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

def address(cp,x,c):
    chunks=[]
    for span,part in zip(c['grams'],torch.tensor_split(cp.address,len(c['grams']),dim=1)):
        if span==1:
            idx=x
        else:
            window=F.pad(x,(span-1,0)).unfold(1,span,1)
            idx=window[...,0]
            for j in range(1,span):
                idx=idx*(1000003,1000033,1000037)[j-1]+window[...,j]
            idx=idx%len(part)
        chunks.append(part[idx])
    a=torch.cat(chunks,-1)
    if c['address']=='table':return F.normalize(cp.table[x],dim=-1)
    if c['address']=='shared':return F.normalize(a@cp.transform,dim=-1)
    if c['address']=='qwen':return cp.vocab[x]
    return a

def copy_state(model,cp,x,c):
    slots=c['slots']
    # Core windows plus left key support and right value support.
    out=0.
    for start in range(0,x.size(1),104*8):
        windows=[]
        for i in range(start,min(x.size(1),start+104*8),104):
            left=max(i-16,0)
            windows.append((i-left,x[:,left:i+104+max(8,slots)]))
        width=max(v.size(1) for _,v in windows)
        ids=torch.cat([F.pad(v,(0,width-v.size(1))) for _,v in windows])
        scores,tokens=cp.features(model,ids)
        a=address(cp,ids,c)
        for j,(off,v) in enumerate(windows):
            lo=max(1,off)
            hi=min(off+104,v.size(1))
            if hi<=lo:continue
            ix=slice(j*x.size(0),(j+1)*x.size(0))
            delta=torch.arange(lo,hi,device=x.device)[:,None]-torch.arange(width,device=x.device)
            sc=scores[ix]
            prior=sc[:,None,:,0].masked_fill(~((delta>=1)&(delta<=12))[None],-torch.inf).softmax(-1)
            keys=F.normalize(prior@a[ix],dim=-1)
            wt=sc[:,lo:hi,1:].softmax(1)
            shifted=F.pad(tokens[ix,:v.size(1)],(0,0,0,slots-1)).unfold(1,slots,1).permute(0,3,1,2)[:,:,lo:hi]
            out=out+(keys*wt).transpose(1,2)[:,None]@shifted
    return out

def encode(model,mem,c,x):
    banks=None
    if c['path'] in ('neural','hybrid'):
        banks=[(l.initial.unbind(),(0.,)*len(l.initial)) if l.active else None for l in mem]
        for z in x.split(c['chunk'],1):
            # Clean frozen passage pass, local rotary positions.
            hidden=model.model.embed_tokens(z)
            rope=model.model.rotary_emb(hidden,torch.arange(z.size(1),device=x.device)[None])
            route=s.bank.mix(mem,hidden,True)
            for i,block in enumerate(model.model.layers):
                layer=mem[i]
                if layer.active:
                    u=block.input_layernorm(hidden)
                    raw=[None,block.self_attn.k_proj(u),block.self_attn.v_proj(u)]
                    _,banks[i]=s.bank.layer(layer,u,raw,rope,banks[i],block.self_attn.head_dim,True,route)
                if i<len(mem)-1:
                    hidden=block(hidden,position_embeddings=rope,use_cache=False)
                    if isinstance(hidden,tuple):hidden=hidden[0]
        banks=[st[0] if st else None for st in banks]
    mat=copy_state(model,mem[0].copy_path,x,c) if c['path'] in ('hybrid','copy') else None
    return mat,banks,b.prefill(model,x,c['width'])

def recall(layer,u,q,w,route,c):
    q=layer.address(q+layer.lora[0](u),0)
    ref=read(q,F.normalize(layer.initial,dim=-2).unbind())
    if c['banks']==2:
        a,bv=[read(q,tuple(p[:,i] for p in w)) for i in range(2)]
        z=(a+bv)/2-ref+(a-bv)*route/2
    else:z=read(q,w)-ref
    if c['norm']:z=F.rms_norm(z,(layer.w,),eps=1e-12)
    return (z.transpose(1,2)*F.silu(layer.gate(u)).unsqueeze(-1)).flatten(2)

def reader(model,mem,ids,state,cache,last,c):
    x=model.model.embed_tokens(ids)
    write=False
    route=s.bank.mix(mem,x,False) if state else None
    b,t=ids.shape
    pos=torch.arange(t,device=x.device)+(cache[1] if cache else 0)
    rope=model.model.rotary_emb(x,pos[None])
    mask=(pos[:,None]>=pos[None,:]).repeat(1,2)
    causal=mask[:,:t]
    for i,l in enumerate(model.model.layers):
        a=l.self_attn
        u=l.input_layernorm(x)
        raw=[p(u) for p in (a.q_proj,a.k_proj,a.v_proj)]
        def heads(z):return z.view(b,t,-1,a.head_dim).transpose(1,2)
        q,k,v=map(heads,raw)
        q,k=s.mone.apply_rotary_pos_emb(a.q_norm(q),a.k_norm(k),*rope)
        kv=state is not None and state[i] is not None and c['inject']!='direct'
        mask=torch.cat([causal,causal],1) if kv else causal
        residual=0.
        if state is not None and state[i] is not None:
            h=recall(mem[i],u,raw[0],state[i],route,c)
            if c['inject']!='kv':residual=h
            if kv:
                mk=a.k_norm(heads(a.k_proj(h)))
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
            if kv:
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
        y=F.scaled_dot_product_attention(q,k.repeat_interleave(copies,1),v.repeat_interleave(copies,1),
            attn_mask=mask if k.size(2)>t else None,is_causal=k.size(2)==t,scale=a.scaling)
        x=x+residual+a.o_proj(y.transpose(1,2).flatten(2))
        x=x+l.mlp(l.post_attention_layernorm(x))

    y=model.model.norm(x[:,-last:])
    return model.lm_head(y+mem[0].head167(y)+getattr(mem[0],"bias167",0.)).float()


def logits(model,mem,c,st,q,prior,last):
    mat,banks,cache=st
    z=reader(model,mem,torch.cat([q,prior],1),banks,cache,last,c)
    end=prior.size(1)+1
    start=end-last
    if mat is not None and start<c['slots']:
        cp=mem[0].copy_path
        scores,_=cp.features(model,q)
        addr=scores[:,-24:,0].softmax(1)[:,None]@address(cp,q[:,-24:],c)
        vec=(addr[:,None]@mat[:,start:end]).squeeze(2)
        plus=32*cp.gain.clamp(-2,2).exp()*(F.normalize(vec,dim=-1)@cp.vocab.T)
        z=z+F.pad(plus,(0,0,0,last-plus.size(1)))
    if c['controller']=='question':
        feat=F.one_hot(torch.arange(start,end,device=q.device).clamp_max(9),10).float()[None].expand(q.size(0),-1,-1)
        vals,idx=z.detach().topk(2,-1)
        score=torch.cat([vals/20,(vals[:,:,:1]-vals[:,:,1:])/10,((idx[:,:,:1]>=15)&(idx[:,:,:1]<=24)).float()],-1)
        emb=model.model.embed_tokens(q)
        summary=F.rms_norm(emb,(emb.size(-1),)).mean(1)[:,:32]
        feat=torch.cat([feat,score,summary[:,None].expand(-1,last,-1)],-1)
        z=z.clone()
        z[:,:,c['eos']]+=64.*mem[0].stop167(feat).squeeze(-1)
    return z

def tensors(model,rs):
    return [h.tensor(model,[r[k] for r in rs]) for k in ['ctx','q','y']]

def learn(model,mem,opt,c,rs,i,paired):
    opt.zero_grad(set_to_none=True)
    for group in opt.param_groups:group['lr']=group['peak']*c['rate']*min(i/12,1.)
    x,q,y=tensors(model,rs)
    st=encode(model,mem,c,x)
    z=logits(model,mem,c,st,q,y[:,:-1],y.size(1))
    nll=F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='none').view_as(y)
    obj=nll.mean()
    if c['contrast'] and paired:
        other=torch.arange(len(rs),device=y.device)^1
        j=(y!=y[other]).float().argmax(1)
        ix=torch.arange(len(rs),device=y.device)
        diff=z[ix,j,y[ix,j]]-z[ix,j,y[other,j]]
        obj=obj+.25*F.softplus(1.-diff).mean()
        if c['banks']==2:
            r=s.bank.mix(mem,model.model.embed_tokens(q),False)[:,0,-1,0]
            obj=obj+.2*((r+r[other]).square()+1.-r.square()).mean()
    obj.backward()
    norm=nn.utils.clip_grad_norm_(mem.parameters(),1.,error_if_nonfinite=True)
    watch=mem[0].head167[-1].weight
    old=watch.detach().clone()
    opt.step()
    log=dict(step=i,loss=obj.item(),answer=nll[:,:-1].mean().item(),end=nll[:,-1].mean().item(),norm=norm.item(),delta=(watch-old).abs().max().item())
    if i<=2 or i%32==0:print(c['name'],log,flush=True)
    return log

@torch.no_grad()
def generate(model,mem,c,tok,st,q,rs,limit=7):
    prev=q[:,:0]
    done=torch.zeros(len(rs),device=q.device,dtype=torch.bool)
    for j in range(limit):
        z=logits(model,mem,c,st,q,prev,1)[:,0]
        assert z.isfinite().all()
        nxt=z.argmax(-1)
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
