"""Inference-only, one cache per equal-length batch for shared memory A and J."""
from dataclasses import fields,is_dataclass
import torch
import torch.nn.functional as F
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
from architectures.taal.qwen.head_memory import gradients
from architectures.taal.gated_delta import GatedDeltaAdapter

def stream_memory(m,u,q,k,v,buf,offset=0):
    assert m.arm=='shared' and not len(m.delta)
    n,t,h,d=k.shape
    q,k=[F.rms_norm(z,(d,),eps=1e-6) for z in (q,k)]
    ctrl=m.controls(u).sigmoid()
    if 'weights' in buf:
        a,b,ma,mb=buf['weights']
        k,v,ctrl=[torch.cat((old,z),1) for old,z in zip(buf['partial'],(k,v,ctrl))]
    else:
        a,b=[z.unsqueeze(0).expand(n,-1,-1,-1).clone() for z in (m.a,m.b)]
        ma,mb=torch.zeros_like(a),torch.zeros_like(b)
    def read(z):
        return (F.silu(z.reshape(n,1,-1,d)@a)@b).reshape_as(z)
    prior=k.shape[1]-t
    first=0
    out=[]
    for end in range(8,k.shape[1]+1,8):
        idx=end-prior-1
        if idx>first:
            out.append(read(q[:,first:idx]))
        block=slice(end-8,end)
        theta=ctrl[:,block,0][:,:,None].expand(n,8,h).reshape(n,1,-1,1)/h
        da,db=gradients(a,b,k[:,block].reshape(n,1,-1,d),v[:,block].reshape(n,1,-1,d),theta,m.dot)
        scale=(da.square()+db.square()).sum((-1,-2),keepdim=True).clamp_min(1).sqrt()
        keep=ctrl[:,end-1,1,None,None,None]
        decay=1-ctrl[:,end-1,2,None,None,None]
        intervention=getattr(m,"write_interventions",{}).get(offset+idx-7)
        if intervention not in (None,"hold"):
            raise ValueError("Unsupported cached write intervention")
        if intervention != "hold":
            ma,mb=keep*ma-da/scale,keep*mb-db/scale
            a,b=decay*a+ma,decay*b+mb
        out.append(read(q[:,idx:idx+1]))
        first=idx+1
    if first<t:
        out.append(read(q[:,first:]))
    buf['weights']=a,b,ma,mb
    start=k.shape[1]//8*8
    buf['partial']=tuple(z[:,start:].clone() for z in (k,v,ctrl))
    return torch.cat(out,1)

def storage_bytes(cache):
    seen=set()
    def size(v):
        if isinstance(v,torch.Tensor):
            s=v.untyped_storage()
            if s.data_ptr() in seen:return 0
            seen.add(s.data_ptr())
            return s.nbytes()
        if isinstance(v,dict):return sum(map(size,v.values()))
        if isinstance(v,(list,tuple)):return sum(map(size,v))
        if is_dataclass(v):return sum(size(getattr(v,f.name)) for f in fields(v))
        return 0
    return size(cache)

@torch.inference_mode()
def cached(model,mem,ids,cache,window=128):
    x=model.model.embed_tokens(ids)
    n,t=ids.shape
    offset=cache.get('pos',0)
    pos=torch.arange(offset,offset+t,device=ids.device)
    past=min(offset,window)
    dist=pos[:,None]-torch.arange(offset-past,offset+t,device=ids.device)[None]
    mask=(dist>=0)&(dist<window)
    rope=model.model.rotary_emb(x,pos[None])
    for i,layer in enumerate(model.model.layers):
        buf=cache.setdefault(i,{})
        m=mem[str(i)] if str(i) in mem else None
        if isinstance(m,GatedDeltaAdapter):
            x,state=m(x,buf.get('delta'))
            for field in fields(state):
                z=getattr(state,field.name)
                if z is not None:setattr(state,field.name,z.clone())
            buf['delta']=state
            m=None
        u=layer.input_layernorm(x)
        att=layer.self_attn
        shape=(n,t,-1,att.head_dim)
        q=att.q_norm(att.q_proj(u).view(shape))
        k=att.k_norm(att.k_proj(u).view(shape))
        v=att.v_proj(u).view(shape)
        qr,kr=apply_rotary_pos_emb(q.transpose(1,2),k.transpose(1,2),*rope)
        new=[kr,v.transpose(1,2)]
        if m is not None:
            r=stream_memory(m,u,q,k,v,buf,offset)
            if m.kv:
                h=att.o_proj((F.rms_norm(r,(att.head_dim,))*m.gate.tanh()).flatten(2))
                km=att.k_norm(att.k_proj(h).view(shape))
                _,km=apply_rotary_pos_emb(q.transpose(1,2),km.transpose(1,2),*rope)
                new.extend([km,att.v_proj(h).view(shape).transpose(1,2)])
        if offset:
            new=[torch.cat((a,b),2) for a,b in zip(buf['kv'],new,strict=True)]
        buf['kv']=tuple(z[:,:,-window:].clone() for z in new)
        keys,values=new[:2]
        active=mask
        if len(new)==4:
            keys,values=torch.cat(new[::2],2),torch.cat(new[1::2],2)
            active=mask.repeat(1,2)
        copies=q.size(2)//k.size(2)
        y=F.scaled_dot_product_attention(qr,keys.repeat_interleave(copies,1),
          values.repeat_interleave(copies,1),attn_mask=active,scale=att.scaling).transpose(1,2)
        if m is not None and m.additive:
            read = F.rms_norm(r, (att.head_dim,)) if getattr(m, "direct_rms", False) else r
            direct = read * m.gate.tanh()
            if hasattr(m,"direct_until"):
                direct=direct*(pos < m.direct_until)[None,:,None,None]
            y=y+direct
        x=x+att.o_proj(y.flatten(2))
        x=x+layer.mlp(layer.post_attention_layernorm(x))
    cache['pos']=offset+t
    return model.lm_head(model.model.norm(x[:,-1])).float()
