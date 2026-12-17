"""Independent MoNe port for Qwen2.5. Layout assumptions in pilot 128."""
import torch
from torch import nn
import torch.nn.functional as F
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
from architectures.taal.qwen.mone import adapter, step, read

class Memory(nn.Module):
    def __init__(self, att, heads=4, rank=128):
        super().__init__()
        d=att.q_proj.out_features
        assert d==att.q_proj.in_features and d%heads==0
        self.h=heads
        self.w=d//heads
        self.lora=nn.ModuleList(adapter(d,p.out_features,rank) for p in (att.q_proj,att.k_proj,att.v_proj))
        self.initial=nn.Parameter(F.normalize(torch.randn(3,heads,self.w,self.w),dim=-2))
        self.scale=nn.Parameter(torch.ones(2,d))
        self.bias=nn.Parameter(torch.zeros(2,d))
        self.lr=nn.Linear(d,heads)
        self.decay=nn.Linear(d,heads)
        self.gate=nn.Linear(d,heads)

    def split(self,x):
        return x.reshape(*x.shape[:2],self.h,self.w).transpose(1,2)

    def address(self,z,i):
        return F.normalize(self.split(F.silu(z*self.scale[i]+self.bias[i])),dim=-1)

    def forward(self,x,raw,rope,state,dim,write):
        w,mu=state
        b,t,d=x.shape
        q=self.address(raw[0]+self.lora[0](x),0)
        r=read(q,w)
        g=F.silu(self.gate(x)).unsqueeze(-1)
        out=(F.rms_norm(r.float(),(self.w,),eps=1e-6).transpose(1,2)*g).flatten(2)
        if not write:
            return out,None
        k,v=[(raw[i]+self.lora[i](x)).view(b,t,-1,dim).transpose(1,2) for i in (1,2)]
        _,k=apply_rotary_pos_emb(k,k,*rope)
        def expand(z):
            return z.repeat_interleave(d//dim//z.size(1),1).transpose(1,2).flatten(2)
        k=self.address(expand(k),1)
        v=self.split(F.silu(expand(v)))
        eta=F.softplus(self.lr(x)).transpose(1,2).unsqueeze(-1)
        beta=self.decay(x.mean(1)).sigmoid()[:,:,None,None]
        with torch.autocast(x.device.type,enabled=False):
            return out,step(w,mu,k.float(),v.float(),eta.float(),beta.float())

def build(model,seed):
    model.eval().requires_grad_(False)
    torch.manual_seed(seed)
    return nn.ModuleList(Memory(l.self_attn) for l in model.model.layers).to(model.device)

def segment(model,mem,ids,states,write=False,last=1):
    x=model.model.embed_tokens(ids)
    b,t=ids.shape
    pos=torch.arange(t,device=x.device)
    rope=model.model.rotary_emb(x,pos[None])
    mask=(pos[:,None]>=pos[None,:]).repeat(1,2)
    new=[]
    for i,l in enumerate(model.model.layers):
        a=l.self_attn
        u=l.input_layernorm(x)
        raw=[p(u) for p in (a.q_proj,a.k_proj,a.v_proj)]
        def heads(z):
            return z.view(b,t,-1,a.head_dim).transpose(1,2)
        q,k,v=map(heads,raw)
        q,k=apply_rotary_pos_emb(q,k,*rope)
        if mem is not None:
            h,s=mem[i](u,raw,rope,states[i],a.head_dim,write)
            new.append(s)
            mk=heads(a.k_proj(h.to(u.dtype)))
            _,mk=apply_rotary_pos_emb(mk,mk,*rope)
            k=torch.cat([k,mk],2)
            v=torch.cat([v,heads(a.v_proj(h.to(u.dtype)))],2)
        copies=q.size(1)//k.size(1)
        y=F.scaled_dot_product_attention(q,k.repeat_interleave(copies,1),v.repeat_interleave(copies,1),
            attn_mask=mask if mem is not None else None,is_causal=mem is None,scale=a.scaling)
        x=x+a.o_proj(y.transpose(1,2).flatten(2))
        x=x+l.mlp(l.post_attention_layernorm(x))
    if write:
        return new
    return model.lm_head(model.model.norm(x[:,-last:])).float()

def encode(model,mem,context,size=512):
    states=[(m.initial.unbind(),(0.,0.,0.)) for m in mem]
    for ids in context.split(size,1):
        states=segment(model,mem,ids,states,True)
    return states
