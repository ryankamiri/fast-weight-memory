"""MoNe equations 3-11 and appendix A.2 ported to Qwen3. See report 126 for choices."""
import torch
from torch import nn
import torch.nn.functional as F
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

def adapter(inp,out,rank):
    a=nn.Linear(inp,rank,bias=False)
    b=nn.Linear(rank,out,bias=False)
    nn.init.zeros_(b.weight)
    return nn.Sequential(a,b)

def read(q,weights):
    a,b,c=weights
    return (F.silu(q@a)*(q@b))@c

def step(weights,momentum,k,v,eta,beta):
    # Row-vector storage. Negative gradient of -v^T M(k) averaged over the segment.
    a,b,c=weights
    u,w=k@a,k@b
    sig=u.sigmoid()
    h=u*sig
    y=v*eta/k.size(-2)
    dh=y@c.transpose(-1,-2)
    kt=k.transpose(-1,-2)
    updates=(kt@(dh*w*sig*(1+u*(1-sig))),kt@(dh*h),(h*w).transpose(-1,-2)@y)
    velocity=tuple(beta*prev+delta for prev,delta in zip(momentum,updates))
    return tuple(F.normalize(t+dv,dim=-2) for t,dv in zip(weights,velocity)),velocity

class Memory(nn.Module):
    def __init__(self,att,rank,heads):
        super().__init__()
        d=att.k_proj.out_features
        self.heads=heads
        self.head_dim=att.head_dim
        self.width=d//heads
        assert d%heads==0 and d==att.v_proj.out_features==att.q_proj.in_features
        self.lora=nn.ModuleList(adapter(t.in_features,t.out_features,rank) for t in
                                (att.q_proj,att.k_proj,att.v_proj))
        self.initial=nn.Parameter(F.normalize(torch.randn(3,heads,self.width,self.width),dim=-2))
        self.scale=nn.Parameter(torch.ones(2,d))
        self.bias=nn.Parameter(torch.zeros(2,d))
        self.lr=nn.Linear(d,heads)
        self.decay=nn.Linear(d,heads)
        self.gate=nn.Linear(d,heads)

    def address(self,z,i):
        return F.normalize(F.silu(z*self.scale[i]+self.bias[i]).view(
            *z.shape[:2],self.heads,self.width).transpose(1,2),dim=-1)

    def write(self,x,raw,rope,state,dim):
        w,mu=state
        n,t=x.shape[:2]
        k=(raw[1]+self.lora[1](x)).view(n,t,-1,dim).transpose(1,2)
        _,k=apply_rotary_pos_emb(k,k,*rope)
        k=self.address(k.transpose(1,2).flatten(2),1)
        v=F.silu(raw[2]+self.lora[2](x)).view(n,t,self.heads,self.width).transpose(1,2)
        eta=F.softplus(self.lr(x)).transpose(1,2).unsqueeze(-1)
        beta=self.decay(x.mean(1)).sigmoid()[:,:,None,None]
        with torch.autocast(x.device.type,enabled=False):
            return step(w,mu,k.float(),v.float(),eta.float(),beta.float())

    def retrieve(self,x,raw,w):
        n,t=x.shape[:2]
        # GQA query groups share a key. Average within each group to recover KV width.
        q=(raw+self.lora[0](x)).reshape(n,t,self.heads*self.width//self.head_dim,-1,self.head_dim)
        q=self.address(q.mean(3).flatten(2),0)
        r=read(q,w)
        g=F.silu(self.gate(x)).unsqueeze(-1)
        return (F.rms_norm(r.float(),(self.width,),eps=1e-6).transpose(1,2)*g).flatten(2)

def build(model,seed,rank=128,heads=4):
    model.requires_grad_(False).eval()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        mem=nn.ModuleList(Memory(layer.self_attn,rank,heads) for layer in model.model.layers)
    return mem.to(next(model.parameters()).device)

def forward_segment(model,mem,ids,states,writing):
    n,t=ids.shape
    x=model.model.embed_tokens(ids)
    pos=torch.arange(t,device=x.device)
    rope=model.model.rotary_emb(x,pos[None])
    mask=(pos[:,None]>=pos[None,:]).repeat(1,2)
    new=[]
    for i,(layer,m) in enumerate(zip(model.model.layers,mem,strict=True)):
        att=layer.self_attn
        dim=att.head_dim
        u=layer.input_layernorm(x)
        raw=[proj(u) for proj in (att.q_proj,att.k_proj,att.v_proj)]
        q,k,v=[z.view(n,t,-1,dim) for z in raw]
        q,k=apply_rotary_pos_emb(att.q_norm(q).transpose(1,2),att.k_norm(k).transpose(1,2),*rope)
        if writing:
            new.append(m.write(u,raw,rope,states[i],dim))
        h=m.retrieve(u,raw[0],states[i][0])
        mk=att.k_norm(att.k_proj(h).view(n,t,-1,dim)).transpose(1,2)
        _,mk=apply_rotary_pos_emb(mk,mk,*rope)
        mv=att.v_proj(h).view(n,t,-1,dim).transpose(1,2)
        copies=q.size(1)//k.size(1)
        key=torch.cat((k,mk),2).repeat_interleave(copies,1)
        value=torch.cat((v.transpose(1,2),mv),2).repeat_interleave(copies,1)
        y=F.scaled_dot_product_attention(q,key,value,attn_mask=mask,scale=att.scaling)
        x=x+att.o_proj(y.transpose(1,2).flatten(2))
        x=x+layer.mlp(layer.post_attention_layernorm(x))
    if writing:return new
    return model.lm_head(model.model.norm(x[:,-1])).float()

def encode(model,mem,context,size=512):
    states=[(m.initial.unbind(),(0.,0.,0.)) for m in mem]
    for ids in context.split(size,1):
        states=forward_segment(model,mem,ids,states,True)
    return states

def answer(model,mem,query,states):
    return forward_segment(model,mem,query,states,False)
