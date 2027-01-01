"""Decouple all memory reads from writing, test read deltas and position geometry."""
from scripts import modal_mone129 as prev
from scripts.modal_mone129 import base,m,volumes,source
from torch import nn
from torch.nn import functional as F
from pathlib import Path
from jaxtyping import Bool, Float, Int
import torch,modal,numpy as np,json,time,math
DIR=prev.DIR.parent/'130_mone_read'
NAME='taal-mone130-read'
app=modal.App(NAME,include_source=False)
image=source.add_local_file(DIR/'panels.npz','/p130.npz')
ARMS=dict(G='clean',H='delta',I='clean-delta',J='clean-delta-content',K='single',L='single-delta')
LIMIT=960

def config(a,seed):
    c=prev.config('A',seed)
    c.update(name=a+'-'+ARMS[a]+'-'+str(seed),arm=a,clean=a in 'GIJKL',delta=a in 'HIJL',rotary=a!='J',
        single=a in 'KL',data='85baa012c1672de766d1925624e7e2f5146fc3116b32739d801c279906714ed4')
    c['sources'].append(base.digest(Path(__file__)))
    return c

def setup(model,c):
    mem,opt=prev.setup(model,c)
    for r in mem:r.cfg=c
    return mem,opt

def layer(
    r,
    x: Float[torch.Tensor, "B S D_model"],
    raw: list[Float[torch.Tensor, "B S D_proj"] | None],
    rope: tuple[Float[torch.Tensor, "1 S d_head"], Float[torch.Tensor, "1 S d_head"]],
    state,
    dim,
    write,
):
    w,mu=state
    c=r.cfg
    out: Float[torch.Tensor, "B S H*d_m"] | None = None
    if not (write and c['clean']):
        q: Float[torch.Tensor, "B H S d_m"] = r.address(raw[0]+r.lora[0](x),0)
        if c['delta'] and not write:
            with torch.autocast(x.device.type,enabled=False):
                z: Float[torch.Tensor, "B H S d_m"] = m.read(q.float(), w) - m.read(
                    q.float(), F.normalize(F.normalize(r.initial, dim=-2), dim=-2).unbind()
                )
                z=F.rms_norm(z,(r.w,),eps=1e-12)
        else:z=F.rms_norm(m.read(q,w).float(),(r.w,),eps=1e-6)
        out=(z.transpose(1,2)*F.silu(r.gate(x)).unsqueeze(-1)).flatten(2)
    if not write:return out,None
    b,t,d=x.shape
    k,v=[(raw[i]+r.lora[i](x)).view(b,t,-1,dim).transpose(1,2) for i in (1,2)]
    if c['rotary']:_,k=m.apply_rotary_pos_emb(k,k,*rope)
    def expand(z: Float[torch.Tensor, "B h_kv S d_head"]) -> Float[torch.Tensor, "B S D_model"]:
        return z.repeat_interleave(d // dim // z.size(1), 1).transpose(1, 2).flatten(2)
    k=r.address(expand(k),1)
    v=r.split(F.silu(expand(v)))
    eta: Float[torch.Tensor, "B H S 1"] = F.softplus(r.lr(x)).transpose(1,2).unsqueeze(-1)*c['gain']
    beta: Float[torch.Tensor, "B H 1 1"] = r.decay(x.mean(1)).sigmoid()[:,:,None,None]
    with torch.autocast(x.device.type,enabled=False):
        return out,m.step(w,mu,k.float(),v.float(),eta.float(),beta.float())

def segment(model, mem, ids: Int[torch.Tensor, "B S"], states, write=False, last=1):
    x: Float[torch.Tensor, "B S D_model"] = model.model.embed_tokens(ids)
    b,t=ids.shape
    pos: Int[torch.Tensor, "S"] = torch.arange(t,device=x.device)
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
            return z.view(b,t,-1,a.head_dim).transpose(1,2)
        q: Float[torch.Tensor, "B h_q S d_head"]
        k: Float[torch.Tensor, "B h_kv S_kv d_head"]
        v: Float[torch.Tensor, "B h_kv S_kv d_head"]
        q,k,v=map(heads,raw)
        q,k=m.apply_rotary_pos_emb(q,k,*rope)
        if mem is not None:
            h,s=layer(mem[i],u,raw,rope,states[i],a.head_dim,write)
            new.append(s)
        if mem is not None and h is not None:
            mk: Float[torch.Tensor, "B h_kv S d_head"] = heads(a.k_proj(h.to(u.dtype)))
            _,mk=m.apply_rotary_pos_emb(mk,mk,*rope)
            k=torch.cat([k,mk],2)
            v=torch.cat([v,heads(a.v_proj(h.to(u.dtype)))],2)
        copies=q.size(1)//k.size(1)
        y: Float[torch.Tensor, "B h_q S d_head"] = F.scaled_dot_product_attention(q,k.repeat_interleave(copies,1),v.repeat_interleave(copies,1),
            attn_mask=mask if k.size(2)>t else None,is_causal=k.size(2)==t,scale=a.scaling)
        x=x+a.o_proj(y.transpose(1,2).flatten(2))
        x=x+l.mlp(l.post_attention_layernorm(x))
    if write:
        return new
    return model.lm_head(model.model.norm(x[:,-last:])).float()

def encode(model, mem, context: Int[torch.Tensor, "B T"], size=512):
    states=[(m.initial.unbind(),(0.,0.,0.)) for m in mem]
    for ids in context.split(size,1):
        states=segment(model,mem,ids,states,True)
    return states
def forward(model, mem, x: Int[torch.Tensor, "R S"], c, off=False) -> Float[torch.Tensor, "R vocab_size"]:
    size=c['segment']
    assert torch.equal(x[::2,:2*size],x[1::2,:2*size])
    if off:
        w=[(tuple(F.normalize(F.normalize(t,dim=-2),dim=-2) for t in l.initial.unbind()),None) for l in mem]
    else:
        state=encode(model,mem,x[::2,:2*size],size)
        w=[(tuple(t.repeat_interleave(2,0) for t in ws),None) for ws,_ in state]
    return segment(model,mem,x[:,2*size:-1],w)[:,0]

def update(model, mem, opt, x: Int[torch.Tensor, "R S"], i, c):
    opt.zero_grad(set_to_none=True)
    h=c['warmup']
    for g in opt.param_groups:
        g['lr']=g['peak']*i/h if i<=h else 1e-5+(g['peak']-1e-5)*.5*(1+math.cos(math.pi*(i-h)/(c['updates']-h)))
    param: Float[torch.Tensor, "H D_model"] = mem[-1].gate.weight
    before: Float[torch.Tensor, "H D_model"] = param.detach().clone()
    loss=0.
    for b in x.split(c['micro']):
        with torch.autocast(x.device.type,dtype=torch.bfloat16,enabled=x.is_cuda):
            z: Float[torch.Tensor, "R_micro vocab_size"] = forward(model,mem,b,c)
            val: Float[torch.Tensor, ""] = F.cross_entropy(z,b[:,-1])*len(b)/len(x)
        val.backward()
        loss+=val.detach()
    norms=[torch.nn.utils.clip_grad_norm_(g['params'],float('inf'),error_if_nonfinite=True).item() for g in opt.param_groups]
    grad: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
        mem.parameters(), 1.0, error_if_nonfinite=True
    )
    opt.step()
    change=(param-before).detach().abs().max().item()
    assert change>0 and math.isfinite(loss.item())
    return dict(step=i,nll=loss.item(),grad=grad.item(),norms=norms,change=change,lr=[g['lr'] for g in opt.param_groups])

@torch.no_grad()
def score(model, mem, x: Int[torch.Tensor, "R S"], c, off=False):
    with torch.autocast(x.device.type,dtype=torch.bfloat16,enabled=x.is_cuda):
        z: Float[torch.Tensor, "R vocab_size"] = torch.cat([forward(model,mem,b,c,off) for b in x.split(8)])
    assert z.isfinite().all()
    y: Int[torch.Tensor, "R"] = x[:,-1]
    pred: Int[torch.Tensor, "R"] = z.argmax(1)
    margin: Float[torch.Tensor, "R 1"] = z.gather(1,y[:,None])-z.gather(1,y.view(-1,2).flip(1).reshape(-1,1))
    return dict(pred=pred.tolist(),target=y.tolist(),margin=margin.flatten().tolist(),nll=F.cross_entropy(z,y,reduction='none').tolist(),
        hits=(pred==y).sum().item(),both=(pred==y).view(-1,2).all(1).sum().item(),swap=(pred==y).view(-1,4).all(1).sum().item())

def fit(model,data,c,out,commit,start,pause=None):
    mem,opt=setup(model,c)
    out.mkdir(parents=True,exist_ok=True)
    path=out/'latest.pt'
    def restore():
        ck=torch.load(path,map_location=model.device,weights_only=True)
        assert ck['contract']==c
        mem.load_state_dict(ck['mem'])
        opt.load_state_dict(ck['opt'])
        torch.set_rng_state(ck['rng'].cpu())
        if model.device.type=='cuda':torch.cuda.set_rng_state(ck['gpu'].cpu())
        assert opt.state and all(s['step'].item()==len(ck['steps']) for s in opt.state.values())
        return ck['steps'],ck['probes']
    steps,probes=restore() if path.exists() else ([],[])
    if c['single']:data={k[7:]:v for k,v in data.items() if k.startswith('single_')}
    train=data['train']
    for i in range(len(steps)+1,c['updates']+1):
        idx=(i-1)*c['batch']%len(train)
        row=update(model,mem,opt,train[idx:idx+c['batch']],i,c)
        row['elapsed']=time.monotonic()-start
        steps.append(row)
        if i in (1,25) or i%64==0:
            probe=score(model,mem,data['held'][:16],c)
            probes.append(dict(step=i,held=probe))
            print(c['name'],i,row['nll'],row['change'],probe['both'],round(row['elapsed']),flush=True)
        stop=i==pause or row['elapsed']>LIMIT-95
        if i%128==0 or i==c['updates'] or stop:
            tmp=out/'next.pt'
            torch.save(dict(contract=c,steps=steps,probes=probes,mem=mem.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),
                gpu=torch.cuda.get_rng_state() if train.is_cuda else None),tmp)
            tmp.replace(path)
            (out/'updates.json').write_text(json.dumps(steps,allow_nan=False))
            commit()
            if stop and i==pause:return
            if stop:break
    before=score(model,mem,train[:4],c)
    assert restore()[0]==steps and score(model,mem,train[:4],c)==before
    scores={k:score(model,mem,data[k],c) for k in ('held','layout','exposed')}
    scores['off']=score(model,mem,data['held'],c,True)
    obj=dict(contract=c,steps=steps,probes=probes,sha=base.digest(path),scores=scores,seconds=time.monotonic()-start)
    (out/'result.json').write_text(json.dumps(obj,allow_nan=False))
    commit()
    return obj

def host(c):
    assert base.digest('/p130.npz')==c['data']
    weights=Path('/weights/mone128/model.safetensors')
    assert base.digest(weights)==base.contract('random')['model']
    folder=Path('/tmp/qwen129')
    folder.mkdir(exist_ok=True)
    (folder/'model.safetensors').symlink_to(weights)
    (folder/'config.json').write_text(base.CONFIG)
    model=base.Qwen2ForCausalLM.from_pretrained(folder,dtype=torch.bfloat16,attn_implementation='sdpa').cuda()
    data={k:torch.tensor(v,dtype=torch.long,device='cuda') for k,v in np.load('/p130.npz').items()}
    return model,data


@app.function(image=image,cpu=3,memory=24576,gpu='A100-40GB',timeout=LIMIT,
    volumes=volumes,retries=0,max_containers=8,single_use_containers=True)
def train(c):
    start=time.monotonic()
    assert c==config(c['arm'],c['seed'])
    model,data=host(c)
    return fit(model,data,c,Path('/artifacts/output')/NAME/c['name'],base.artifacts.commit,start)
