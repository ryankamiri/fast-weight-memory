"""Selection diagnostic, no oracle positions or labels in the model."""
from scripts import modal_mone131 as parent_run
from scripts import modal_mone130 as prev
from scripts.modal_mone130 import base,m,source,volumes
from jaxtyping import Bool, Float, Int
import time,torch,json,numpy as np,modal,math
from torch.nn import functional as F
from pathlib import Path
from scripts import modal_mone132 as original
from scripts import modal_mone133 as teacher
DIR=prev.DIR.parent/'135_mone_fresh'
NAME='taal-mone135-fresh'
app=modal.App(NAME,include_source=False)
image=parent_run.image
LIMIT=1350
ARMS=[f"{variant}-{seed}" for seed in (617,717,817) for variant in ('plain','contrast')]
def config(a):
    assert a in ARMS
    variant,seed=a.split('-')
    c=teacher.config('b')
    c.update(name=a,arm=a,parent=None,seed=int(seed),router_seed=int(seed)+31,
        updates=768,lr=.001,contrast=variant=='contrast')
    c['sources'].append(base.digest(Path(__file__)))
    return c

def batch(a,i,data):
    t=data['train']
    ix=(i-1)*8%len(t)
    return t[ix:ix+8]

def add_router(mem,opt,model,c):
    if c['route']:
        torch.manual_seed(c["router_seed"])
        net=torch.nn.Linear(model.config.hidden_size,2,bias=False,device=model.device)
        torch.nn.init.normal_(net.weight,std=0.02)
        mem[0].routing=net
        opt.add_param_group(dict(params=list(net.parameters()),lr=c['router_lr'],peak=c['router_lr']))

def mix(mem, x: Float[torch.Tensor, "B S D_model"], write) -> Float[torch.Tensor, "B 1 S 1"] | None:
    z: Float[torch.Tensor, "B 1 S 1"] | None = original.mix(mem,x,write)
    if not write:
        mode=mem[0].cfg.get('ablation')
        if mode=='flip':return -z
        if mode=='uniform':return z*0
    return z

WORDS=[12406, 7324]
def layer(
    r,
    x: Float[torch.Tensor, "B S D_model"],
    raw: list[Float[torch.Tensor, "B S D_proj"] | None],
    rope: tuple[Float[torch.Tensor, "1 S d_head"], Float[torch.Tensor, "1 S d_head"]],
    state,
    dim,
    write,
    route: Float[torch.Tensor, "B 1 S 1"] | None,
):
    w,mu=state
    c=r.cfg
    out: Float[torch.Tensor, "B S H*d_m"] | None = None
    if not (write and c['clean']):
        q: Float[torch.Tensor, "B H S d_m"] = r.address(raw[0]+r.lora[0](x),0)
        if c['delta'] and not write:
            with torch.autocast(x.device.type,enabled=False):
                z0: Float[torch.Tensor, "B H S d_m"] = m.read(
                    q.float(), F.normalize(F.normalize(r.initial, dim=-2), dim=-2).unbind()
                )
                if c['banks'] and w[0].ndim==5:
                    ra: Float[torch.Tensor, "B H S d_m"] = m.read(q.float(),tuple(t[:,0] for t in w))
                    rb: Float[torch.Tensor, "B H S d_m"] = m.read(q.float(),tuple(t[:,1] for t in w))
                    g=route if route is not None else 0.
                    z: Float[torch.Tensor, "B H S d_m"] = (ra+rb)*.5-z0+(ra-rb)*.5*g
                else:
                    z=m.read(q.float(),w)-z0
                    if route is not None:
                        sign: Float[torch.Tensor, "1 H 1 1"] = q.new_tensor([1,-1,1,-1])[None,:,None,None]
                        z=z*(1+route*sign)
                z=F.rms_norm(z,(r.w,),eps=1e-12)
        else:z=F.rms_norm(m.read(q,w).float(),(r.w,),eps=1e-6)
        if route is not None and not c['banks']:
            z=z*(1+route*sign)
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
        if c['banks']:
            g=route if route is not None else 0.
            g=g*eta.new_tensor([1,-1])[None,:,None,None,None] if route is None else g[:,None]*eta.new_tensor([1,-1])[None,:,None,None,None]
            if w[0].ndim==5:
                w=tuple(t.flatten(0,1) for t in w)
                mu=tuple(t.flatten(0,1) for t in mu)
            eta=(eta[:,None]*(1+g)).flatten(0,1)
            wk,mm=m.step(w,mu,k.float().repeat_interleave(2,0),v.float().repeat_interleave(2,0),eta.float(),beta.float().repeat_interleave(2,0))
            return out,tuple(tuple(t.unflatten(0,(b,2)) for t in st) for st in (wk,mm))
        if route is not None:
            eta=eta*(1+route*eta.new_tensor([1,-1,1,-1])[None,:,None,None])
        return out,m.step(w,mu,k.float(),v.float(),eta.float(),beta.float())

def segment(model, mem, ids: Int[torch.Tensor, "B S"], states, write=False, last=1):
    x: Float[torch.Tensor, "B S D_model"] = model.model.embed_tokens(ids)
    route: Float[torch.Tensor, "B 1 S 1"] | None = mix(mem,x,write)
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
            h,s=layer(mem[i],u,raw,rope,states[i],a.head_dim,write,route)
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
            val: Float[torch.Tensor, ""] = F.cross_entropy(z,b[:,-1])
            if c['contrast']:
                # Both questions share the same context. Encourage opposite routes,
                # with no preferred sign or access to targets or record positions.
                q: Float[torch.Tensor, "R_micro S_query D_model"] = model.model.embed_tokens(
                    b[:, 2 * c["segment"] : -1]
                )
                gates: Float[torch.Tensor, "B_micro 2"] = mix(mem,q,False)[:,0,-1,0].reshape(-1,2)
                val=val+.5*(1+gates.prod(1)).mean()
            if c['paired']:
                gold: Int[torch.Tensor, "R_micro"] = b[:,-1]
                other: Int[torch.Tensor, "R_micro"] = gold.view(-1,2).flip(1).flatten()
                margin: Float[torch.Tensor, "R_micro 1"] = z.gather(1,gold[:,None])-z.gather(1,other[:,None])
                val=val+F.softplus(-margin.reshape(-1,2).mean(1)).mean()
            val=val*len(b)/len(x)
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

def fit(model,data,c,out,commit,start,parent=None,pause=None):
    mem,opt=prev.setup(model,c)
    out.mkdir(parents=True,exist_ok=True)
    path=out/'latest.pt'
    def restore():
        ck=torch.load(path,map_location=model.device,weights_only=True)
        assert ck['contract']==c
        mem.load_state_dict(ck['mem'])
        opt.load_state_dict(ck['opt'])
        torch.set_rng_state(ck['rng'].cpu())
        if model.device.type=='cuda':torch.cuda.set_rng_state(ck['gpu'].cpu())
        assert opt.state and all(opt.state[p]['step'].item()==len(ck['steps'])+(ck['prior'] if i<2 else 0) for i,g in enumerate(opt.param_groups) for p in g['params'] if p in opt.state)
        return ck['steps'],ck['probes'],ck['prior']
    prior=0
    if path.exists():
        add_router(mem,opt,model,c)
        steps,probes,prior=restore()
    else:
        if c['parent']:
            assert base.digest(parent)==c['parent']
            ck=torch.load(parent,map_location=model.device,weights_only=True)
            assert ck['contract']['arm'] in ('M','S') and len(ck['steps'])==ck['contract']['updates']
            mem.load_state_dict(ck['mem'])
            opt.load_state_dict(ck['opt'])
            prior=len(ck['steps'])+ck['prior']
            assert all(s['step'].item()==prior for s in opt.state.values())
            torch.set_rng_state(ck['rng'].cpu())
            if model.device.type=='cuda':torch.cuda.set_rng_state(ck['gpu'].cpu())
            for g,lr in zip(opt.param_groups,[c['lr'],c['lr_proj']]):g['peak']=lr
            del ck
        add_router(mem,opt,model,c)
        steps=[]
        probes=[dict(step=0,**{k:score(model,mem,data[k],c) for k in ('held','fresh','freshB')})]
    for i in range(len(steps)+1,c['updates']+1):
        row=update(model,mem,opt,batch(c['arm'],i,data),i,c)
        row['elapsed']=time.monotonic()-start
        steps.append(row)
        if i in (1,25) or i%96==0:
            probe=score(model,mem,data['held'][:16],c)
            probes.append(dict(step=i,held=probe,fresh=score(model,mem,data['fresh'][:16],c)))
            print(c['name'],i,row['nll'],row['change'],probe['hits'],probe['both'],round(row['elapsed']),flush=True)
        stop=i==pause or row['elapsed']>LIMIT-215
        if i%256==0 or i==c['updates'] or stop:
            tmp=out/'next.pt'
            torch.save(dict(contract=c,steps=steps,probes=probes,prior=prior,mem=mem.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),
                gpu=torch.cuda.get_rng_state() if model.device.type=="cuda" else None),tmp)
            tmp.replace(path)
            (out/'updates.json').write_text(json.dumps(steps,allow_nan=False))
            commit()
            if stop and i==pause:return
            if stop:break
    before=score(model,mem,data['held'][:4],c)
    assert restore()[0]==steps and score(model,mem,data['held'][:4],c)==before
    scores={k:score(model,mem,data[k],c) for k in ('held','layout','exposed','fresh','freshB','small_held')}
    scores['off']=score(model,mem,data['held'],c,True)
    scores['no_write_A']=score(model,mem,data['fresh'],c,True)
    for mode in ('flip','uniform'):
        c['ablation']=mode
        scores[mode]=score(model,mem,data['held'],c)
        del c['ablation']
    with torch.no_grad():
        q=model.model.embed_tokens(data['held'][:2,2*c['segment']:-1])
        routes=mix(mem,q,False)[:,0,-1,0].tolist()
    if scores['held']['hits']>=.8*len(data['held']) and scores['held']['both']>=.65*(len(data['held'])//2):
        scores['confirm']=score(model,mem,data['confirm'],c)
        scores['train']=score(model,mem,data['train'],c)
        alt=data['confirm'].clone()
        for a,b in [(32,34),(33,35)]:alt[alt==a]=b
        scores['renamed']=score(model,mem,alt,c)
    obj=dict(routes=routes,contract=c,steps=steps,probes=probes,sha=base.digest(path),scores=scores,seconds=time.monotonic()-start)
    (out/'result.json').write_text(json.dumps(obj,allow_nan=False))
    commit()
    return obj
def host(c):
    assert base.digest('/p131.npz')==c['data']
    weights=Path('/weights/mone128/model.safetensors')
    assert base.digest(weights)==base.contract('random')['model']
    folder=Path('/tmp/qwen129')
    folder.mkdir(exist_ok=True)
    (folder/'model.safetensors').symlink_to(weights)
    (folder/'config.json').write_text(base.CONFIG)
    model=base.Qwen2ForCausalLM.from_pretrained(folder,dtype=torch.bfloat16,attn_implementation='sdpa').cuda()
    data={k:torch.tensor(v,dtype=torch.long,device='cuda') for k,v in np.load('/p131.npz').items()}
    if c['lexical']:
        # Substitute distinct ordinary words in the input only. No answer labels used.
        for x in data.values():
            x[x==32]=WORDS[0]
            x[x==33]=WORDS[1]
    return model,data


@app.function(image=image,cpu=3,memory=24576,gpu='A100-40GB',timeout=LIMIT,
    volumes=volumes,retries=0,max_containers=8,single_use_containers=True)
def train(c):
    start=time.monotonic()
    assert c==config(c['arm'])
    model,data=host(c)
    return fit(model,data,c,Path('/artifacts/output')/NAME/c['name'],base.artifacts.commit,start)
