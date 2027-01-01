"""Counterbalanced MoNe transfer on frozen Qwen2.5."""
from scripts import modal_mone128 as base
from scripts.modal_resources import image as source
from pathlib import Path
from jaxtyping import Float, Int
import json,math,time,torch,modal,numpy as np
from torch import nn
from torch.nn import functional as F
m=base.m
DIR=base.DIR.parent/'129_mone'
NAME='taal-mone129-swap'
app=modal.App(NAME,include_source=False)
image=source.add_local_file(DIR/'panels.npz','/p129.npz')
ARMS=dict(A='control',B='fixed',C='gain10',D='fixed-gain10',E='dense',F='dense-fixed-gain10')
LIMIT=1030
def config(a,seed):
    return dict(name=a+'-'+ARMS[a]+'-'+str(seed),seed=seed,arm=a,fixed=a in 'BDF',gain=10 if a in 'CDF' else 1,
        dense=a in 'EF',warmup=25,updates=512,batch=8,micro=4,segment=512,lr=.001,lr_proj=.00005,
        data='ab99399b67bc2b3ac39297675b77e3b2907fa5a299e39da71274ac8c930d5c69',
        sources=base.contract('random')['source']+[base.digest(Path(__file__))])

class Wide(m.Memory):
    def forward(
        self,
        x: Float[torch.Tensor, "B S D_model"],
        raw: list[Float[torch.Tensor, "B S D_proj"]],
        rope: tuple[Float[torch.Tensor, "1 S d_head"], Float[torch.Tensor, "1 S d_head"]],
        state,
        dim,
        write,
    ):
        if hasattr(self,'wide'):
            raw=[p(x) for p in self.wide]
        w,mu=state
        q: Float[torch.Tensor, "B H S d_m"] = self.address(
            raw[0] if hasattr(self, "wide") else raw[0] + self.lora[0](x), 0
        )
        r: Float[torch.Tensor, "B H S d_m"] = m.read(q,w)
        g: Float[torch.Tensor, "B S H 1"] = F.silu(self.gate(x)).unsqueeze(-1)
        out: Float[torch.Tensor, "B S H*d_m"] = (
            F.rms_norm(r.float(), (self.w,), eps=1e-6).transpose(1, 2) * g
        ).flatten(2)
        if not write:return out,None
        b,t,d=x.shape
        k,v=[(raw[i] if hasattr(self,'wide') else raw[i]+self.lora[i](x)).view(b,t,-1,dim).transpose(1,2) for i in (1,2)]
        _,k=m.apply_rotary_pos_emb(k,k,*rope)
        def expand(z: Float[torch.Tensor, "B h_kv S d_head"]) -> Float[torch.Tensor, "B S D_model"]:
            return z.repeat_interleave(d//dim//z.size(1),1).transpose(1,2).flatten(2)
        k: Float[torch.Tensor, "B H S d_m"] = self.address(expand(k),1)
        v: Float[torch.Tensor, "B H S d_m"] = self.split(F.silu(expand(v)))
        eta: Float[torch.Tensor, "B H S 1"] = F.softplus(self.lr(x)).transpose(1,2).unsqueeze(-1)*self.gain
        beta: Float[torch.Tensor, "B H 1 1"] = self.decay(x.mean(1)).sigmoid()[:,:,None,None]
        with torch.autocast(x.device.type,enabled=False):
            return out,m.step(w,mu,k.float(),v.float(),eta.float(),beta.float())

def setup(model,c):
    torch.manual_seed(c['seed'])
    model.requires_grad_(False).eval()
    mem=nn.ModuleList(Wide(l.self_attn) for l in model.model.layers).to(model.device)
    for l,r in zip(model.model.layers,mem):
        r.gain=c['gain']
        r.initial.requires_grad_(not c['fixed'])
        if c['dense']:
            del r.lora
            a=l.self_attn
            d=a.q_proj.out_features
            r.wide=nn.ModuleList()
            for p in [a.q_proj,a.k_proj,a.v_proj]:
                z=nn.Linear(d,d,bias=p.bias is not None,device=model.device)
                for dst,src in zip(z.parameters(),p.parameters()):
                    dst.data.copy_(src.reshape(-1,a.head_dim,*src.shape[1:]).repeat_interleave(d//p.out_features,0).reshape_as(dst))
                r.wide.append(z)
    groups=[dict(params=[p for k,p in mem.named_parameters() if p.requires_grad and ('.lora.' in k or '.wide.' in k)==flag],lr=lr,peak=lr)
            for flag,lr in [(False,c['lr']),(True,c['lr_proj'])]]
    return mem,torch.optim.AdamW(groups,betas=(.9,.95),weight_decay=.1)

def forward(model, mem, x: Int[torch.Tensor, "R S"], c, off=False) -> Float[torch.Tensor, "R vocab_size"]:
    size=c['segment']
    assert torch.equal(x[::2,:2*size],x[1::2,:2*size])
    if off:
        w=[(tuple(F.normalize(F.normalize(t,dim=-2),dim=-2) for t in l.initial.unbind()),None) for l in mem]
    else:
        state=m.encode(model,mem,x[::2,:2*size],size)
        w=[(tuple(t.repeat_interleave(2,0) for t in ws),None) for ws,_ in state]
    return m.segment(model,mem,x[:,2*size:-1],w)[:,0]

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
    assert base.digest('/p129.npz')==c['data']
    weights=Path('/weights/mone128/model.safetensors')
    assert base.digest(weights)==base.contract('random')['model']
    folder=Path('/tmp/qwen129')
    folder.mkdir(exist_ok=True)
    (folder/'model.safetensors').symlink_to(weights)
    (folder/'config.json').write_text(base.CONFIG)
    model=base.Qwen2ForCausalLM.from_pretrained(folder,dtype=torch.bfloat16,attn_implementation='sdpa').cuda()
    data={k:torch.tensor(v,dtype=torch.long,device='cuda') for k,v in np.load('/p129.npz').items()}
    return model,data

volumes={'/artifacts':base.artifacts,'/weights':base.cache.with_mount_options(read_only=True)}
@app.function(image=image,cpu=3,memory=24576,gpu='A100-40GB',timeout=LIMIT,
    volumes=volumes,retries=0,max_containers=12,single_use_containers=True)
def train(c):
    start=time.monotonic()
    assert c==config(c['arm'],c['seed'])
    model,data=host(c)
    return fit(model,data,c,Path('/artifacts/output')/NAME/c['name'],base.artifacts.commit,start)
