"""Single-fact vanilla MoNe. Vary only K/V adapter width and training vocabulary."""
from scripts import modal_mone129 as ref
from jaxtyping import Float, Int
from scripts.modal_mone129 import base,m,volumes,source,nn,F,torch,np,modal,math,time,json,Path
DIR=ref.DIR.parent/'139_mone_single'
NAME='taal-mone139-single'
app=modal.App(NAME,include_source=False)
image=source.add_local_file(DIR/'panels.npz','/p139.npz')
LIMIT=1260
ARMS=dict(A='native-32',B='expanded-32',C='native-512',D='expanded-512')
def config(a):
    c=ref.config('A',717)
    c.update(arm=a,name=a+'-'+ARMS[a],expanded=a in 'BD',domain='wide' if a in 'CD' else 'narrow',
        data='1ae9f38445a5dd731d6da5c70f0765d97f99d0aaa28228253e7db47f04fb4f39',micro=4)
    c['sources'].append(base.digest(Path(__file__)))
    return c

class Expanded(m.Memory):
    def forward(self,x,raw,rope,state,dim,write):
        w,mu=state
        q=self.address(raw[0]+self.lora[0](x),0)
        z=F.rms_norm(m.read(q,w).float(),(self.w,),eps=1e-6)
        out=(z.transpose(1,2)*F.silu(self.gate(x)).unsqueeze(-1)).flatten(2)
        if not write:return out,None
        b,t,d=x.shape
        def project(i):
            grouped=raw[i].reshape(b,t,-1,dim)
            up=grouped.repeat_interleave(d//raw[i].size(-1),2)
            return (up+self.lora[i](x).reshape_as(up)).transpose(1,2)
        k,v=project(1),project(2)
        _,k=m.apply_rotary_pos_emb(k,k,*rope)
        k=self.address(k.transpose(1,2).flatten(2),1)
        v=self.split(F.silu(v.transpose(1,2).flatten(2)))
        eta=F.softplus(self.lr(x)).transpose(1,2).unsqueeze(-1)
        beta=self.decay(x.mean(1)).sigmoid()[:,:,None,None]
        with torch.autocast(x.device.type,enabled=False):
            return out,m.step(w,mu,k.float(),v.float(),eta.float(),beta.float())

def setup(model,c):
    torch.manual_seed(c['seed'])
    model.requires_grad_(False).eval()
    cls=Expanded if c['expanded'] else m.Memory
    mem=nn.ModuleList(cls(l.self_attn) for l in model.model.layers).to(model.device)
    if c['expanded']:
        for r in mem:
            for i in (1,2):
                r.lora[i][1]=nn.Linear(128,model.config.hidden_size,bias=False,device=model.device)
                nn.init.zeros_(r.lora[i][1].weight)
    groups=[dict(params=[p for k,p in mem.named_parameters() if ('.lora.' in k)==flag],lr=lr,peak=lr)
            for flag,lr in [(False,c['lr']),(True,c['lr_proj'])]]
    return mem,torch.optim.AdamW(groups,betas=(.9,.95),weight_decay=.1)

def forward(model,mem,x,c,off=False):
    size=c['segment']
    if off:
        w=[(tuple(F.normalize(F.normalize(t,dim=-2),dim=-2) for t in l.initial.unbind()),None) for l in mem]
    else:w=m.encode(model,mem,x[:,:2*size],size)
    return m.segment(model,mem,x[:,2*size:-1],w)[:,0]
def update(model,mem,opt,x,i,c):
    opt.zero_grad(set_to_none=True)
    h=c['warmup']
    for g in opt.param_groups:
        g['lr']=g['peak']*i/h if i<=h else 1e-5+(g['peak']-1e-5)*.5*(1+math.cos(math.pi*(i-h)/(c['updates']-h)))
    param=mem[-1].gate.weight
    before=param.detach().clone()
    loss=0.
    for b in x.split(c['micro']):
        with torch.autocast(x.device.type,dtype=torch.bfloat16,enabled=x.is_cuda):
            z=forward(model,mem,b,c)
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
def score(model,mem,x,c,off=False):
    with torch.autocast(x.device.type,dtype=torch.bfloat16,enabled=x.is_cuda):
        z=torch.cat([forward(model,mem,b,c,off) for b in x.split(8)])
    assert z.isfinite().all()
    y=x[:,-1]
    pred: Int[torch.Tensor, "B"] = z.argmax(1)
    margin: Float[torch.Tensor, "R 1"] = z.gather(1,y[:,None])-z.gather(1,y.view(-1,2).flip(1).reshape(-1,1))
    rank=(z>z.gather(1,y[:,None])).sum(1)+1
    return dict(rank=rank.tolist(),pred=pred.tolist(),target=y.tolist(),margin=margin.flatten().tolist(),nll=F.cross_entropy(z,y,reduction='none').tolist(),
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
    train=data[c['domain']]
    assert len(train)==c['updates']*c['batch']
    count=sum(p.numel() for p in mem.parameters())
    if model.config.hidden_size==896:assert count==(31310112 if c['expanded'] else 26591520)
    if not probes:probes.append(dict(step=0,held=score(model,mem,data['common'][:16],c)))
    for i in range(len(steps)+1,c['updates']+1):
        idx=(i-1)*c['batch']%len(train)
        row=update(model,mem,opt,train[idx:idx+c['batch']],i,c)
        row['elapsed']=time.monotonic()-start
        steps.append(row)
        if i in (1,25) or i%64==0:
            probe=score(model,mem,data['common'][:16],c)
            probes.append(dict(step=i,held=probe))
            print(c['name'],i,row['nll'],row['change'],probe['both'],round(row['elapsed']),flush=True)
        stop=i==pause or row['elapsed']>LIMIT-110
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
    scores={k:score(model,mem,data[k],c) for k in ('common','extra','novel')}
    scores['off']=score(model,mem,data['common'],c,True)
    scores['exposed']=score(model,mem,train[::max(1,len(train)//256)],c)
    obj=dict(parameters=count,contract=c,steps=steps,probes=probes,sha=base.digest(path),scores=scores,seconds=time.monotonic()-start)
    (out/'result.json').write_text(json.dumps(obj,allow_nan=False))
    commit()
    return obj

def host(c):
    assert base.digest('/p139.npz')==c['data']
    weights=Path('/weights/mone128/model.safetensors')
    assert base.digest(weights)==base.contract('random')['model']
    folder=Path('/tmp/qwen139')
    folder.mkdir(exist_ok=True)
    (folder/'model.safetensors').symlink_to(weights)
    (folder/'config.json').write_text(base.CONFIG)
    model=base.Qwen2ForCausalLM.from_pretrained(folder,dtype=torch.bfloat16,attn_implementation='sdpa').cuda()
    data={k:torch.tensor(v,dtype=torch.long,device='cuda') for k,v in np.load('/p139.npz').items()}
    return model,data

volumes={'/artifacts':base.artifacts,'/weights':base.cache.with_mount_options(read_only=True)}
@app.function(image=image,cpu=3,memory=24576,gpu='A100-40GB',timeout=LIMIT,
    volumes=volumes,retries=0,max_containers=4,single_use_containers=True)
def train(c):
    start=time.monotonic()
    assert c==config(c['arm'])
    model,data=host(c)
    return fit(model,data,c,Path('/artifacts/output')/NAME/c['name'],base.artifacts.commit,start)
