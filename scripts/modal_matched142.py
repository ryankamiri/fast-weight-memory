"""Common memory-only query interface, fixed-price architecture screen 142."""
from pathlib import Path
from types import SimpleNamespace
import hashlib, json, math, time, re
import modal
import numpy as np
from jaxtyping import Float, Int
import torch
from torch import nn
from torch.nn import functional as F
from tokenizers import Tokenizer
from architectures.taal.qwen import head_memory as hm
from scripts import modal_mone135 as bank
from scripts.modal_mone139 import source, volumes, base, m
DIR=bank.DIR.parent/'142_matched_architectures'
NAME='taal-142-matched-architectures'
LIMIT=1360
ARMS={'A':'rms-direct','D':'virtual-kv','J':'rms-dual','M':'mone','B':'banks-ce','C':'banks-contrast','H':'banks-contrast-dual'}
RATES=(.0003,.001)
DATA={'data.npz':'214499b720ed345fb7865414ef850c53c690afa1916a4155f98e4937843b26d9',
      'transfer.json':'94d49bd151f00a3710fd651b19917808b3b2595a750083e192a68b3fb2f7c85d',
      'tokenizer.json':'c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539'}
app=modal.App(NAME,include_source=False)
image=source
for filename in DATA:
    image=image.add_local_file((base.DIR if filename=='tokenizer.json' else DIR)/filename,'/'+filename)

def config(arm,rate,seed):
    assert arm in ARMS and rate in RATES and seed in (1420,1421,1422)
    c=bank.config('contrast-617')
    c.pop('data')
    c.update(arm=arm,name=f'{arm}-{ARMS[arm]}-lr{int(rate*10000)}-s{seed}',lr=rate,seed=seed,segment=128,
             lr_proj=rate*.05,router_lr=rate*3,router_seed=seed+31,files=DATA,model=base.contract('random')['model'],
             clean=arm in 'BCH',delta=arm in 'BCH',banks=arm in 'BCH',route=arm in 'BCH',contrast=arm in 'CH',
             steps=768,updates=768,precision='fp32',layers=[10,15,20] if arm in 'ADJ' else list(range(24)),
             split='dev' if seed==1420 else 'test')
    c['sources'] += [base.digest(path) for path in (hm.__file__,__file__)]
    return c

def setup(model,c):
    model.requires_grad_(False).eval()
    if c['arm'] in 'ADJ':
        cfg=SimpleNamespace(num_attention_heads=model.config.num_attention_heads,head_dim=model.model.layers[0].self_attn.head_dim,
                            hidden_size=model.config.hidden_size)
        mem=nn.ModuleDict()
        for i in c['layers']:
            torch.manual_seed(c['seed']+i)
            mem[str(i)]=hm.HeadMemory(cfg,'shared')
        mem.to(model.device)
        opt=torch.optim.AdamW([dict(params=list(mem.parameters()),lr=c['lr'],peak=c['lr'])],betas=(.9,.95),weight_decay=.1)
    else:
        mem,opt=bank.prev.setup(model,c)
        bank.add_router(mem,opt,model,c)
    return mem,opt

def local(model,mem,x,c,write,states=None):
    # Simultaneous 128-token blocks for the head-memory models. MoNe writes
    # sequentially through bank.encode. All queries start with a fresh KV cache.
    arm=c['arm']
    x=model.model.embed_tokens(x)
    n,t,_=x.shape
    pos: Int[torch.Tensor, "S"] = torch.arange(t,device=x.device)
    idx=pos%c['segment'] if write else pos
    rope=model.model.rotary_emb(x,idx[None])
    mask=pos[:,None]>=pos[None,:]
    if write:mask=mask & ((pos[:,None]//c['segment'])==(pos[None,:]//c['segment']))
    state={}
    route=bank.mix(mem,x,False) if c['banks'] else None
    for i,l in enumerate(model.model.layers):
        a=l.self_attn
        u=l.input_layernorm(x)
        raw=[p(u) for p in (a.q_proj,a.k_proj,a.v_proj)]
        def heads(z: Float[torch.Tensor, "B S D_proj"]) -> Float[torch.Tensor, "B h S d_head"]:
            return z.view(n, t, -1, a.head_dim).transpose(1, 2)
        q,k,v=map(heads,raw)
        qr,kr=m.apply_rotary_pos_emb(q,k,*rope)
        h=direct=None
        if arm in 'ADJ':
            if str(i) in mem:
                mod=mem[str(i)]
                if write:
                    def observe(j,aa,bb,ma,mb):
                        if j==t:state[i]=(aa,bb)
                    mod.state_observer=observe
                    r=mod(u,q.transpose(1,2),k.transpose(1,2),v.transpose(1,2))
                    del mod.state_observer
                else:
                    aa,bb=states[i]
                    z=F.rms_norm(q.transpose(1,2),(a.head_dim,),eps=1e-6)
                    z=z.reshape(n,1,-1,a.head_dim)
                    r=(F.silu(z@aa)@bb).reshape(n,t,-1,a.head_dim)
                y=(F.rms_norm(r,(a.head_dim,))*mod.gate.tanh()).flatten(2)
                if arm in 'DJ':h=a.o_proj(y)
                if arm in 'AJ':direct=y
        else:
            assert not write
            h,_=bank.layer(mem[i],u,raw,rope,states[i],a.head_dim,False,route)
            if arm=='H':direct=h
        if h is not None:
            _,mk=m.apply_rotary_pos_emb(q,heads(a.k_proj(h)),*rope)
            kr=torch.cat((kr,mk),2)
            v=torch.cat((v,heads(a.v_proj(h))),2)
        copies=q.size(1)//kr.size(1)
        z=F.scaled_dot_product_attention(qr,kr.repeat_interleave(copies,1),v.repeat_interleave(copies,1),
                 attn_mask=mask.repeat(1,2) if h is not None else mask,scale=a.scaling)
        z=z.transpose(1,2).flatten(2)
        x=x+a.o_proj(z if direct is None else z+direct)
        x=x+l.mlp(l.post_attention_layernorm(x))
        if write and i==c['layers'][-1]:break
    if write:return state
    return model.lm_head(model.model.norm(x[:,-1])).float()

def encode(model,mem,ctx,c,repeat=1,off=False):
    if c['arm'] in 'ADJ':
        assert ctx.size(1)%8==0
        if off:return {int(i):(r.a.unsqueeze(0),r.b.unsqueeze(0)) for i,r in mem.items()}
        state=local(model,mem,ctx,c,True)
        return {i:tuple(t.repeat_interleave(repeat,0) for t in st) for i,st in state.items()}
    if off:return [(tuple(F.normalize(F.normalize(t,dim=-2),dim=-2) for t in l.initial.unbind()),None) for l in mem]
    state=bank.encode(model,mem,ctx,c['segment'])
    return [(tuple(t.repeat_interleave(repeat,0) for t in ws),None) for ws,_ in state]

def predict(model,mem,x,c,multi,off=False):
    n=c['segment']*2
    k=2 if multi else 1
    if multi:assert torch.equal(x[::2,:n],x[1::2,:n])
    st=encode(model,mem,x[::k,:n],c,k,off)
    return local(model,mem,x[:,n:-1],c,False,st)

def update(model,mem,opt,b,c,i,multi):
    opt.zero_grad(set_to_none=True)
    for g in opt.param_groups:
        w=c['warmup']
        g['lr']=g['peak']*i/w if i<=w else 1e-5+(g['peak']-1e-5)*.5*(1+math.cos(math.pi*(i-w)/(c['updates']-w)))
    p=next(mem.parameters())
    old=p.detach().clone()
    ce=penalty=0.
    for x in b.split(c['micro']):
        z=predict(model,mem,x,c,multi)
        loss: Float[torch.Tensor, ""] = F.cross_entropy(z,x[:,-1])*len(x)/len(b)
        ce+=loss.detach().item()
        if c['contrast'] and multi:
            q=model.model.embed_tokens(x[:,2*c['segment']:-1])
            gates=bank.mix(mem,q,False)[:,0,-1,0].reshape(-1,2)
            reg=.5*(1+gates.prod(1)).mean()*len(x)/len(b)
            penalty+=reg.detach().item()
            loss=loss+reg
        loss.backward()
    norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
        mem.parameters(), 1.0, error_if_nonfinite=True
    )
    opt.step()
    change=(old-p.detach()).abs().max().item()
    assert math.isfinite(change+ce+penalty) and (change>0 or i>1)
    return dict(step=i,nll=ce,aux=penalty,multi=multi,change=change,grad=norm.item(),lr=[g['lr'] for g in opt.param_groups])

@torch.no_grad()
def measure(model,mem,data,c,multi,off=False):
    z=torch.cat([predict(model,mem,x,c,multi,off) for x in data.split(8)])
    assert z.isfinite().all()
    y=data[:,-1]
    j=torch.arange(len(y),device=y.device)
    margin=z[j,y]-z[j,y[j^1]]
    target=z[j,y]
    pred: Int[torch.Tensor, "B"] = z.argmax(1)
    hit=pred==y
    return dict(pred=pred.tolist(),target=y.tolist(),nll=F.cross_entropy(z,y,reduction='none').tolist(),
                margin=margin.tolist(),rank=((z>target[:,None]).sum(1)+1).tolist(),hits=int(hit.sum()),
                both=int(hit.view(-1,2).all(1).sum()),all4=int(hit.view(-1,4).all(1).sum()))

@torch.no_grad()
def transfer(model,mem,c,external,tok):
    results={}
    for task,group in external.items():
        results[task]=[]
        for row in group['rows']:
            ctx=torch.tensor([row['ctx']],device=model.device)
            st=encode(model,mem,ctx,c)
            ans=[]
            for _ in range(10):
                q=torch.tensor([row['q']+ans],device=model.device)
                token=int(local(model,mem,q,c,False,st).argmax(1))
                if token in (151643,151645):break
                ans.append(token)
            text=tok.decode(ans)
            pattern=r'(?<!\d)\d{7}(?!\d)' if task.startswith('niah') else r'\b(?:office|hallway|bathroom|garden|kitchen|bedroom)\b'
            match=re.search(pattern,text.lower())
            results[task].append(dict(index=row['index'],gold=row['gold'],pred=text,ids=ans,
                                      hit=bool(match and match[0]==row['gold'])))
    return results

def fit(model,data,c,out,commit,external,tok,start,pause=None):
    mem,opt=setup(model,c)
    out.mkdir(exist_ok=True,parents=True)
    path=out/'latest.pt'
    def restore():
        ck=torch.load(path,map_location=model.device,weights_only=True)
        assert ck['contract']==c
        mem.load_state_dict(ck['mem'])
        opt.load_state_dict(ck['opt'])
        torch.set_rng_state(ck['rng'].cpu())
        if model.device.type=='cuda':torch.cuda.set_rng_state(ck['gpu'].cpu())
        assert opt.state and all(v['step'].item()==len(ck['steps']) for v in opt.state.values())
        return ck['steps'],ck['probes']
    steps,probes=restore() if path.exists() else ([],[])
    def elapsed():return time.monotonic()-start
    def panel(k):return data[c['split']+'_'+k]
    def log(x):return json.dumps(x,allow_nan=False)
    for j in range(len(steps),c['updates']):
        form,ix,multi=data['order'][j]
        row=update(model,mem,opt,data['t'+str(form)][ix],c,j+1,bool(multi))
        row.update(elapsed=elapsed(),form=form)
        steps.append(row)
        i=j+1
        if i==1 or i%64==0 or i==c['updates']:
            print(c['name'],i,row['nll'],row['change'],round(elapsed()),flush=True)
            (out/'updates.json').write_text(log(steps))
            if i==1:commit()
        if i%192==0 or i==c['updates'] or i==pause:
            if i%192==0:
                probes.append(dict(step=i,train=measure(model,mem,data['t0'][1],c,True)))
            tmp=out/'saving.pt'
            torch.save(dict(contract=c,mem=mem.state_dict(),opt=opt.state_dict(),steps=steps,probes=probes,
                            rng=torch.get_rng_state(),gpu=torch.cuda.get_rng_state() if model.device.type=='cuda' else None),tmp)
            tmp.replace(path)
            commit()
            if i==pause:return
    train_seconds=elapsed()
    ref=measure(model,mem,panel('multi')[:8],c,True)
    assert restore()[0]==steps and ref==measure(model,mem,panel('multi')[:8],c,True)
    scores={k:measure(model,mem,panel(k),c,k!='single') for k in ('single','multi','names','unseen','reword')}
    for k in ('single','multi'):
        scores[k+'_off']=measure(model,mem,panel(k),c,k!='single',True)
    exposed=[]
    for form,ix,multi in data['order'][-16:]:
        exposed.append(measure(model,mem,data['t'+str(form)][ix],c,bool(multi)))
    bench=transfer(model,mem,c,external,tok) if c['split']=='test' else {}
    nstate=sum(x.a.numel()*4 for x in mem.values()) if c['arm'] in 'ADJ' else sum(x.initial.numel()*2*(2 if c['banks'] else 1) for x in mem)
    obj=dict(contract=c,steps=steps,probes=probes,sha=base.digest(path),scores=scores,exposed=exposed,transfer=bench,
             params=sum(p.numel() for p in mem.parameters()),state_bytes=nstate*4,train_seconds=train_seconds,
             peak=torch.cuda.max_memory_allocated() if model.device.type=='cuda' else 0,seconds=elapsed())
    (out/'result.json').write_text(log(obj))
    commit()
    return obj

def panels(c,path,device):
    d=np.load(path)
    return dict(order=d['order'+str(c['seed'])].tolist(),
        **{f't{i}':torch.tensor(d[f"t{c['seed']}_{i}"],device=device,dtype=torch.long) for i in range(4)},
        **{key:torch.tensor(d[key],device=device,dtype=torch.long) for key in d.files if key.startswith(c['split']+'_')})

@app.function(image=image,cpu=3,memory=24576,gpu='A100-40GB',timeout=LIMIT,volumes=volumes,
              retries=0,max_containers=10,single_use_containers=True)
def train(c):
    start=time.monotonic()
    assert c==config(c['arm'],c['lr'],c['seed'])
    for path,sha in DATA.items():assert base.digest('/'+path)==sha
    weights=Path('/weights/mone128/model.safetensors')
    assert base.digest(weights)==c['model']
    folder=Path('/tmp/qwen142')
    folder.mkdir(exist_ok=True)
    (folder/'model.safetensors').symlink_to(weights)
    (folder/'config.json').write_text(base.CONFIG)
    torch.backends.cuda.matmul.allow_tf32=False
    model=base.Qwen2ForCausalLM.from_pretrained(folder,dtype=torch.float32,attn_implementation='sdpa').cuda()
    data=panels(c,'/data.npz','cuda')
    ext=json.loads(Path('/transfer.json').read_text())
    return fit(model,data,c,Path('/artifacts/output')/NAME/c['name'],base.artifacts.commit,ext,
               Tokenizer.from_file('/tokenizer.json'),start)
