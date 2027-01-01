"""Matched data pilots for an independent Qwen2.5 MoNe port."""
import hashlib,json,math,time
from pathlib import Path
from jaxtyping import Float
import modal,torch,numpy as np
from torch.nn import functional as F
from transformers import Qwen2ForCausalLM
from architectures.taal.qwen import mone25 as m
from scripts.modal_resources import image as base,artifacts,cache,ROOT

NAME='taal-mone-data-128'
DIR=ROOT/'experiment_results/taal/128_mone_data'
ARMS=['locked','random','prose','compound']
app=modal.App(NAME,include_source=False)
image=base.add_local_file(DIR/'panels.npz','/panels.npz')
LIMIT=1400
def digest(f):
    with open(f,'rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def contract(arm):
    return dict(arm=arm,seed=717,updates=280,batch=16,micro=4,warmup=200,segment=512,
        model='fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe',
        panel='bf00c4a49fa25a17ad97db3ce67c7ef1e4293820416e9090360605ea0a76879b',
        source=[digest(Path(f)) for f in (__file__,m.__file__,ROOT/'architectures/taal/qwen/mone.py')])

def optimizer(mem):
    groups=[dict(params=[p for k,p in mem.named_parameters() if ('.lora.' in k)==flag],lr=lr,peak=lr)
            for flag,lr in [(False,.001),(True,.00005)]]
    return torch.optim.AdamW(groups,betas=(.9,.95),weight_decay=.1)

def update(model,mem,opt,x,i,c,n):
    opt.zero_grad(set_to_none=True)
    for g in opt.param_groups:
        peak=g['peak']
        g['lr']=peak*i/c['warmup'] if i<=c['warmup'] else 1e-5+(peak-1e-5)*.5*(1+math.cos(math.pi*(i-c['warmup'])/(c['updates']-c['warmup'])))
    before=mem[-1].initial.detach().clone()
    loss=0.
    for batch in x.split(c['micro']):
        with torch.autocast(x.device.type,dtype=torch.bfloat16,enabled=x.is_cuda):
            cut=2*c['segment']
            w=m.encode(model,mem,batch[:,:cut],c['segment'])
            z=m.segment(model,mem,batch[:,cut:-1],w,last=n)
            val: Float[torch.Tensor, ""] = (
                F.cross_entropy(z.flatten(0, 1), batch[:, -n:].flatten()) * len(batch) / len(x)
            )
        val.backward()
        loss+=val.detach()
    grad: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
        mem.parameters(), 1.0, error_if_nonfinite=True
    )
    opt.step()
    change=(before-mem[-1].initial).abs().max().item()
    assert change>0 and math.isfinite(loss.item())
    return dict(step=i,nll=loss.item(),grad=grad.item(),change=change,lr=[g['lr'] for g in opt.param_groups])

@torch.no_grad()
def score(model,mem,x,n,size,full=False):
    rows=[]
    for b in x.split(4):
        cut=size*2
        with torch.autocast(b.device.type,dtype=torch.bfloat16,enabled=b.is_cuda):
            state=None if full else m.encode(model,mem,b[:,:cut],size)
            q=b[:,0 if full else cut:-n]
            pred=[]
            for j in range(n):
                z=m.segment(model,None if full else mem,q,state)[:,0]
                assert torch.isfinite(z).all()
                p=z.argmax(-1)
                if not j:
                    nll=F.cross_entropy(z,b[:,-n],reduction='none')
                    margin=(z.gather(1,b[:,[-n]])-z.gather(1,b[:,[-n]].view(-1,2).flip(1).reshape(-1,1))).flatten()
                pred.append(p)
                q=torch.cat([q,p[:,None]],1)
        for y,t,l,g in zip(b[:,-n:].tolist(),torch.stack(pred,1).tolist(),nll.tolist(),margin.tolist()):
            rows.append(dict(target=y,pred=t,nll=l,margin=g))
    assert len(rows)==len(x)
    return rows

def fit(model,data,c,out,commit,start,pause=None):
    arm=c['arm']
    n=2 if arm=='compound' else 1
    mem=m.build(model,c['seed'])
    opt=optimizer(mem)
    out.mkdir(parents=True,exist_ok=True)
    path=out/'latest.pt'
    def restore():
        ck=torch.load(path,map_location=model.device,weights_only=True)
        assert ck['contract']==c
        mem.load_state_dict(ck['mem'])
        opt.load_state_dict(ck['opt'])
        torch.set_rng_state(ck['rng'].cpu())
        if model.device.type=='cuda':torch.cuda.set_rng_state(ck['gpu'].cpu())
        assert all(s['step'].item()==len(ck['steps']) for s in opt.state.values())
        return ck['steps']
    steps=restore() if path.exists() else []
    train=data[arm]
    for i in range(len(steps)+1,c['updates']+1):
        row=update(model,mem,opt,train[(i-1)*c['batch']:i*c['batch']],i,c,n)
        row['elapsed']=time.monotonic()-start
        steps.append(row)
        if i==1 or i%20==0:print(arm,row,flush=True)
        stop=i==pause or row['elapsed']>LIMIT-130
        if i%100==0 or i==c['updates'] or stop:
            tmp=out/'next.pt'
            torch.save(dict(contract=c,steps=steps,mem=mem.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),
                gpu=torch.cuda.get_rng_state() if train.is_cuda else None),tmp)
            tmp.replace(path)
            (out/'updates.json').write_text(json.dumps(steps,allow_nan=False))
            commit()
            if stop and i==pause:return
            if stop:break
    panels={k:v for k,v in data.items() if '_' in k and (k.startswith('compound')==(n==2))}
    panels['exposed']=train[:64]
    probe=score(model,mem,train[:4],n,c['segment'])
    assert restore()==steps and score(model,mem,train[:4],n,c['segment'])==probe
    scores={k:score(model,mem,v,n,c['segment']) for k,v in panels.items()}
    if arm in ('compound','random'):
        for k,v in panels.items():
            if k!='exposed':scores['full_'+k]=score(model,mem,v,n,c['segment'],True)
    obj=dict(contract=c,steps=steps,sha=digest(path),scores=scores,seconds=time.monotonic()-start)
    (out/'result.json').write_text(json.dumps(obj,allow_nan=False))
    commit()
    return obj

@app.function(image=image,cpu=3,memory=24576,gpu='A100-40GB',timeout=LIMIT,
    volumes={'/artifacts':artifacts,'/weights':cache.with_mount_options(read_only=True)},retries=0,max_containers=4,single_use_containers=True)
def train(c):
    start=time.monotonic()
    assert c==contract(c['arm']) and c['arm'] in ARMS
    assert digest('/panels.npz')==c['panel']
    weights=Path('/weights/mone128/model.safetensors')
    assert digest(weights)==c['model']
    folder=Path('/tmp/qwen128')
    folder.mkdir(exist_ok=True)
    (folder/'model.safetensors').symlink_to(weights)
    (folder/'config.json').write_text(CONFIG)
    model=Qwen2ForCausalLM.from_pretrained(folder,dtype=torch.bfloat16,attn_implementation='sdpa').cuda()
    data={k:torch.tensor(v,dtype=torch.long,device='cuda') for k,v in np.load('/panels.npz').items()}
    return fit(model,data,c,Path('/artifacts/output')/NAME/c['arm'],artifacts.commit,start)

CONFIG='{\n  "architectures": [\n    "Qwen2ForCausalLM"\n  ],\n  "attention_dropout": 0.0,\n  "bos_token_id": 151643,\n  "eos_token_id": 151645,\n  "hidden_act": "silu",\n  "hidden_size": 896,\n  "initializer_range": 0.02,\n  "intermediate_size": 4864,\n  "max_position_embeddings": 32768,\n  "max_window_layers": 21,\n  "model_type": "qwen2",\n  "num_attention_heads": 14,\n  "num_hidden_layers": 24,\n  "num_key_value_heads": 2,\n  "rms_norm_eps": 1e-06,\n  "rope_theta": 1000000.0,\n  "sliding_window": 32768,\n  "tie_word_embeddings": true,\n  "torch_dtype": "bfloat16",\n  "transformers_version": "4.43.1",\n  "use_cache": true,\n  "use_sliding_window": false,\n  "vocab_size": 151936\n}\n'
