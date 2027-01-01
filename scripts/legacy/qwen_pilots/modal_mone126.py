"""MoNe architecture transfer to the fixed exposure Qwen3 pilot."""
from pathlib import Path
import time,math
from jaxtyping import Float, Int
import torch,modal
from torch.nn import functional as F
from scripts.legacy.qwen_pilots import modal_kv124 as kv
from architectures.taal.qwen import mone as m
from scripts.legacy.qwen_pilots.modal_workshop_screen import answer,decode
p,old=kv.p,kv.old
NAME='taal-mone-qwen3-126'
DIR=kv.DIR.parent/'126_mone'
app=modal.App(NAME,include_source=False)

def optim(mem):
    params=list(mem.named_parameters())
    groups=[dict(params=[t for k,t in params if ('.lora.' in k)==lora],lr=lr,peak=lr)
            for lora,lr in [(False,.001),(True,.00005)]]
    return torch.optim.AdamW(groups,betas=(.9,.95),weight_decay=.1)

def forward(model, mem, x: Int[torch.Tensor, "B S"], cut=216) -> Float[torch.Tensor, "B vocab_size"]:
    with torch.autocast(x.device.type,dtype=torch.bfloat16,enabled=x.is_cuda):
        state=m.encode(model,mem,x[:,:cut])
        return m.answer(model,mem,x[:,cut:],state)

def update(model, mem, opt, x: Int[torch.Tensor, "B S"], y: Int[torch.Tensor, "B"], i, cut=216):
    opt.zero_grad(set_to_none=True)
    for g in opt.param_groups:
        peak=g['peak']
        g['lr']=peak*i/200 if i<=200 else 1e-5+(peak-1e-5)*.5*(1+math.cos(math.pi*(i-200)/1000))
    before: Float[torch.Tensor, "3 H d_m d_m"] = mem[-1].initial.detach().clone()
    loss: Float[torch.Tensor, ""] = F.cross_entropy(forward(model,mem,x,cut),y)
    loss.backward()
    norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
        mem.parameters(), 1.0, error_if_nonfinite=True
    )
    opt.step()
    delta: Float[torch.Tensor, ""] = (before-mem[-1].initial).detach().abs().max()
    assert torch.isfinite(loss) and torch.isfinite(delta) and delta>0
    return dict(nll=loss.item(),grad=norm.item(),change=delta.item(),lr=[g['lr'] for g in opt.param_groups])

@torch.no_grad()
def pairs(model, mem, batch: tuple[Int[torch.Tensor, "B S"], Int[torch.Tensor, "B"]], cut=216):
    x: Int[torch.Tensor, "B S"]
    y: Int[torch.Tensor, "B"]
    x,y=batch
    z: Float[torch.Tensor, "B vocab_size"] = torch.cat([forward(model,mem,b,cut) for b in x.split(8)])
    assert torch.isfinite(z).all()
    pred: Int[torch.Tensor, "B"] = z.argmax(-1)
    return dict(pred=pred.tolist(),target=y.tolist(),nll=F.cross_entropy(z,y).item(),
                both=(pred==y).view(-1,2).all(1).sum().item())

@torch.no_grad()
def generate(model,mem,rows,tok):
    prefix=tok.encode('\nWhat is the special magic number',add_special_tokens=False).ids
    result=[]
    for x,y in rows:
        cut=max(i for i in range(len(x)) if x[i:i+len(prefix)]==prefix)
        ids: Int[torch.Tensor, "B S"] = torch.tensor([x],device=next(model.parameters()).device)
        state=m.encode(model,mem,ids[:,:cut])
        query: Int[torch.Tensor, "B S_query"] = ids[:,cut:]
        gen=[]
        for _ in range(12):
            z: Float[torch.Tensor, "B vocab_size"] = m.answer(model,mem,query,state)
            assert torch.isfinite(z).all()
            nxt: Int[torch.Tensor, "B 1"] = z.argmax(-1,keepdim=True)
            gen.append(nxt.item())
            text=tok.decode(gen)
            pred=answer(text,True)
            if pred is not None or gen[-1]==tok.token_to_id('<|endoftext|>'):break
            query=torch.cat([query,nxt],1)
        result.append(dict(gold=y,text=text,tokens=gen,pred=pred,correct=y==pred,cut=cut))
    return result

def checkpoint(out,mem,opt,state):
    old.g.save(out/'latest.pt',mem,opt,state)
    p.atomic_json(out/'progress.json',state)
    p.artifacts.commit()

@app.function(image=p.image,cpu=3,memory=24576,gpu='A100-40GB',volumes={'/artifacts':p.artifacts},
              timeout=1850,retries=0,max_containers=2,single_use_containers=True)
def train(job):
    start=time.monotonic()
    assert p.source_fingerprint(p.ROOT)==job['source'] and p.digest(job['rows'])==job['hash']
    c=job['contract']
    seed=c['seed']
    model,tok=kv.s.tr.host()
    plan=old.schedule(seed)
    data=old.panel(tok,Path('/pilot-template.json'),1)
    assert p.digest(plan)==c['order'] and p.digest(data)==c['data']
    data['extended']=kv.s.tr.shifted(data['held'],extra=128)
    panels=p.tensors(data,'cuda')
    mem=m.build(model,seed)
    assert len(mem)==28 and mem[0].width==256
    opt=optim(mem)
    out=Path('/artifacts/output')/NAME/c['name']
    out.mkdir(parents=True,exist_ok=True)
    state=dict(contract=c,steps=[],probes=[],params=sum(v.numel() for v in mem.parameters()))
    if (out/'latest.pt').exists():state=old.g.restore(out/'latest.pt',mem,opt,c)
    for i in range(len(state['steps'])+1,len(plan)+1):
        n,j=plan[i-1]
        x,y=[v[8*j:8*j+8] for v in panels['train']]
        stats=update(model,mem,opt,x,y,i)
        state['steps'].append(dict(stats,stage=n,pair=j))
        end=i==1200 or plan[i][0]!=n
        if i==1 or end or i%80==0:
            probe=pairs(model,mem,tuple(v[:n*8] for v in panels['train']))
            state['probes'].append(dict(step=i,stage=n,train=probe))
            print(c['name'],i,stats['nll'],stats['change'],probe['both'],time.monotonic()-start,flush=True)
            if i%400==0 or time.monotonic()-start>1520:
                checkpoint(out,mem,opt,state)
                if i<1200 and time.monotonic()-start>1520:raise TimeoutError('checkpointed')
    assert len(state['steps'])==1200
    old.g.restore(out/'latest.pt',mem,opt,c)
    mem.eval()
    r=dict(pair={k:pairs(model,mem,v,344 if k=='extended' else 216) for k,v in panels.items()},numbers={})
    assert r['pair']['train']['pred']==state['probes'][-1]['train']['pred']
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for key,rows in job['rows'].items():
            r['numbers'][key]=generate(model,mem,rows,tok)
            print(c['name'],key,sum(v['correct'] for v in r['numbers'][key]),flush=True)
    assert p.base.verify_backbone(model,p.base.PARENT)['verified_equal']
    obj=dict(state=state,job=p.digest(job),seconds=time.monotonic()-start,results=r,sha=p.file_sha256(out/'latest.pt'))
    p.atomic_json(out/'result.json',obj)
    p.artifacts.commit()
    return obj

@app.function(image=p.image,cpu=2,memory=16384,gpu='A100-40GB',volumes={'/artifacts':p.artifacts},
              timeout=360,retries=0,max_containers=2,single_use_containers=True)
def missing_a(job):
    start=time.monotonic()
    assert p.source_fingerprint(p.ROOT)==job['source'] and p.digest(job['rows'])==job['hash']
    c=job['contract']
    model,tok=kv.s.tr.host()
    ref=job['ref']
    path=Path('/artifacts/output')/old.NAME/ref['name']/'latest.pt'
    assert p.file_sha256(path)==job['sha']
    mem=p.build(model,ref['config'])
    opt=torch.optim.AdamW(mem.parameters(),lr=ref['lr'])
    state=old.g.restore(path,mem,opt,ref)
    assert len(state['steps'])==1200 and all(v.additive and not v.kv for v in mem.values())
    mem.eval()
    data=old.panel(tok,Path('/pilot-template.json'),1)
    assert p.digest(data)==c['data']==ref['data']
    x=p.tensors({'extended':kv.s.tr.shifted(data['held'],extra=128)},'cuda')
    r=dict(pair=dict(extended=p.evaluate(model,mem,x['extended'])),
           numbers={k:decode(model,mem,'A',rows,tok) for k,rows in job['rows'].items()})
    return dict(job=p.digest(job),seconds=time.monotonic()-start,results=r,sha=job['sha'])
