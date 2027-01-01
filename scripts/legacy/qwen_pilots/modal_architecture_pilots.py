"""Single-seed matched architecture screens. No warm start, no test panel."""
import json,random,time,hashlib
from pathlib import Path
from itertools import combinations
import modal
from jaxtyping import Float, Int
import torch
from torch.nn import functional as F
from scripts import modal_partner_dev as base
from scripts.modal_training import image,ROOT,artifacts
from scripts.cloud_training import source_fingerprint
from evaluation.storage import file_sha256,atomic_json
from scripts.legacy.qwen_pilots.pilot_memory import ARMS,build,recipe,logits

NAME="taal-architecture-screen-114"
LOCAL=ROOT/"experiment_results/taal/114_architecture_pilots"
HOST="77b2092ddf7a8d9112cadd7eb43b16890fb0ff0a8481d54e219486655fb6efb8"
app=modal.App(NAME,include_source=False)
image=image.add_local_file(base.suite.TEMPLATE,"/pilot-template.json")
WORDS=base.suite.OLD+['apple','glass']

def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()

def panel(tok,path,cycle=None):
    templates=json.loads(base.suite.checked(path,'template'))[:4]
    order=[0,1,3,2,5,4,6,7]
    # Two disjoint four-cycles plus two cross-matchings.
    edges=[]
    for start in (0,4):
        for i in range(4):
            edges.append((order[start+i],order[start+(i+1)%4]))
    for shift in (1,2):
        edges.extend((order[i],order[4+(i+shift)%4]) for i in range(4))
    if cycle is not None:
        edges=list(zip(cycle,cycle[1:]+cycle[:1]))
    base.suite.check_training([[WORDS[i],WORDS[j]] for i,j in edges])
    held=[e for e in combinations(range(8) if cycle is None else sorted(cycle),2) if e not in edges and e[::-1] not in edges]
    if cycle is not None:
        assert len(held)==9 and len(set(cycle))==6
    else:
        assert len(held)==12 and all(sum(i in e for e in edges)==4 for i in range(8))
    data={}
    for split,pairs in [('train',edges),('held',held),('keys',held)]:
        rows=[]
        for a,b in pairs:
            for c in templates:
                values=[WORDS[a],WORDS[b]]
                if c['assignment_index']:values.reverse()
                for j,q in enumerate(c['questions']):
                    ids=q['prompt_input_ids'].copy()
                    for w,(p,end) in zip(values,c['fact_spans'],strict=True):
                        ids[p],=tok.encode(' '+w,add_special_tokens=False).ids
                        assert 216-end>128
                    if split=='keys':
                        for p in (31,48,229,246):ids[p]+=2
                    text=tok.decode(ids)
                    key="RECORDPROBE00"+("CD" if split=="keys" else "AB")[j]
                    assert len(ids)==253 and text.count(key)==3 and f"{key} is: {values[j]}." in text
                    assert tok.encode(text,add_special_tokens=False).ids==ids
                    rows.append((ids,ids[c['fact_spans'][j][0]]))
        data[split]=rows
    assert len({tuple(x) for rows in data.values() for x,_ in rows})==(320 if cycle is None else 192)
    return data

def schedule():
    rng=random.Random(42)
    return [p for n,reps in [(1,128),(4,48),(16,20)] for _ in range(reps) for p in rng.sample(range(n),n)]

def tensors(data,device):
    return {s:(torch.tensor([x for x,y in rows],device=device),torch.tensor([y for x,y in rows],device=device)) for s,rows in data.items()}

def update(model,mem,opt,batch):
    x,y=batch
    opt.zero_grad(set_to_none=True)
    loss=0.
    for i in range(0,len(y),4):
        z=logits(model,mem,x[i:i+4])
        l=F.cross_entropy(z,y[i:i+4],reduction='sum')/len(y)
        l.backward()
        loss+=l.detach()
    norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
        mem.parameters(), 1.0, error_if_nonfinite=True
    )
    before=[m.a.detach().clone() for m in mem.values()]
    opt.step()
    change=torch.stack([(a-m.a.detach()).abs().max() for a,m in zip(before,mem.values())])
    assert change.isfinite().all() and change.max()>0 and loss.isfinite()
    return dict(nll=loss.item(),grad=norm.item(),delta=change.tolist())

@torch.no_grad()
def evaluate(model,mem,batch,freeze=False):
    x,y=batch
    z=torch.cat([logits(model,mem,u,216 if freeze else None) for u in x.split(16)])
    assert z.isfinite().all()
    pred: Int[torch.Tensor, "B"] = z.argmax(1)
    i=torch.arange(len(y),device=x.device)
    margins=z[i,y]-z[i,y[i^1]]
    ok=pred==y
    return dict(pred=pred.tolist(),target=y.tolist(),margin=margins.tolist(),
                nll=F.cross_entropy(z,y).item(),correct=ok.sum().item(),
                both=ok.view(-1,2).all(1).sum().item())

def run(model,cfg,data,steps,log,deadline,out=None):
    mem=build(model,cfg)
    opt=torch.optim.AdamW(mem.parameters(),lr=3e-4,betas=(.9,.95),weight_decay=0.)
    device=next(model.parameters()).device
    panels=tensors(data,device)
    info=dict(cfg=cfg,data=digest(data),order=digest(schedule()),params=sum(p.numel() for p in mem.parameters()),train=[],eval={})
    start=time.monotonic()
    def elapsed():return time.monotonic()-start
    def status(i):
        log(dict(arm=cfg['arm'],step=i,elapsed=elapsed(),loss=info['train'][-1]['nll'],min_delta=min(info['train'][-1]['delta']),pairs=info['eval'].get(i,{}).get('held',{}).get('both')))
    for i,p in enumerate(schedule()[:steps],1):
        tick=elapsed()
        stats=update(model,mem,opt,tuple(t[p*8:p*8+8] for t in panels['train']))
        info['train'].append(dict(stats,step=i,pair=p,seconds=elapsed()-tick))
        if i==1:status(i)
        if i%64==0 or i==steps:
            tick=elapsed()
            results={}
            count=8 if i<=128 else 32 if i<=320 else 128
            for s in ('train','held','keys'):
                batch=panels[s]
                if s=='train':batch=tuple(t[:count] for t in batch)
                if steps<64:batch=tuple(t[:16] for t in batch)
                results[s]=evaluate(model,mem,batch)
                if i==steps and s!='train':results[s+'_freeze']=evaluate(model,mem,batch,True)
            info['eval'][i]=dict(results,elapsed=elapsed(),seconds=elapsed()-tick)
            status(i)
            if out:
                atomic_json(out/'progress.json',info)
                artifacts.commit()
        if time.monotonic()>deadline and i<steps:break
    assert all(int(v['step'])==i for v in opt.state.values())
    info.update(done=i,seconds=elapsed(),peak=torch.cuda.max_memory_allocated() if device.type=='cuda' else 0)
    if out:
        path=out/'final.pt'
        torch.save(dict(step=i,memory=mem.state_dict(),optimizer=opt.state_dict(),config=cfg),path)
        info['sha']=file_sha256(path)
    return info

@app.function(image=image,cpu=2,memory=16384,gpu='A100-40GB',volumes={'/artifacts':artifacts},
              timeout=7500,retries=0,max_containers=9,single_use_containers=True)
def pilot(source,arm,smoke,limit,tag,expected):
    start=time.monotonic()
    assert source_fingerprint(ROOT)==source
    assert 0<limit<=7350 and (not smoke or limit<=120)
    cfg=recipe(arm)
    out=Path('/artifacts/output')/NAME/tag/(arm+'-'+cfg['name'])
    out.mkdir(parents=True,exist_ok=False)
    base.verify_inference_checkpoint(base.PARENT,HOST)
    tok=base.Tokenizer.from_file(str(base.PARENT/'tokenizer.json'))
    data=panel(tok,Path('/pilot-template.json'))
    assert digest(data)==expected
    model=base.load_model(str(base.PARENT),base.diagnostic_config(base.PARENT,128),dtype=torch.float32)
    verified=base.verify_backbone(model,base.PARENT)
    assert verified['sha256']=='9f883b8d09685779813d0974e45fb20f4df4d0e36589dfc58ef38b3be57fcd57'
    info=run(model.cuda(),cfg,data,4 if smoke else 640,lambda r:print(json.dumps(r),flush=True),start+limit,None if smoke else out)
    assert base.verify_backbone(model,base.PARENT)==verified
    info.update(source=source,backbone=verified,total=time.monotonic()-start)
    atomic_json(out/'result.json',info)
    artifacts.commit()
    return info
