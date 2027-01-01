"""Compare one shared read via addition, virtual KV or both. No B16 writes."""
import json
import random
import time
from pathlib import Path

import modal
import torch
from scripts.legacy.qwen_pilots import modal_architecture_pilots as p

NAME = "taal-gated-hybrid-115"
LOCAL = p.ROOT / "experiment_results/taal/115_gated_hybrid"
app = modal.App(NAME, include_source=False)
CYCLE = [1, 0, 3, 5, 2, 4]
CAPS = (256,160,112,96,96,96)
SEEDS = (42,142,242)

def config(arm,seed):
    assert arm in ('A','D','J') and seed in SEEDS
    cfg=p.recipe('D' if arm=='J' else arm)
    return dict(cfg,arm=arm,seed=seed,dual=arm=='J',name='dual' if arm=='J' else cfg['name'])

def batches(seed,stage,passes):
    rng=random.Random(seed*100000+stage*1000+passes)
    return [j for _ in range(4) for j in rng.sample(range(stage),stage)]

def save(path,mem,opt,state):
    tmp=path.with_suffix('.tmp')
    torch.save(dict(memory=mem.state_dict(),optimizer=opt.state_dict(),state=state,
                    cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state() if next(mem.parameters()).is_cuda else None),tmp)
    tmp.replace(path)

def restore(path,mem,opt,contract):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    state=ck['state']
    assert state['contract']==contract
    mem.load_state_dict(ck['memory'])
    opt.load_state_dict(ck['optimizer'])
    assert all(int(o['step'])==len(state['steps']) for o in opt.state.values())
    torch.set_rng_state(ck['cpu_rng'])
    if ck['cuda_rng'] is not None:torch.cuda.set_rng_state(ck['cuda_rng'])
    return state

def transition(n,passes,streak,both,total):
    streak=streak+1 if both==4*n else 0
    passed=streak==3
    terminal='mastered' if passed and n==6 else (
        'stage_cap' if not passed and passes>=CAPS[n-1] else
        'step_cap' if total+4*(n+int(passed))>1440 else '')
    return dict(stage=n+1,passes=0,streak=0,terminal=terminal) if passed else dict(
        stage=n,passes=passes,streak=streak,terminal=terminal)

def fit(model,data,contract,out,commit,deadline=float('inf'),pause=0):
    cfg=contract['config']
    mem=p.build(model,cfg)
    opt=torch.optim.AdamW(mem.parameters(),lr=3e-4,betas=(.9,.95),weight_decay=0)
    panels=p.tensors(data,next(model.parameters()).device)
    state=dict(contract=contract,stage=1,passes=0,streak=0,steps=[],probes=[],terminal='',elapsed=0.)
    last=out/'latest.pt'
    if last.exists():state=restore(last,mem,opt,contract)
    start=time.monotonic()
    base=state['elapsed']
    while not state['terminal']:
        n=state['stage']
        for j in batches(cfg['seed'],n,state['passes']):
            metrics=p.update(model,mem,opt,tuple(t[8*j:8*j+8] for t in panels['train']))
            state['steps'].append(dict(metrics,pair=j,stage=n))
        total=len(state['steps'])
        tr=p.evaluate(model,mem,tuple(t[:8*n] for t in panels['train']))
        count=state['passes']+4
        progress=transition(n,count,state['streak'],tr['both'],total)
        passed=progress['stage']>n
        if not progress['terminal'] and time.monotonic()>deadline:
            progress['terminal']='time_cap'
        row=dict(stage=n,passes=count,step=total,train=tr,passed=passed,streak=3 if passed else progress['streak'])
        if passed or progress['terminal']:
            for s in ('held','keys'):
                row[s]=p.evaluate(model,mem,panels[s])
        state['probes'].append(row)
        state.update(progress)
        state['elapsed']=row['elapsed']=base+time.monotonic()-start
        save(last,mem,opt,state)
        if passed or progress['terminal']:
            save(out/f'stage-{n}.pt',mem,opt,state)
        if count==4 or count%16==0 or passed or progress['terminal'] or pause==total:
            p.atomic_json(out/'progress.json',state)
            commit()
            print(json.dumps(dict(arm=cfg['arm'],seed=cfg['seed'],step=total,stage=n,passes=count,
                  both=tr['both'],passed=passed,stop=state['terminal'],delta=min(metrics['delta']))),flush=True)
        if pause==total:break
    return state

@app.function(image=p.image,cpu=2,memory=16384,gpu='A100-40GB',volumes={'/artifacts':p.artifacts},
              timeout=1800,retries=0,max_containers=9,single_use_containers=True)
def train(source,arm,seed,expected):
    start=time.monotonic()
    assert source==p.source_fingerprint(p.ROOT)
    cfg=config(arm,seed)
    out=Path('/artifacts/output')/NAME/f"{arm}-{cfg['name']}-{seed}"
    out.mkdir(parents=True,exist_ok=True)
    contract=dict(source=source,config=cfg,data=expected,host=p.HOST)
    result=out/'result.json'
    if result.exists():
        done=json.loads(result.read_text())
        assert done['contract']==contract
        return done
    b=p.base
    b.verify_inference_checkpoint(b.PARENT,p.HOST)
    tok=b.Tokenizer.from_file(str(b.PARENT/'tokenizer.json'))
    data=p.panel(tok,Path('/pilot-template.json'),CYCLE)
    assert p.digest(data)==expected
    model=b.load_model(str(b.PARENT),b.diagnostic_config(b.PARENT,128),dtype=torch.float32)
    verified=b.verify_backbone(model,b.PARENT)
    assert verified['sha256']=='9f883b8d09685779813d0974e45fb20f4df4d0e36589dfc58ef38b3be57fcd57'
    state=fit(model.cuda(),data,contract,out,p.artifacts.commit,start+1650)
    assert b.verify_backbone(model,b.PARENT)==verified
    state.update(seconds=time.monotonic()-start,backbone=verified,
                 files={f.name:p.file_sha256(f) for f in out.glob('*.pt')})
    p.atomic_json(result,state)
    p.artifacts.commit()
    return state
