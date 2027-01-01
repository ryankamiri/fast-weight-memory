"""Matched Qwen3 specialist starts, training and held-out development."""
from jaxtyping import Float
import json,time,modal,torch,random
from pathlib import Path
from scripts import modal_timescale152 as g
from scripts.modal_timescale152 import s,u
from torch.nn import functional as F
DIR=g.DIR.parent/'154_specialists'
NAME='taal-154-specialists'
app=modal.App(NAME,include_source=False)
image=g.image.add_local_file(DIR/'data.json','/data154.json')
DATA='bb88d47ad2496c234f210987b65a6199a2c08cf86a4448bf77d29bc42f741f31'
C_SHA='463d06a540c2824d721cb59287e3caa1c6aa4cbe1582afec82132d55e983e84b'
ROOT=Path('/artifacts/output')/NAME
def config(name):
    arm=name.split('-')[0]
    assert arm in ['full','last128','A','B','C','raw']
    return dict(name=name,arm=arm,source=s.base.digest(__file__),data=DATA,model=s.files['model.safetensors'],
                sha=C_SHA if arm=='C' else u.parents['one-paired'] if arm in ['A','B','raw'] else None,
                adaptive=arm in ['B','C'],decay=.25 if arm in ['B','C'] else 1.,
                rate=.25,limit=10,seed=154,steps=128 if name.endswith('train') else 0)

def setup(model,c,local=False):
    if c['sha'] is None:return None,None,None
    recipe=u.w.config('one-paired')
    mem,opt=s.setup(model,dict(recipe,route=True,banks=True))
    for r in mem:r.cfg=recipe.copy()
    mem[0].routing.requires_grad_(False)
    if not local:
        path=ROOT.parent/ (g.NAME+'/adaptive' if c['arm']=='C' else u.w.NAME+'/one-paired')/'latest.pt'
        assert s.base.digest(path)==c['sha']
        t=torch.load(path,map_location='cpu',weights_only=True)
        if c['arm']=='C':assert t['contract']==g.config('adaptive')
        else:
            assert t['contract']==recipe
            mem.load_state_dict(t['mem'])
            if c['arm']=='A':opt.load_state_dict(t['opt'])
    g.add(model,mem,opt,c)
    if not local and c['arm']=='C':mem.load_state_dict(t['mem'])
    for group in opt.param_groups:
        group['lr']=group['peak']*c['rate']
    return mem,opt,recipe

def tensor(model,x):return torch.tensor(x,device=model.device,dtype=torch.long)

def write(model,mem,recipe,c,r):
    return g.state(model,mem,recipe,c,tensor(model,[r['ctx']]),tensor(model,[r['q']]))

def update(model,mem,opt,recipe,c,r):
    opt.zero_grad(set_to_none=True)
    st,gate=write(model,mem,recipe,c,r)
    q,y=tensor(model,[r['q']]),tensor(model,[r['y']])
    z=s.read(model,mem,recipe,st,q,y[:,:-1],y.size(1))
    losses=F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='none')
    loss: Float[torch.Tensor, ""] = losses.mean()
    loss.backward()
    norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
        mem.parameters(), 1.0, error_if_nonfinite=True
    )
    p=mem[0].copy_path.where.weight
    old=p.detach().clone()
    opt.step()
    return dict(loss=loss.item(),answer=losses[:-1].mean().item(),stop=losses[-1].item(),grad=norm.item(),
                delta=(p-old).abs().max().item(),gate=gate.item() if gate is not None else None)

def batches(model,mem,recipe,c,rows):
    # Batch complete common segments. Finish individual tails without padding.
    if mem is None:
        for r in rows:yield r,None,None
        return
    rows=sorted(rows,key=lambda r:len(r['ctx']))
    for i in range(0,len(rows),8):
        group=rows[i:i+8]
        end=len(group[0]['ctx'])//128*128
        states=[(r.initial.unbind(),(0.,0.,0.)) for r in mem]
        if end:
            for z in tensor(model,[r['ctx'][:end] for r in group]).split(128,1):
                states=s.segment(model,mem,z,states,True)
        for j,r in enumerate(group):
            banks=[tuple(tuple(v[j:j+1] for v in part) for part in pair) for pair in states] if end else states
            x=tensor(model,[r['ctx']])
            if end<x.size(1):
                for z in x[:,end:].split(128,1):banks=s.segment(model,mem,z,banks,True)
            mat=g.b.offsets(model,mem[0].copy_path,x,c)
            gate=None
            if c['adaptive']:
                h=model.model.embed_tokens(tensor(model,[r['q']]))
                gate=mem[0].gate_time(F.rms_norm(h,(h.shape[-1],),eps=1e-6).mean(1)).sigmoid().item()
                mat=gate*mat+(1-gate)*g.b.offsets(model,mem[0].copy_path,x,dict(decay=1.))
            yield r,(mat,[(w,None) for w,_ in banks]),gate

@torch.no_grad()
def evaluate(model,mem,recipe,c,tok,data):
    out={}
    for k,rows in data.items():
        a=[]
        for r,st,gate in batches(model,mem,recipe,c,rows):
            x,q=r['ctx'],r['q']
            if c['arm']=='last128':x=x[-(128-len(q)):]
            gen,stop=u.generate(model,mem,recipe,x,q,'native' if mem is not None else 'full',st,c['limit'])
            z=s.prior.grade(tok,k,r,gen)
            z.update(stop=stop,gate=gate)
            a.append(z)
        out[k]=sorted(a,key=lambda v:v['ix'])
        print(c['name'],k,len(a),sum(v['hit'] for v in a),flush=True)
    return out

def panel(c,dev):
    arm=c['arm']
    return {k:v for k,v in dev.items() if arm in ['full','last128'] or (k.startswith('niah')==(arm=='A'))}

def save(p,c,mem,opt,logs,checks):
    ck=p/f"step{len(logs)}.pt"
    tmp=ck.with_suffix('.partial')
    torch.save(dict(contract=c,mem=mem.state_dict(),opt=opt.state_dict(),logs=logs,checks=checks,
                    rng=torch.get_rng_state(),next_step=len(logs)),tmp)
    tmp.replace(ck)
    return s.base.digest(ck)

def restore(ck,c,mem,opt):
    t=torch.load(ck,map_location='cpu',weights_only=True)
    assert c==t['contract'] and len(t['logs'])==t['next_step']
    mem.load_state_dict(t['mem'])
    opt.load_state_dict(t['opt'])
    torch.set_rng_state(t['rng'])
    return t['logs'],t['checks']

def pick(data,arm,i,stage):
    if arm=='A':
        keys=sorted(k for k in data if k.startswith('niah'))
        random.Random(154+i//8).shuffle(keys)
        k=keys[i%8]
        return k,data[k][i//8]
    n=stage if stage==1 or i%4 else 1+(i//4)%(stage-1)
    k=f'qa{n}-0k'
    return k,data[k][i]

def train_block(model,mem,opt,recipe,c,tok,data,p,logs,checks,stage,steps=32):
    for _ in range(steps):
        i=len(logs)
        k,r=pick(data['train'],c['arm'],i,stage)
        row=update(model,mem,opt,recipe,c,r)
        logs.append(dict(task=k,ix=r['ix'],step=i+1,stage=stage,**row))
        if i%8==0 or (i+1)%32==0:print(c['name'],logs[-1],flush=True)
    assert any(r['delta']>0 for r in logs[-steps:])
    dev=panel(c,data['dev'])
    probe={k:v[:4 if c['arm']=='A' else 8] for k,v in dev.items() if k.endswith('1k')}
    checks[str(len(logs))]=evaluate(model,mem,recipe,c,tok,probe)
    sha=save(p,c,mem,opt,logs,checks)
    restore(p/f'step{len(logs)}.pt',c,mem,opt)
    return sha

@app.function(image=image,cpu=3,memory=24576,gpu='A100-40GB',timeout=3000,volumes=s.old.core.volumes,retries=0,max_containers=8,single_use_containers=True)
def run(c,resume=0,stage=1,sha=None):
    start=time.monotonic()
    assert c==config(c['name']) and s.base.digest('/data154.json')==DATA
    model=u.load_model()
    model.eval().requires_grad_(False)
    mem,opt,recipe=setup(model,c)
    tok=s.old.Tokenizer.from_file('/q3tok.json')
    data=json.loads(Path('/data154.json').read_text())
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=True)
    logs,checks=[],{}
    if resume:
        ck=p/f'step{resume}.pt'
        assert s.base.digest(ck)==sha
        logs,checks=restore(ck,c,mem,opt)
    if c['steps']>resume:
        sha=train_block(model,mem,opt,recipe,c,tok,data,p,logs,checks,stage)
        s.base.artifacts.commit()
    obj=dict(contract=c,logs=logs,checks=checks,sha=sha)
    if len(logs)==c['steps']:
        obj['answers']=evaluate(model,mem,recipe,c,tok,panel(c,data['dev']))
    obj['seconds']=time.monotonic()-start
    (p/f'result{len(logs)}.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
