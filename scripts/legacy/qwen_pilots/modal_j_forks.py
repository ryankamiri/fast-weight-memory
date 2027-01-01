"""Isolate partnership, address-map and query-noise effects from one J checkpoint."""
import json
import time
from pathlib import Path

import modal
import torch
from torch.nn import functional as F
from scripts.legacy.qwen_pilots import modal_partner_graphs as old

g,p=old.g,old.p
NAME='taal-j-forks-118'
LOCAL=p.ROOT/'experiment_results/taal/118_j_forks'
app=modal.App(NAME,include_source=False)
PARENT='output/taal-partner-graphs-117/confirm-J-bipartite-s717-lr6e-4/stage-8.pt'
SHA='ec5411470bb317f4908820b9bde9a01bc0fe463db4e3e25d142054a1c00f7de6'
SOURCE='f254709d666d5859bcf400052a0975dd608f0c802b0d591cd6732e665e3cfda2'
ARMS={'A1':'original','A2':'replica','A3':'rewired','B1':'native','B2':'address','B3':'noise','B4':'address-noise'}
SEEDS=(818,918,1018)
TIMEOUT=690
RATE=old.RATE

def schedule(seed):
    assert seed in SEEDS
    return [j for offset in range(0,32,4) for j in g.batches(seed,12,offset)]

def panel(tok,path,graph):
    data=old.panel(tok,path,graph)
    data['paraphrase']=[]
    data['first']=[]
    encode=lambda s:tok.encode(s,add_special_tokens=False).ids
    filler=encode('The passage describes a quiet room. A small window looks out over the empty street.\n')
    assert len(filler)==17
    for ids,y in data['held']:
        text=tok.decode(ids)
        key=tok.decode([ids[229]])
        alt=text.replace('What is the special magic word for RECORDPROBE00'+key+' mentioned in the provided text?',
                         'Which special magic word was assigned to RECORDPROBE00'+key+' in the provided text above?')
        x=encode(alt)
        assert x!=ids and len(x)==len(ids) and x[:216]==ids[:216] and x[229]==ids[229] and x[246:]==ids[246:]
        data['paraphrase'].append((x,y))
        if ids[31]==ids[229]:
            v=ids[:36]+filler+ids[53:]
            assert encode(tok.decode(v))==v and v[34]==y
            data['first'].append((v,y))
    assert len(data['first'])==56
    return data

def contract(arm,seed,source,data):
    return dict(name=f'{arm}-{ARMS[arm]}-s{seed}',arm=arm,seed=seed,source=source,data=data,
                parent=SHA,host=p.HOST,graph=2 if arm=='A3' else 1,lr=.0006,
                mapped=arm in ('B2','B4'),noise=arm in ('B3','B4'),order=p.digest(schedule(seed)))

def perturb(q,gen):
    unit=F.normalize(q,dim=-1)
    z=torch.randn(q.shape,device=q.device,dtype=q.dtype,generator=gen)
    orth=F.normalize(z-(z*unit).sum(-1,keepdim=True)*unit,dim=-1)
    return .95*q+(1-.95**2)**.5*q.norm(dim=-1,keepdim=True)*orth

def address_hook(m,args):
    x,q,k,v,freeze=args
    if m.training and m.noisy:
        q=torch.cat((q[:,:m.start],perturb(q[:,m.start:],m.generator)),1)
    if hasattr(m,'address'):
        q,k=(u+F.linear(u,m.address) for u in (q,k))
    return x,q,k,v,freeze

def init(model,c,path,parent,origin=816,start=216):
    mem=p.build(model,parent['config'])
    opt=torch.optim.AdamW(mem.parameters(),lr=c['lr'],betas=(.9,.95),weight_decay=0.)
    base=g.restore(path,mem,opt,parent)
    assert len(base['steps'])==origin and len(opt.state)==len(list(mem.parameters()))
    assert opt.param_groups[0]['lr']==c['lr']
    if origin==816:
        assert base['probes'][-1]['train']['both']==32
        assert [(r['stage'],r['pair']) for r in base['steps']]==old.schedule(717)[:816]
    extra=[]
    for i,m in mem.items():
        m.start=start
        m.noisy=c['noise']
        m.generator=torch.Generator(device=m.a.device)
        if c['mapped']:
            m.address=torch.nn.Parameter(torch.zeros_like(m.a[0]))
            extra.append(m.address)
        m.register_forward_pre_hook(address_hook)
    if extra:opt.add_param_group(dict(params=extra))
    return mem,opt

@torch.no_grad()
def measure(model,mem,panels):
    mem.eval()
    results={k:p.evaluate(model,mem,v) for k,v in panels.items() if k!='first'}
    x,y=panels['first']
    z=torch.cat([p.logits(model,mem,u) for u in x.split(16)])
    assert z.isfinite().all()
    results['first']=dict(pred=z.argmax(1).tolist(),target=y.tolist(),nll=F.cross_entropy(z,y).item())
    return results

def fit(model,data,c,parent_path,parent,out,commit,origin=816,start=216,limit=384,pause=None):
    mem,opt=init(model,c,parent_path,parent,origin,start)
    panels=p.tensors(data,next(model.parameters()).device)
    order=schedule(c['seed'])
    last=out/'latest.pt'
    if last.exists():
        ck=torch.load(last,map_location='cpu',weights_only=True)
        r=ck['state']
        assert r['contract']==c
        mem.load_state_dict(ck['memory'])
        opt.load_state_dict(ck['optimizer'])
        torch.set_rng_state(ck['cpu_rng'])
        if ck['cuda_rng'] is not None:torch.cuda.set_rng_state(ck['cuda_rng'])
    else:
        r=dict(contract=c,steps=[],probes=[],params=sum(t.numel() for t in mem.parameters()))
    def verify():
        for j,group in enumerate(opt.param_groups):
            assert all(int(opt.state[t]['step'])==len(r['steps'])+(0 if j else origin) for t in group['params'])
    if r['steps']:verify()
    for i in range(len(r['steps']),limit):
        mem.train()
        for layer,m in mem.items():
            m.generator.manual_seed(c['seed']*1000000+100*i+int(layer))
        j=order[i]
        metrics=p.update(model,mem,opt,tuple(t[8*j:8*j+8] for t in panels['train']))
        r['steps'].append(dict(metrics,pair=j))
        n=i+1
        if n==1 or n%96==0 or n in (pause,limit):
            verify()
            mem.eval()
            row=dict(step=n,train=p.evaluate(model,mem,panels['train']))
            if n==limit:row=measure(model,mem,panels)|dict(step=n)
            r['probes'].append(row)
            g.save(last,mem,opt,r)
            if n%96==0:g.save(out/f'step-{origin+n}.pt',mem,opt,r)
            p.atomic_json(out/'progress.json',r)
            commit()
            print(json.dumps([c['name'],n,metrics['nll'],min(metrics['delta']),row['train']['both']]),flush=True)
        if n==pause:break
    return r

@app.function(image=p.image,cpu=2,memory=16384,gpu='A100-40GB',volumes={'/artifacts':p.artifacts},
              timeout=TIMEOUT,retries=0,max_containers=9,single_use_containers=True)
def train(c):
    start=time.monotonic()
    b=p.base
    b.verify_inference_checkpoint(b.PARENT,p.HOST)
    path=Path('/artifacts')/PARENT
    assert p.file_sha256(path)==SHA
    tok=b.Tokenizer.from_file(str(b.PARENT/'tokenizer.json'))
    template=Path('/pilot-template.json')
    data=panel(tok,template,c['graph'])
    assert c==contract(c['arm'],c['seed'],p.source_fingerprint(p.ROOT),p.digest(data))
    original=old.panel(tok,template,1)
    assert original['train'][:64]==data['train'][:64] and data['held']==original['held']
    parent=dict(old.settings('J',1,717,6),source=SOURCE,data=p.digest(original))
    out=Path('/artifacts/output')/NAME/c['name']
    out.mkdir(parents=True,exist_ok=True)
    model=b.load_model(str(b.PARENT),b.diagnostic_config(b.PARENT,128),dtype=torch.float32)
    verified=b.verify_backbone(model,b.PARENT)
    assert verified['sha256']=='9f883b8d09685779813d0974e45fb20f4df4d0e36589dfc58ef38b3be57fcd57'
    state=fit(model.cuda(),data,c,path,parent,out,p.artifacts.commit)
    assert b.verify_backbone(model,b.PARENT)==verified and p.file_sha256(path)==SHA
    state.update(seconds=time.monotonic()-start,backbone=verified,peak=torch.cuda.max_memory_allocated(),
                 files={f.name:p.file_sha256(f) for f in out.glob('*.pt')})
    p.atomic_json(out/'result.json',state)
    p.artifacts.commit()
    return state
