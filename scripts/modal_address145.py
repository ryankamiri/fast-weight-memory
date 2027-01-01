"""Matched single-record digit-order acquisition. Freeze memory during generation."""
import json,math,time,random
from pathlib import Path
from jaxtyping import Float
import torch,modal
from torch.nn import functional as F
from scripts import modal_curriculum143 as prior
from scripts.modal_curriculum143 import core,base,Tokenizer,copy
DIR=prior.DIR.parent/'145_address'
NAME='taal-145-address-mastery'
app=modal.App(NAME,include_source=False)
image=core.image.add_local_file(DIR/'address.json','/address145.json')
SHA='466031c6157034b3d7ca08655e53f0d38f9c6e10dc749baea655248c93535340'
arms=['S-order','H','R-order']
def config(label):
    assert label in arms
    c=prior.config(label[0],.001,8)
    c.update(name=label+'-address-transfer',ordered='-' in label,seed=144017,router_seed=144048,
             warmup=12,updates=640,steps=640,min_fraction=1.,interval=16,limit=224,
             files={'address145.json':SHA},version=145,stages=list(range(2,8)),extra=0,gate=96,
             split='address',contrast=False)
    c['sources'].append(base.digest(__file__))
    return c

def offsets(model,cp,x,c):
    # Every token can start a span. Each matrix stores values j places later.
    out=0.
    for ids in x.split(c['segment'],1):
        scores,tok=cp.features(model,ids)
        p=torch.arange(ids.size(1),device=x.device)
        delta=p[1:,None]-p[None,:]
        mask=(delta>=1)&(delta<=12)
        keys=F.normalize(scores[:,None,:,0].masked_fill(~mask[None],-torch.inf).softmax(-1)@tok,dim=-1)
        keys=keys*scores[:,1:,1:].softmax(1)
        shifted=F.pad(tok[:,1:],(0,0,0,7)).unfold(1,8,1).permute(0,3,1,2)
        out=out+keys.transpose(1,2)[:,None]@shifted
    return out

def encode(model,mem,x,c,off=False):
    if not c['ordered']:return prior.encode(model,mem,x,c,1,off)
    banks=core.encode(model,mem,x,c,1,off) if c['banks'] else None
    return (None if off else offsets(model,mem[0].copy_path,x,c)),banks

def read(model,mem,c,st,q,prev,last):
    ids=torch.cat((q,prev),1)
    if not c['ordered']:return prior.query(model,mem,ids,c,st,last)
    mats,banks=st
    z=prior.query(model,mem,ids,c,(None,banks),last)
    if mats is None:return z
    cp=mem[0].copy_path
    scores,tokens=cp.features(model,q)
    addr=scores[:,-24:,0].softmax(1)[:,None]@tokens[:,-24:]
    end=prev.size(1)+1
    vec=(addr[:,None]@mats[:,end-last:end]).squeeze(2)
    return z+c['copy_gain']*cp.gain.clamp(-2,2).exp()*(F.normalize(vec,dim=-1)@cp.vocab.T)

def forward(model,mem,c,parts):
    x,q,y,_=prior.tensorize(parts,model.device)
    state=encode(model,mem,x,c)
    z=read(model,mem,c,state,q,y[:,:-1],y.size(1))
    return z,y

def train_step(model,mem,opt,c,parts,i):
    opt.zero_grad(set_to_none=True)
    prior.set_lr(opt,c,i)
    p=next(mem.parameters())
    old=p.detach().clone()
    stats=[]
    for group in parts:
        z,y=forward(model,mem,c,group)
        ce: Float[torch.Tensor, "R S_target"] = F.cross_entropy(
            z.flatten(0, 1), y.flatten(), reduction="none"
        ).view_as(y)
        stats.append(torch.stack((ce[:,:-1].detach().mean(),ce[:,-1].detach().mean())))
        (ce.mean()/len(parts)).backward()
    grad: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
        mem.parameters(), 1.0, error_if_nonfinite=True
    )
    opt.step()
    nll,eos=torch.stack(stats).mean(0).tolist()
    change=(p-old).detach().abs().max().item()
    assert math.isfinite(nll+eos+change) and (change>0 or i>1)
    return dict(i=i,nll=nll,eos=eos,lr=opt.param_groups[0]['lr'],grad=grad.item(),change=change)

@torch.no_grad()
def evaluate(model,mem,c,groups,free=False,off=False):
    rows=[]
    for parts in groups:
        x,q,y,_=prior.tensorize(parts,model.device)
        st=encode(model,mem,x,c,off)
        z=read(model,mem,c,st,q,y[:,:-1],y.size(1))
        assert z.isfinite().all()
        pred=z.argmax(-1)
        ce=F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='none').view_as(y)
        actual=q[:,:0]
        if free:
            for _ in range(y.size(1)):
                a=read(model,mem,c,st,q,actual,1).argmax(-1)
                actual=torch.cat((actual,a),1)
        for target,guess,loss,gen in zip(y.tolist(),pred.tolist(),ce.tolist(),actual.tolist()):
            rows.append(dict(target=target,pred=guess,loss=loss,generated=gen))
    return rows

def hits(rows):
    return sum((x['generated'] or x['pred'])[:-1]==x['target'][:-1] for x in rows)

def fit(model,c,data,path,commit,start,pause=0):
    path.mkdir(parents=True,exist_ok=True)
    ck=path/'latest.pt'
    mem,opt=prior.setup(model,c)
    steps,records,checks=[],[],[]
    def restore():
        t=torch.load(ck,map_location=model.device,weights_only=True)
        assert t['contract']==c
        mem.load_state_dict(t['mem'])
        opt.load_state_dict(t['opt'])
        assert opt.state and all(int(v['step'])<=len(t['steps']) for v in opt.state.values())
        return t['steps'],t['records'],t['checks']
    if ck.exists():steps,records,checks=restore()
    def save():
        tmp=path/'saving.pt'
        torch.save(dict(contract=c,mem=mem.state_dict(),opt=opt.state_dict(),steps=steps,records=records,checks=checks),tmp)
        tmp.replace(ck)
        commit()
    def emit(label):
        print(c['name'],label,round(time.monotonic()-start),flush=True)
    for n in c['stages']:
        if any(r['n']==n for r in records):continue
        if records and not records[-1]['pass']:break
        if len(steps)>=c['updates']:break
        d=data[str(n)]
        start_i=records[-1]['step'] if records else 0
        passed=False
        while len(steps)<min(start_i+c['limit'],c['updates']):
            i=len(steps)+1
            epoch,slot=divmod(i-start_i-1,12)
            order=list(range(24))
            random.Random(145000+epoch*10+n).shuffle(order)
            parts=[d['pool'][j] for j in order[2*slot:2*slot+2]]
            replay=n>2 and i%2==0
            if replay:
                rng=random.Random(144000+i)
                parts[(i//2)%2]=rng.choice(data[str(rng.randrange(2,n))]['pool'])
            row=train_step(model,mem,opt,c,parts,i)
            row.update(n=n,replay=replay,source=[[str(len(g[0]['y'][0])-1),data[str(len(g[0]['y'][0])-1)]['pool'].index(g)] for g in parts])
            steps.append(row)
            if i==1:
                emit(f"step 1 loss {row['nll']:.4g} change {row['change']:.4g}")
                (path/'started.json').write_text(json.dumps(row))
                commit()
            if i==pause:
                save()
                return
            if i%c['interval']:continue
            probe=evaluate(model,mem,c,d['pool'])
            count=hits(probe)
            if count==96:
                probe=evaluate(model,mem,c,d['pool'],True)
                count=hits(probe)
            checks.append(dict(step=i,n=n,count=count,probe=probe))
            emit(f"step {i} length {n} train {count}/96")
            if n==2 and i==32:
                checks[-1]['matched']={k:evaluate(model,mem,c,d[k],True) for k in ('known','both','dual')}
            if len(checks)>=2 and all(t['n']==n and t['count']==96 for t in checks[-2:]):
                passed=True
                break
            if i%96==0 and i<min(start_i+c['limit'],c['updates']):save()
        scores={k:evaluate(model,mem,c,v,True) for k,v in d.items() if k!='pool'}
        scores['off']=evaluate(model,mem,c,d['known'],True,True)
        scores['pool']=probe
        assert passed==(hits(scores['pool'])==96 and len(checks)>=2 and checks[-2]['n']==n and checks[-2]['count']==96)
        records.append(dict(n=n,step=len(steps),scores=scores,**{'pass':passed}))
        save()
        emit(f"length {n} passed {passed} held {hits(scores['both'])}/16")
        if not passed:break
    final={str(k):evaluate(model,mem,c,data[str(k)]['train'],True) for k in range(2,records[-1]['n']+1)}
    assert restore()==(steps,records,checks)
    assert evaluate(model,mem,c,data['2']['train'],True)==final['2']
    obj=dict(contract=c,steps=steps,records=records,checks=checks,final=final,sha=base.digest(ck),
             seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated() if model.device.type=='cuda' else 0)
    (path/'result.json').write_text(json.dumps(obj,allow_nan=False))
    commit()
    return obj

@app.function(image=image,cpu=3,memory=24576,gpu='A100-40GB',timeout=1450,volumes=core.volumes,
              retries=0,max_containers=5,single_use_containers=True)
def train(c):
    start=time.monotonic()
    assert c==config(c['name'].removesuffix('-address-transfer'))
    assert base.digest('/address145.json')==SHA
    weights=Path('/weights/mone128/model.safetensors')
    assert base.digest(weights)==c['model']
    folder=Path('/tmp/qwen144')
    folder.mkdir(exist_ok=True)
    (folder/'model.safetensors').symlink_to(weights)
    (folder/'config.json').write_text(base.CONFIG)
    torch.backends.cuda.matmul.allow_tf32=False
    model=base.Qwen2ForCausalLM.from_pretrained(folder,dtype=torch.float32,attn_implementation='sdpa').cuda()
    return fit(model,c,json.loads(Path('/address145.json').read_text()),Path('/artifacts/output')/NAME/c['name'],base.artifacts.commit,start)
