"""MoNe pilot 127: LR fork, simultaneous pair exposure and two-segment binding."""
from pathlib import Path
import time,random
from jaxtyping import Float
import torch,modal
from torch.nn import functional as F
from scripts.legacy.qwen_pilots import modal_mone126 as prev

p,m,old=prev.p,prev.m,prev.old
NAME='taal-mone-abc-127'
DIR=prev.DIR.parent/'127_mone_abc'
app=modal.App(NAME,include_source=False)
LIMIT={'A':690,'B':500,'C':1660}
WORDS='bronze stone paper apple candle moon sun glass maple earth black green white orange star coral'.split()
LABEL={'A':'lr-fork','B':'both-first','C':'two-segment'}

def dataset(tok,path,arm):
    orig=old.panel(tok,path,1)['train']
    if arm!='C':
        # Neighbors 0-1 and 1-6, held recombination 0-6.
        idx=old.HELD.index([0,6]) if [0,6] in old.HELD else None
        held=old.panel(tok,path,1)['held'][idx*8:idx*8+8] if idx is not None else []
        if not held:
            a,b=orig[0][1],orig[1][1]
            shared=next(iter({a,b}&{orig[8][1],orig[9][1]}))
            third=next(iter({orig[8][1],orig[9][1]}-{shared}))
            held=[([third if u==shared else u for u in x],third if y==shared else y) for x,y in orig[:8]]
        return dict(train=orig[:16],held=held)
    ids=[]
    for word in WORDS:
        t,=tok.encode(' '+word,add_special_tokens=False).ids
        ids.append(t)
    assert len(set(ids))==16
    edges=[(i,(i+d)%16) for d in (1,2) for i in range(16)]
    hold=[(i,(i+3)%16) for i in range(16)]
    p.base.suite.check_training([(WORDS[i],WORDS[j]) for i,j in edges])
    def cases(edges,seed):
        rows=[]
        rng=random.Random(seed)
        for i,j in edges:
            # Fixed randomized layout within each quartet of assignment / order controls.
            first=rng.randint(32,478)
            second=rng.randint(522,862)
            for x,y in orig[:8]:
                new=x[:19]
                for slot,start in zip([19,36,53],[first,second,1024]):
                    n=start-len(new)
                    fill=tok.encode('The passage describes a quiet room. A person sits beside the table and opens a book. Nothing else happens. ',add_special_tokens=False).ids
                    new+=(fill*50)[:n-1]+[198]
                    if slot!=53:
                        new+=x[slot:slot+17]
                replace={orig[0][1]:ids[i],orig[1][1]:ids[j]}
                target=replace[y]
                for start in [first,second]:new[start+15]=replace[new[start+15]]
                assert len(new)==1024
                rows.append((new+x[216:],target))
        return rows
    return dict(train=cases(edges,130),layout=cases(edges[:16],131)+cases(edges[16:],132),held=cases(hold,133))

def batches(arm,seed):
    if arm=='C':
        rng=random.Random(seed)
        order=[]
        for _ in range(13):
            rows=rng.sample(range(128),128)
            order.extend([[2*j+i for j in rows[k:k+4] for i in range(2)] for k in range(0,128,4)])
        return order[:400]
    order=[list(range(8*j,8*j+8)) for n,j in old.schedule(seed)[:360]]
    if arm=='B':
        rng=random.Random(seed)
        for start in range(0,200,2):
            groups=[rng.sample(range(j,j+4),4) for j in [0,4]]
            for t in [0,1]:
                order[start+t]=[2*j+i for g in groups for j in g[t*2:t*2+2] for i in range(2)]
    return order

def make_job(arm,seed,data,src):
    return dict(arm=arm,seed=seed,name=f'{LABEL[arm]}-s{seed}',source=src,
                data=p.digest(data),order=p.digest(batches(arm,seed)),limit=LIMIT[arm])

def paired(model,mem,x,cut,segment=512):
    with torch.autocast(x.device.type,dtype=torch.bfloat16,enabled=x.is_cuda):
        w=m.encode(model,mem,x[::2,:cut],segment)
        # Both questions read the same state. Only the three weights are used in query mode.
        shared=[(tuple(t.repeat_interleave(2,0) for t in weights),None) for weights,_ in w]
        return m.answer(model,mem,x[:,cut:],shared)

def update(model,mem,opt,x,y,i,low,cut,segment=512,micro=4):
    if cut==216 and not low:return prev.update(model,mem,opt,x,y,i,cut)
    if cut==216:
        def adjust(opt,args,kwargs):
            for group in opt.param_groups:group['lr']*=.1
        hook=opt.register_step_pre_hook(adjust)
        try:return prev.update(model,mem,opt,x,y,i,cut)
        finally:hook.remove()
    opt.zero_grad(set_to_none=True)
    import math
    for g in opt.param_groups:
        peak=g['peak']
        g['lr']=peak*i/200 if i<=200 else 1e-5+(peak-1e-5)*.5*(1+math.cos(math.pi*(i-200)/200))
    before=mem[-1].initial.detach().clone()
    loss=0.
    for u,v in zip(x.split(micro),y.split(micro)):
        l=F.cross_entropy(paired(model,mem,u,cut,segment),v,reduction='sum')/len(y)
        l.backward()
        loss+=l.detach()
    decay=torch.stack([layer.decay.weight.grad.norm() for layer in mem]).norm()
    norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
        mem.parameters(), 1.0, error_if_nonfinite=True
    )
    opt.step()
    delta=(before-mem[-1].initial).detach().abs().max()
    assert torch.isfinite(loss) and torch.isfinite(delta) and delta>0
    return dict(nll=loss.item(),grad=norm.item(),change=delta.item(),decay=decay.item(),lr=[g['lr'] for g in opt.param_groups])

@torch.no_grad()
def evaluate(model,mem,batch,cut,segment=512):
    if cut==216:return prev.pairs(model,mem,batch,cut)
    x,y=batch
    logits=torch.cat([paired(model,mem,u,cut,segment) for u in x.split(8)])
    assert torch.isfinite(logits).all()
    pred=logits.argmax(1)
    return dict(pred=pred.tolist(),target=y.tolist(),nll=F.cross_entropy(logits,y).item(),
                both=(pred==y).view(-1,2).all(1).sum().item())

def save(out,mem,opt,st,commit):
    old.g.save(out/'latest.pt',mem,opt,st)
    p.atomic_json(out/'progress.json',st)
    commit()

def fit(model,panels,c,folder,commit,start,cut,segment=512,pause=0):
    arm,seed=c['arm'],c['seed']
    order=batches(arm,seed)
    assert p.digest(order)==c['order']
    train=panels['train']
    mem=m.build(model,seed)
    opt=prev.optim(mem)
    summary={}
    for mode in (['prefix','control','low'] if arm=='A' else ['both' if arm=='B' else 'multi']):
        out=folder/mode
        out.mkdir(parents=True,exist_ok=True)
        last=out/'latest.pt'
        st=dict(contract=c,mode=mode,steps=[],probes=[])
        if last.exists():
            st=old.g.restore(last,mem,opt,c)
            assert st['mode']==mode
        elif mode in ('control','low'):
            base=folder/'prefix/latest.pt'
            st=old.g.restore(base,mem,opt,c)
            assert st['mode']=='prefix' and len(st['steps'])==200
            st.update(mode=mode,parent=p.file_sha256(base))
        end=200 if mode=='prefix' else len(order)
        for i in range(len(st['steps'])+1,end+1):
            x,y=[v[order[i-1]] for v in train]
            stats=update(model,mem,opt,x,y,i,mode=='low',cut,segment)
            st['steps'].append(stats)
            if i in (1,200,201,202,205,210,240,320,360,400) or i%40==0:
                row=dict(step=i,elapsed=time.monotonic()-start)
                if arm!='C' or i in (1,200,400):
                    row['train']=evaluate(model,mem,train,cut,segment)
                st['probes'].append(row)
                print(c['name'],mode,i,round(stats['nll'],5),stats['change'],row.get('train',{}).get('both'),round(row['elapsed']),flush=True)
            stop=(i==pause or time.monotonic()-start>c['limit']-80)
            if stop or i==end or (arm=='C' and i%100==0):
                save(out,mem,opt,st,commit)
                if stop and i<end:return dict(incomplete=mode,steps=i)
        st=old.g.restore(last,mem,opt,c)
        assert len(st['steps'])==end
        final={k:evaluate(model,mem,v,cut,segment) for k,v in panels.items()}
        assert final['train']['pred']==st['probes'][-1]['train']['pred']
        summary[mode]=dict(state=st,final=final,sha=p.file_sha256(last))
    return summary

def launch(c):
    start=time.monotonic()
    model,tok=prev.kv.s.tr.host()
    arm=c['arm']
    data=dataset(tok,Path('/pilot-template.json'),arm)
    assert make_job(arm,c['seed'],data,p.source_fingerprint(p.ROOT))==c
    folder=Path('/artifacts/output')/NAME/c['name']
    result=fit(model,p.tensors(data,'cuda'),c,folder,p.artifacts.commit,start,1024 if arm=='C' else 216)
    assert p.base.verify_backbone(model,p.base.PARENT)['verified_equal']
    obj=dict(contract=c,results=result,seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    p.atomic_json(folder/'result.json',obj)
    p.artifacts.commit()
    return obj

def worker(arm):
    return app.function(image=p.image,cpu=3,memory=24576,gpu='A100-40GB',volumes={'/artifacts':p.artifacts},
                        timeout=LIMIT[arm],retries=0,max_containers=2,single_use_containers=True)

@worker('A')
def fork(c):
    assert c['arm']=='A'
    return launch(c)

@worker('B')
def mixed(c):
    assert c['arm']=='B'
    return launch(c)

@worker('C')
def segments(c):
    assert c['arm']=='C'
    return launch(c)
