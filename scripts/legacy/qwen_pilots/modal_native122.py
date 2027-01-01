"""Matched J continuation on controlled RULER single-key examples and synthetic replay."""
import time,random,json
from pathlib import Path
from jaxtyping import Float
import modal,torch
from scripts.legacy.qwen_pilots import modal_j_transfer as tr
from scripts.legacy.qwen_pilots.modal_workshop_screen import decode
p=tr.p
NAME='taal-native-122'
app=modal.App(NAME,include_source=False)

def teach(model,mem,ids,tgt):
    # Advanced indices [answer position, batch] gather each teacher-forced position.
    pos=torch.arange(tgt.shape[1],device=ids.device)[:,None]+ids.shape[1]-1
    x=torch.cat([ids,tgt[:,:-1]],1)
    logits=p.logits(model,mem,x,last_indices=pos).transpose(0,1)
    return torch.nn.functional.cross_entropy(logits.flatten(0,1),tgt.flatten())

def update(model,mem,opt,batch,synthetic):
    opt.zero_grad(set_to_none=True)
    losses=[]
    for x,y in [batch,synthetic]:
        loss=teach(model,mem,x,y.view(len(y),-1))
        (loss/2).backward()
        losses.append(float(loss.detach()))
    norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
        mem.parameters(), 1.0, error_if_nonfinite=True
    )
    before=[m.a.detach().clone() for m in mem.values()]
    opt.step()
    change=max(float((a-m.a.detach()).abs().max()) for a,m in zip(before,mem.values()))
    assert change>0
    return dict(loss=losses,grad=float(norm),delta=change)

def numeric(rows,tok,device):
    ids=torch.tensor([x for x,y in rows],device=device)
    tgt=torch.tensor([tok.encode(' '+y,add_special_tokens=False).ids for x,y in rows],device=device)
    return ids,tgt

@torch.no_grad()
def check(model,mem,rows,tok,panels):
    out={s:p.evaluate(model,mem,panels[s]) for s in ('train','held')}
    for k,r in rows.items():
        out[k]=[]
        for i in range(0,len(r),8):
            out[k]+=decode(model,mem,'J',r[i:i+8],tok)
    return out

def fit(model,mem,opt,panels,rows,tok,c,out,commit,stage,steps=96,offset=1200):
    device=next(model.parameters()).device
    train=numeric(rows['numbers'],tok,device)
    mode=c['arm']
    path=out/(mode+'.pt')
    state=dict(contract=c,steps=[],checks=[])
    if path.exists():
        ck=torch.load(path,map_location='cpu',weights_only=True)
        mem.load_state_dict(ck['memory'])
        opt.load_state_dict(ck['optimizer'])
        state=ck['state']
        assert state['contract']==c
        torch.set_rng_state(ck['cpu_rng'])
        if ck['cuda_rng'] is not None:torch.cuda.set_rng_state(ck['cuda_rng'])
    opt.param_groups[0]['lr']=c['lr']
    rng=random.Random(c['seed']+stage)
    def shuffled(n):
        return [i for _ in range((steps*4+n-1)//n) for i in rng.sample(range(n),n)]
    order=shuffled(len(train[0]))
    replay=shuffled(len(panels['train'][0]))
    extra=shuffled(len(panels['train'][0]))
    def take(data,indices,j):
        return tuple(t[indices[j*4:j*4+4]] for t in data)
    for j in range(len(state['steps'])-stage*steps,steps):
        assert j>=0
        numeric_arm=mode=='ruler'
        first=take(train,order,j) if numeric_arm else take(panels['train'],extra,j)
        second=take(panels['train'],replay,j)
        v=update(model,mem,opt,first,second)
        v.update(stage=stage,indices=(order if numeric_arm else extra)[j*4:j*4+4],replay=replay[j*4:j*4+4])
        state['steps'].append(v)
        n=len(state['steps'])
        assert all(int(v['step'])==n+offset for v in opt.state.values())
        if j==0 or (j+1)%24==0 or j+1==steps:
            print(c['name'],mode,n+offset,v['loss'],v['delta'],flush=True)
            tr.g.save(path,mem,opt,state)
            p.atomic_json(out/(mode+'-progress.json'),state)
            commit()
    if len(state['checks'])==stage:
        scores=check(model,mem,rows,tok,panels)
        state['checks'].append(scores)
        tr.g.save(path,mem,opt,state)
        tr.g.save(out/f'{mode}-stage{stage}.pt',mem,opt,state)
        commit()
    return state

def passes(r):
    hits=lambda rows:sum(a['correct'] for a in rows)
    return hits(r['numbers'][::2])>=7 and hits(r['numbers'][1::2])>=7 and hits(r['dev'][::2])>=7 and r['train']['both']>=22

@app.function(image=p.image,cpu=2,memory=16384,gpu='A100-40GB',volumes={'/artifacts':p.artifacts},
              timeout=950,retries=0,max_containers=3,single_use_containers=True)
def adapt(c):
    start=time.monotonic()
    assert c['source']==p.source_fingerprint(p.ROOT)
    model,tok=tr.host()
    data=tr.prev.panels(tok,Path('/pilot-template.json'),c['seed'])
    assert p.digest(data)==c['ref']['contract']['data']
    panels=p.tensors(data['original'],'cuda')
    out=Path('/artifacts/output')/NAME/c['name']
    out.mkdir(parents=True,exist_ok=True)
    mem,opt=tr.restore(model,c['ref'])
    mem.eval()
    rows=dict(numbers=c['numbers'][:16],dev=c['dev'])
    result=dict(contract=c,before=check(model,mem,rows,tok,panels),arms={})
    result['base']={k:decode(model,{},k,c['dev'],tok) for k in ['full','SW128']}
    p.atomic_json(out/'before.json',result)
    p.artifacts.commit()
    for stage in range(2):
        if stage:
            rows['numbers']=c['numbers']
        for arm in ['ruler','replay']:
            mem,opt=tr.restore(model,c['ref'])
            mem.eval()
            state=fit(model,mem,opt,panels,rows,tok,dict(c,arm=arm),out,p.artifacts.commit,stage)
            state.update(sha=p.file_sha256(out/(arm+'.pt')))
            result['arms'][arm]=state
            p.atomic_json(out/'progress.json',result)
            p.artifacts.commit()
        if not passes(result['arms']['ruler']['checks'][-1]):break
    for arm in ['ruler','replay']:
        mem.load_state_dict(torch.load(out/(arm+'.pt'),weights_only=True,map_location='cpu')['memory'])
        result['arms'][arm]['transfer']={k:decode(model,mem,'J',v,tok) for k,v in c['transfer'].items()}
    assert p.base.verify_backbone(model,p.base.PARENT)['verified_equal']
    result['seconds']=time.monotonic()-start
    p.atomic_json(out/'result.json',result)
    p.artifacts.commit()
    return result
