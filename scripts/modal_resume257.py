"""Bounded continuation of 257 from the last committed optimizer state. No recipe changes."""
import json, time, shutil
from pathlib import Path
from scripts import modal_baselines257 as old
from jaxtyping import Float, Int
from scripts.modal_baselines257 import modal, torch, s, m, a, digest, tensors, objective, build
NAME='conam-257-checkpoint-recovery'
app=modal.App(NAME,include_source=False)
ROOT=old.ROOT.parent/NAME
T=old.T/'resume'
@torch.no_grad()
def evaluate(net,rows,eos,cap):
    write,predict = net[3:5]
    result = []
    for b in rows:
        state = write([b])[0]
        data = list(tensors(state))
        before = [t._version for t in data]
        hits = []
        failures=[]
        for row in b['rows']:
            prompt = dict(rows=[dict(q=row['q'],y=[eos])])
            pred = []
            for _ in range(cap):
                prior: Int[torch.Tensor, "1 S_prefix"] = torch.tensor(
                    [pred], dtype=torch.long, device=data[0].device
                )
                z: Float[torch.Tensor, "vocab_size"] = predict(prompt,prior,state)[0][0,-1]
                if not torch.isfinite(z).all():
                    failures.append(dict(question=len(hits),partial=list(pred),
                        invalid_state_tensors=sum(not bool(torch.isfinite(v).all()) for v in data)))
                    pred=None
                    break
                pred.append(int(z.argmax()))
                if pred[-1] in (151643,eos):
                    break
            hits.append(pred)
        assert before==[t._version for t in data]
        result.append(dict(pred=hits,invalid=failures,retained_bytes=sum(t.numel()*t.element_size() for t in data)))
    return result


def work(model,c,ds,p,commit,interrupt=None):
    start = time.monotonic()
    net = build(model,c)
    opt,params,handles,write,predict,mem = net
    eos = c['recipe']['eos']
    logs = []
    device = model.device
    path = p/'resume.pt'
    if path.exists():
        stored = torch.load(path,map_location='cpu',weights_only=True)
        assert stored['contract']==c
        with torch.no_grad():
            for dst,src in zip(params,stored['params'],strict=True):
                dst.copy_(src)
        opt.load_state_dict(stored['opt'])
        logs = stored['logs']
        torch.set_rng_state(stored['cpu'])
        if device.type=='cuda':
            torch.cuda.set_rng_state(stored['cuda'])
        assert max(int(t['step']) for t in opt.state.values())==len(logs)
        del stored
    groups = {g['name']:sum(p.numel() for p in g['params']) for g in opt.param_groups}
    print('initialized',c['name'],groups,len(logs),flush=True)
    for i in range(len(logs),c['steps']):
        b = ds['train'][i]
        for g in opt.param_groups:
            warm = min(1.,(i+1)/12) if g['name'] in ('decoder','core','memory-lora') else 1.
            g['lr'] = g['peak']*warm
        opt.zero_grad(set_to_none=True)
        loss,ce = objective(predict,b,eos)
        loss.backward()
        norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        # Confirm an actual memory parameter changes, not just a Qwen LoRA tensor.
        core = next(g['params'] for g in opt.param_groups if g['name']=='core')
        assert torch.isfinite(loss) and torch.isfinite(ce)
        # A scalar can have a tiny gradient yet not change at FP32 precision.
        watch = next(t for t in core if t.grad is not None and t.grad.abs().max().item()>0)
        matrices=[t for t in core if t.ndim>=2 and t.grad is not None]
        matrix=max(matrices,key=lambda p:p.numel())
        sample: Float[torch.Tensor, "*matrix"] = matrix.detach().clone()
        before: Float[torch.Tensor, "*param"] = watch.detach().clone()
        opt.step()
        movement = (watch.detach()-before).abs().max().item()
        if movement==0.:
            movement=(matrix.detach()-sample).abs().max().item()
            print('first-tensor-rounded',c['name'],i+1,watch.numel(),movement,flush=True)
        assert movement>0 and torch.isfinite(matrix).all()
        del sample
        logs.append([loss.item(),ce.item(),norm.item(),movement,len(b['ctx']),len(b['rows'])])
        del loss,ce,before
        if i<2 or (i+1)%48==0:
            print('updated',c['name'],i+1,logs[-1],round(time.monotonic()-start,2),flush=True)
        if (i+1)%144==0 or i+1 in (interrupt,c['steps']):
            torch.save(dict(contract=c,logs=logs,params=[v.detach() for v in params],opt=opt.state_dict(),
                cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state() if device.type=='cuda' else None),p/'tmp.pt')
            (p/'tmp.pt').replace(path)
            commit()
            if i+1==interrupt:
                for handle in handles:
                    handle.remove()
                return None
    result = dict(contract=c,groups=groups,logs=logs,sha=digest(path))
    for panel in ('tiny','dev','probe'):
        print('scoring',c['name'],panel,len(ds[panel]),flush=True)
        result[panel] = evaluate(net,ds[panel],eos,9 if c['bench']=='word' else 32)
    for handle in handles:
        handle.remove()
    return result



def check(job):
    c=job['original']
    old.check(c)
    assert job['source']==digest(__file__) and job['app']==NAME
    assert job['name']==c['name'] and job['name'] in (
        'story-gateddelta-low','story-gateddelta-high','word-titans-low','word-titans-high',
        'story-titans-low','story-titans-high','word-gateddelta-low','word-gateddelta-high')
    assert job['steps']==576 and job['error'] in ('evaluation-nonfinite','update-observer')

@app.function(image=old.image,**dict(m.opts,gpu='A100-80GB',max_containers=6,timeout=1800))
def run(job):
    start=time.monotonic()
    check(job)
    c=job['original']
    s.base.artifacts.reload()
    src=old.ROOT/c['name']
    assert not (src/'result.json').exists()
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=True)
    raw=src/'resume.pt'
    parent=digest(raw)
    assert not (p/'resume.pt').exists()
    shutil.copyfile(raw,p/'resume.pt')
    assert digest(p/'resume.pt')==parent
    snapshot=torch.load(p/'resume.pt',map_location='cpu',weights_only=True)
    offset=len(snapshot['logs'])
    assert snapshot['contract']==c and offset>0
    assert offset==576 if job['error']=='evaluation-nonfinite' else offset<576
    print('verified immutable checkpoint',c['name'],offset,parent,flush=True)
    del snapshot
    ds=json.loads(Path('/'+c['bench']+'257.json').read_bytes())
    obj=work(a.b.load(c['recipe']),c,ds,p,s.base.artifacts.commit)
    assert digest(raw)==parent
    obj.update(seconds=time.monotonic()-start,device=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated(),
               recovered_from=parent,offset=offset,contract=job)
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    print('finished',c['name'],obj['seconds'],flush=True)
    return obj
