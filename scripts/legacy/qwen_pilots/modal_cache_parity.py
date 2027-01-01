"""121b. Separate cache drift from recomputed prefix shape sensitivity."""
import modal,torch
from scripts.legacy.qwen_pilots import modal_j_diagnostics as bench
from scripts.legacy.qwen_pilots.pilot_cache import cached
p=bench.p
NAME='taal-cache-check-121b'
app=modal.App(NAME,include_source=False)

def compare(a,b):
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    return dict(error=float((a-b).abs().max()),same=bool(torch.equal(a.argmax(1),b.argmax(1))))

@torch.inference_mode()
def check(model,mem,ids,window=128):
    cache={}
    checks=[]
    left=0
    width=ids.size(1)
    for end in range(width-4,width+1):
        x=ids[:,:end]
        y=cached(model,mem,ids[:,left:end],cache,window)
        fresh=cached(model,mem,x,{},window)
        ref=p.logits(model,mem,x,window=window)
        padded=p.logits(model,mem,torch.nn.functional.pad(x,(0,8)),window=window,
                        last_indices=torch.tensor([end-1],device=x.device))
        checks.append(dict(end=end,fresh=compare(fresh,ref),stream=compare(y,ref),padding=compare(padded,ref)))
        left=end
    return checks

@app.function(image=p.image,cpu=2,memory=16384,gpu='A100-40GB',volumes={'/artifacts':p.artifacts},
              timeout=520,retries=0,max_containers=1,single_use_containers=True)
def validate(c):
    model,tok,arms,out=bench.start(c)
    result=dict(source=c['source'],hash=c['hash'],checks={})
    for mode in ['SW128','A','J']:
        mem=arms[mode]
        for row in c['data']:
            ids=torch.tensor([row],device='cuda')
            test=torch.cat([ids,ids[:,:((1-len(row))%8)]],1)
            scores=check(model,mem,test)
            valid=all(s[k]['same'] and s[k]['error']<.05 for s in scores for k in ('fresh','stream'))
            print(mode,len(row),valid,[(key,max(s[key]['error'] for s in scores)) for key in ('fresh','stream','padding')],flush=True)
            rec=result['checks'][mode+str(len(row))]=dict(scores=scores,valid=valid)
            if valid:
                for _ in range(1):bench.timing(model,mem,ids,128,torch.cuda.synchronize)
                rec['trials']=[bench.timing(model,mem,ids,128,torch.cuda.synchronize) for _ in range(3)]
            bench.save(out,result)
    bench.save(out,result,True)
    return result
