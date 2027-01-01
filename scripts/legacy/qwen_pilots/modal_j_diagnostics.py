"""121. Screen evidence placement and time cached inference after parity."""
import time,statistics
from pathlib import Path
import torch,modal
from safetensors import safe_open
from scripts.legacy.qwen_pilots import modal_j_transfer as train
from scripts.legacy.qwen_pilots.modal_workshop_screen import decode
from architectures.taal.gated_delta import GatedDeltaAdapter
from scripts.legacy.qwen_pilots.pilot_cache import cached, storage_bytes

p=train.p
NAME='taal-j-diagnostics-121'
app=modal.App(NAME,include_source=False)
DELTA='checkpoints/matched-fresh-gated-delta-train-dec03/step-128-immutable/model.safetensors'
SHA='3e0ecff8712b93468f1235b865507c3835d7f3dea351967ff7f4a844bcef27ef'

def delta_modules(model):
    path=Path('/artifacts')/DELTA
    assert p.file_sha256(path)==SHA
    modules=torch.nn.ModuleDict()
    with safe_open(str(path),framework='pt',device='cpu') as handle:
        for i in range(len(model.model.layers)):
            prefix=f'model.layers.{i}.taal.'
            layer=GatedDeltaAdapter(model.config.hidden_size,128,4)
            layer.load_state_dict({key[len(prefix):]:handle.get_tensor(key) for key in handle.keys() if key.startswith(prefix)})
            modules[str(i)]=layer
    return modules.eval().cuda()

def start(c):
    assert c['source']==p.source_fingerprint(p.ROOT) and p.digest(c['data'])==c['hash']
    out=Path('/artifacts/output')/NAME/c['name']
    out.mkdir(parents=True,exist_ok=True)
    model,tok=train.host()
    arms={'full':{},'SW128':{}}
    for arm in ['A','J']:
        mem,opt=train.restore(model,c['refs'][arm])
        arms[arm]=mem.eval()
        del opt
    return model,tok,arms,out

def save(out,obj,done=False):
    p.atomic_json(out/('result.json' if done else 'progress.json'),obj)
    p.artifacts.commit()

@torch.inference_mode()
def parity(model,mem,mode,ids,window):
    cache={}
    left=0
    checks=[]
    for end in [ids.size(1)-4,*range(ids.size(1)-3,ids.size(1)+1)]:
        logits=cached(model,mem,ids[:,left:end],cache,window)
        ref=(cached(model,mem,ids[:,:end],{},window) if mode=='delta'
             else p.logits(model,mem,ids[:,:end],window=window))
        error=float((logits-ref).abs().max())
        same=bool(torch.equal(logits.argmax(1),ref.argmax(1)))
        checks.append(dict(end=end,max_error=error,same=same))
        left=end
    return checks

@torch.inference_mode()
def timing(model,mem,ids,window,sync,steps=16):
    cache={}
    if ids.is_cuda:torch.cuda.reset_peak_memory_stats()
    sync()
    start=time.perf_counter()
    z=cached(model,mem,ids,cache,window)
    token=z.argmax(1,keepdim=True)
    sync()
    elapsed=time.perf_counter()-start
    pre=storage_bytes(cache)
    kv=storage_bytes([v['kv'] for k,v in cache.items() if k!='pos'])
    start=time.perf_counter()
    for _ in range(steps):
        z=cached(model,mem,token,cache,window)
        token=z.argmax(1,keepdim=True)
    sync()
    decode_s=time.perf_counter()-start
    assert torch.isfinite(z).all()
    return dict(seconds_first=elapsed,tokens_s=steps/decode_s,bytes=pre,kv=kv,after=storage_bytes(cache),
                peak=torch.cuda.max_memory_allocated() if ids.is_cuda else 0)

@app.function(image=p.image,cpu=2,memory=16384,gpu='A100-40GB',volumes={'/artifacts':p.artifacts},
              timeout=850,retries=0,max_containers=1,single_use_containers=True)
def profile(c):
    model,tok,arms,out=start(c)
    result=dict(source=c['source'],hash=c['hash'],gpu=torch.cuda.get_device_name(),metrics={})
    for mode in ['full','SW128','A','J','delta']:
        mem=arms[mode] if mode!='delta' else delta_modules(model)
        item=result['metrics'][mode]={}
        window=10000 if mode=='full' else 128
        for row in c['data']:
            ids=torch.tensor([row],device='cuda')
            n=ids.size(1)
            # Span a commit and a KV eviction with a fixed teacher-forced suffix.
            test=torch.cat([ids,ids[:,:((1-n)%8)]],1)
            checks=parity(model,mem,mode,test,window)
            valid=all(j['same'] and j['max_error']<.05 for j in checks)
            print(mode,n,'parity',valid,max(j['max_error'] for j in checks),flush=True)
            rec=item[str(n)]=dict(checks=checks,valid=valid)
            if valid:
                timing(model,mem,ids,window,torch.cuda.synchronize)
                rec['trials']=[timing(model,mem,ids,window,torch.cuda.synchronize) for _ in range(3)]
                print(mode,n,'bytes',rec['trials'][0]['bytes'],flush=True)
            save(out,result)
    save(out,result,True)
    return result

@torch.inference_mode()
def screen_rows(model,mem,mode,rows,tok,size):
    answers=[]
    device=next(model.parameters()).device
    for i in range(0,len(rows),size):
        batch=rows[i:i+size]
        result=decode(model,mem,mode,batch,tok)
        width=max(len(x) for x,y in batch)
        targets=[tok.encode(' '+y,add_special_tokens=False).ids for x,y in batch]
        padded=[x+t for (x,y),t in zip(batch,targets)]
        length=max(map(len,padded))
        x=torch.tensor([z+[0]*(length-len(z)) for z in padded],device=device)
        for j in range(max(map(len,targets))):
            pos=torch.tensor([min(len(ids)+j-1,length-1) for ids,y in batch],device=device)
            z=p.logits(model,mem,x,window=length if mode=='full' else 128,last_indices=pos)
            assert torch.isfinite(z).all()
            for a,target,logit in zip(result,targets,z):
                if j<len(target):
                    a.setdefault('gold_nll',[]).append(-logit.log_softmax(0)[target[j]].item())
        answers.extend(result)
    return answers

@app.function(image=p.image,cpu=2,memory=16384,gpu='A100-40GB',volumes={'/artifacts':p.artifacts},
              timeout=1100,retries=0,max_containers=3,single_use_containers=True)
def diagnostic(c):
    model,tok,arms,out=start(c)
    result=dict(source=c['source'],hash=c['hash'],name=c['name'],results={})
    for condition,rows in c['data'].items():
        record=result['results'][condition]={}
        for mode,mem in arms.items():
            size=4 if max(len(x) for x,y in rows)<2050 else 2
            ans=screen_rows(model,mem,mode,rows,tok,size)
            record[mode]=ans
            print(c['name'],condition,mode,len(ans),sum(a['correct'] for a in ans),flush=True)
            save(out,result)
    save(out,result,True)
    return result
