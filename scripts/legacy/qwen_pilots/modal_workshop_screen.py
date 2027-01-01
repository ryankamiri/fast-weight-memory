"""Matched development generation on 10 pinned benchmark slices."""
from pathlib import Path
import time
import re
import modal
import torch
from scripts.legacy.qwen_pilots import modal_paired_aj as old

p=old.p
NAME='taal-workshop-screen-120'
app=modal.App(NAME,include_source=False)
REFERENCES={'A':(3,'c5303b519f8cc5c1f8e31ed196c71b2b92aed7b167dda345b2dae0d04d7ca961'),
            'J':(6,'8fdb2ae3dd8a4a2ad4aa1b09ee0a8ec24fe3b714667e3e1df24376f89fa24c8a')}

def answer(text,numeric):
    pattern=r'\b[0-9]{7}\b' if numeric else r'\b(?:garden|bathroom|office|kitchen|bedroom|hallway)\b'
    match=re.search(pattern,text.lower())
    return match.group() if match else None

@torch.inference_mode()
def decode(model,mem,mode,rows,tok,limit=12):
    device=next(model.parameters()).device
    sequences=[list(x) for x,y in rows]
    generations=[[] for row in rows]
    numeric=rows[0][1].isdigit()
    eos=tok.token_to_id('<|endoftext|>')
    active=list(range(len(rows)))
    for step in range(limit):
        width=max(len(sequences[i]) for i in active)
        ids=torch.tensor([sequences[i]+[0]*(width-len(sequences[i])) for i in active],device=device)
        indices=torch.tensor([len(sequences[i])-1 for i in active],device=device)
        z=p.logits(model,mem,ids,window=width if mode=='full' else 128,last_indices=indices)
        assert torch.isfinite(z).all()
        remaining=[]
        for j,t in zip(active,z.argmax(1).tolist(),strict=True):
            generations[j].append(t)
            sequences[j].append(t)
            text=tok.decode(generations[j])
            if t!=eos and answer(text,numeric) is None:
                remaining.append(j)
        active=remaining
        if not active:
            break
    result=[]
    for (_,gold),gen in zip(rows,generations,strict=True):
        text=tok.decode(gen)
        pred=answer(text,numeric)
        result.append(dict(gold=gold,text=text,tokens=gen,pred=pred,correct=pred==gold))
    return result

@app.function(image=p.image,cpu=2,memory=16384,gpu='A100-40GB',volumes={'/artifacts':p.artifacts},
              timeout=1250,retries=0,max_containers=4,single_use_containers=True)
def screen(name,rows,source,digest):
    start=time.monotonic()
    assert source==p.source_fingerprint(p.ROOT) and p.digest(rows)==digest and len(rows)==32
    b=p.base
    b.verify_inference_checkpoint(b.PARENT,p.HOST)
    tok=b.Tokenizer.from_file(str(b.PARENT/'tokenizer.json'))
    model=b.load_model(str(b.PARENT),b.diagnostic_config(b.PARENT,128),dtype=torch.float32)
    verified=b.verify_backbone(model,b.PARENT)
    assert verified['verified_equal']
    model.cuda().eval()
    arms={'full':{},'SW128':{}}
    for arm,(rate,sha) in REFERENCES.items():
        cfg=old.settings(arm,1,416,rate)
        path=Path('/artifacts/output')/old.NAME/cfg['name']/'latest.pt'
        assert p.file_sha256(path)==sha
        ck=torch.load(path,map_location='cpu',weights_only=True)
        assert len(ck['state']['steps'])==1200
        mem=p.build(model,cfg['config'])
        mem.load_state_dict(ck['memory'])
        arms[arm]=mem.eval()
    out=Path('/artifacts/output')/NAME/name
    out.mkdir(exist_ok=True,parents=True)
    state=dict(source=source,digest=digest,references=REFERENCES,name=name,results={},backbone=verified)
    size=4 if max(len(x) for x,y in rows)<=2048 else 2
    for mode,mem in arms.items():
        output=[]
        state['results'][mode]=output
        for i in range(0,32,size):
            output.extend(decode(model,mem,mode,rows[i:i+size],tok))
            if i==0 or len(output)%8==0:
                state['seconds']=time.monotonic()-start
                print(name,mode,len(output),sum(r['correct'] for r in output),round(state['seconds']),flush=True)
                p.atomic_json(out/'progress.json',state)
                p.artifacts.commit()
    assert b.verify_backbone(model,b.PARENT)==verified
    p.atomic_json(out/'result.json',state)
    p.artifacts.commit()
    return state
