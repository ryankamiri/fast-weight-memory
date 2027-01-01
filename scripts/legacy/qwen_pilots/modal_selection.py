"""Matched swaps and numerical stability audit of the report 120 endpoints."""
import json,time,modal,torch
from pathlib import Path
from scripts.legacy.qwen_pilots import modal_j_transfer as tr, modal_workshop_controls as wc
from scripts.legacy.qwen_pilots.modal_workshop_screen import decode
p=tr.p
NAME='taal-selection-122'
DIR=tr.DIR.parent/'122_replication'
app=modal.App(NAME,include_source=False)

@torch.no_grad()
def trace(model,mem,x):
    stats={}
    handles=[]
    for k,m in mem.items():
        chunks=[]
        stats[k]=dict(chunks=chunks)
        def observe(j,a,b,ma,mb,items=chunks):
            items.append(torch.stack([v.norm() for v in (a,b,ma,mb)]))
        m.state_observer=observe
        def grab(module,args,r,key=k):
            stats[key]['direct']=r*module.gate.tanh()
        handles.append(m.register_forward_hook(grab))
        # Capture the unmodified layer input separately from virtual K/V projection calls.
        def incoming(mod,args,key=k):
            stats[key]['x']=args[0]
        handles.append(model.model.layers[int(k)].input_layernorm.register_forward_pre_hook(incoming))
    try:
        ref=p.logits(model,mem,x)
        for k,s in stats.items():
            h=s.pop('x')
            add=model.model.layers[int(k)].self_attn.o_proj(s.pop('direct').flatten(2))
            s['read']=torch.stack([v.norm(dim=-1) for v in (add,h)],-1)[0].tolist()
            s['chunks']=torch.stack(s['chunks']).tolist()
    finally:
        for h in handles:h.remove()
        for m in mem.values():del m.state_observer
    padded=p.logits(model,mem,torch.nn.functional.pad(x,(0,8)),last_indices=x.new_tensor([x.size(1)-1]))
    return dict(stats=stats,error=float((ref-padded).abs().max()),same=bool(ref.argmax()==padded.argmax()))

@torch.no_grad()
def visible(model,mem,arm,rows,tok):
    dev=next(model.parameters()).device
    result={}
    for mode in (['intact','direct','virtual','off'] if arm=='J' else ['intact','off']):
        for m in mem.values():
            m.kv=arm=='J' and mode in ('virtual','intact')
            m.additive=mode in ('direct','intact')
        route=mem if mode!='off' else {}
        result[mode]=decode(model,route,'SW128',rows,tok)
        print(arm,mode,'hits',sum(z['correct'] for z in result[mode]),flush=True)
    for m in mem.values():m.kv,m.additive=arm=='J',True
    return result

@torch.no_grad()
def swap(model,mem,batch,boundary=216):
    x,y=batch
    intact=p.evaluate(model,mem,batch)
    rows=wc.cross(model,mem,batch,boundary)
    identity={}
    for m in mem.values():m.swap_state=True;m.exchange_at=boundary
    for swap_cache in (False,True):
        twin=x[:1].repeat(2,1)
        out=p.logits(model,mem,twin,exchange_at=boundary,swap_cache=swap_cache)
        for m in mem.values():m.swap_state=False
        ref=p.logits(model,mem,twin)
        assert torch.equal(out.argmax(-1),ref.argmax(-1))
        identity[str(swap_cache)]=float((out-ref).abs().max())
        for m in mem.values():m.swap_state=True
    for m in mem.values():m.swap_state=False;del m.exchange_at
    disagreements=sum(v!=intact['pred'][i] for r in rows for i,v in zip(r['indices'],r['pred']['00']))
    return dict(intact=intact,cross=rows,identity=identity,disagree=disagreements)

@app.function(image=p.image,cpu=2,memory=16384,gpu='A100-40GB',volumes={'/artifacts':p.artifacts},
              timeout=975,retries=0,max_containers=4,single_use_containers=True)
def audit(c):
    start=time.monotonic()
    assert c['source']==p.source_fingerprint(p.ROOT)
    model,tok=tr.host()
    data=tr.prev.panels(tok,Path('/pilot-template.json'),c['seed'])
    assert p.digest(data)==c['ref']['contract']['data']
    batch=p.tensors(data['original'],'cuda')['held']
    mem,opt=tr.restore(model,c['ref'])
    mem.eval()
    out=Path('/artifacts/output')/NAME/c['name']
    out.mkdir(parents=True,exist_ok=True)
    r=dict(contract=c,swaps=swap(model,mem,batch),visible={},trace={})
    if c['arm']=='J':
        r['base']={'SW128':p.evaluate(model,{},batch)}
        x,y=batch
        z=torch.cat([p.logits(model,{},t,window=x.size(1)) for t in x.split(8)])
        r['base']['full']=dict(pred=z.argmax(1).tolist(),target=y.tolist())
    p.atomic_json(out/'progress.json',r)
    p.artifacts.commit()
    for k,rows in c['rows'].items():
        r['trace'][k]=trace(model,mem,torch.tensor([rows[0][0]],device='cuda'))
        r['visible'][k]=visible(model,mem,c['arm'],rows,tok)
        p.atomic_json(out/'progress.json',r)
        p.artifacts.commit()
    r['seconds']=time.monotonic()-start
    p.atomic_json(out/'result.json',r)
    p.artifacts.commit()
    return r
