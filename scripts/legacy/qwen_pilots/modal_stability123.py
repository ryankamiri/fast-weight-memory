"""Read-only factorization of long-prefix interference at matched positions."""
from pathlib import Path
import time
import modal
import torch
from scripts.legacy.qwen_pilots import modal_j_transfer as tr
from scripts.legacy.qwen_pilots.modal_workshop_screen import decode
from scripts.legacy.qwen_pilots.pilot_cache import cached

p=tr.p
NAME='taal-stability-123'
DIR=tr.DIR.parent/'123_stability'
app=modal.App(NAME,include_source=False)
MODES=['intact','no12','no18','no24','late18','lateAll','freeze','virtual','SW128']
LENGTHS=[256,384,512,640,768,896,1024,1536,2048]

def configure(mem,mode,cut=256):
    for k,m in mem.items():
        m.kv=True
        m.additive=mode not in ('no'+k,'virtual')
        if hasattr(m,'direct_until'):del m.direct_until
        if mode in ('lateAll','late'+k):m.direct_until=cut
        m.write_interventions={i:'hold' for i in range(cut,2080,8)} if mode=='freeze' else {}
    return {} if mode=='SW128' else mem

@torch.no_grad()
def inspect(model,mem,x):
    stats={}
    handles=[]
    def bind(k,m):
        buf=stats[k]={'chunks':[]}
        def observe(j,a,b,ma,mb):
            buf['chunks'].append(torch.stack([v.flatten(1).norm(dim=-1) for v in (a,b,ma,mb)],-1))
        def incoming(mod,args):buf['x']=args[0]
        def raw(mod,args,r):buf['r']=r
        m.state_observer=observe
        handles.append(model.model.layers[int(k)].input_layernorm.register_forward_pre_hook(incoming))
        handles.append(m.register_forward_hook(raw))
    for k,m in mem.items():bind(k,m)
    try:
        logits=p.logits(model,mem,x)
        assert torch.isfinite(logits).all()
        for k,m in mem.items():
            buf=stats[k]
            h,r=buf.pop('x'),buf.pop('r')
            gate=m.gate.tanh()
            direct=model.model.layers[int(k)].self_attn.o_proj((r*gate).flatten(2))
            ratio=direct.norm(dim=-1)/h.norm(dim=-1).clamp_min(1e-12)
            measures=torch.stack([r.flatten(2).norm(dim=-1),direct.norm(dim=-1),h.norm(dim=-1),ratio],-1)
            buf['gate']=gate.flatten().tolist()
            buf['chunks']=torch.stack(buf['chunks'],dim=1).tolist()
            buf['read']=measures.reshape(len(x),-1,8,4).amax(2).tolist()
    finally:
        for handle in handles:handle.remove()
        for m in mem.values():del m.state_observer
    return stats

@torch.no_grad()
def parity(model,mem,x):
    # One greedy suffix step, evaluated at identical prefix and batch size.
    cache={}
    pre=cached(model,mem,x,cache,128)
    nxt=pre.argmax(1,keepdim=True)
    stream=cached(model,mem,nxt,cache,128)
    full=torch.cat([x,nxt],1)
    ref=p.logits(model,mem,full)
    pad=p.logits(model,mem,torch.nn.functional.pad(full,(0,8)),last_indices=x.new_full((len(x),),x.size(1)))
    def compare(z):
        assert torch.isfinite(z).all()
        return dict(error=(z-ref).abs().amax(1).tolist(),same=(z.argmax(1)==ref.argmax(1)).tolist())
    assert torch.isfinite(ref).all()
    return dict(stream=compare(stream),pad=compare(pad))

@torch.no_grad()
def run(model,mem,tok,panels,rows,save,modes=MODES,lengths=LENGTHS,cut=256):
    device=next(model.parameters()).device
    records={}
    for mode in modes:
        active=configure(mem,mode,cut)
        r=records[mode]=dict(pair={},numbers={},trace={},parity={})
        for split,batch in panels.items():
            r['pair'][split]=p.evaluate(model,active,batch)
        for n in lengths:
            if mode not in ('intact','SW128') and n not in (lengths[-3],lengths[-1]):continue
            near=rows['near'+str(n)]
            x=torch.tensor([u for u,y in near],device=device)
            if mode=='intact' or (mode=='freeze' and n==lengths[-1]):
                r['trace'][n]=inspect(model,active,x)
            if n in (lengths[-3],lengths[-1]):
                r['parity'][n]=parity(model,active,x[:2])
            for prefix in (['near','far'] if n in (lengths[-3],lengths[-1]) else ['near']):
                name=prefix+str(n)
                scores=decode(model,active,mode,rows[name],tok)
                r['numbers'][name]=scores
                print(mode,name,sum(i['correct'] for i in scores),len(scores),flush=True)
        save(records)
    configure(mem,'intact')
    return records

@app.function(image=p.image,cpu=2,memory=16384,gpu='A100-40GB',volumes={'/artifacts':p.artifacts},
              timeout=1300,retries=0,max_containers=3,single_use_containers=True)
def screen(c):
    start=time.monotonic()
    assert c['source']==p.source_fingerprint(p.ROOT) and c['hash']==p.digest(c['rows'])
    model,tok=tr.host()
    mem,opt=tr.restore(model,c['ref'])
    mem.eval()
    data=tr.prev.panels(tok,Path('/pilot-template.json'),c['seed'])
    assert p.digest(data)==c['ref']['contract']['data']
    panels=data['original']
    panels['extended']=tr.shifted(panels['held'],extra=128)
    out=Path('/artifacts/output')/NAME/c['name']
    out.mkdir(parents=True,exist_ok=True)
    summary={k:c[k] for k in ('source','name','hash','seed','ref')}
    def save(records):
        p.atomic_json(out/'progress.json',dict(summary,results=records,seconds=time.monotonic()-start))
        p.artifacts.commit()
    records=run(model,mem,tok,p.tensors(panels,'cuda'),c['rows'],save)
    assert p.base.verify_backbone(model,p.base.PARENT)['verified_equal']
    obj=dict(summary,results=records,seconds=time.monotonic()-start)
    p.atomic_json(out/'result.json',obj)
    p.artifacts.commit()
    return obj
