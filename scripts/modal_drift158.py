"""Prefix sweep with identical copy read and query, first-token scores only."""
from jaxtyping import Int
from scripts.modal_ablate158 import prev,m,h,s,time,json,Path,modal,torch,F,DIR,ROOT
NAME='taal-158-prefix'
app=modal.App(NAME,include_source=False)
def panel(c,ds):
    return {k:v[:4] for k,v in ds.items() if k.startswith('qa')}
@torch.no_grad()
def sweep(model,c,tok,data,small=False):
    mem,opt,recipe=m.init(model,c,small)
    cp=mem[0].copy_path
    rooms=[tok.encode(' '+v,add_special_tokens=False).ids[0]%model.config.vocab_size for v in ['office','hallway','kitchen','bathroom','garden','bedroom']]
    def start():return [(r.initial.unbind(),(0.,0.,0.)) for r in mem]
    def advance(st,block):
        return s.segment(model,mem,block,st,True)
    out=[]
    size=128 if small else 2048
    for k,rows in data.items():
        for r in rows:
            x: Int[torch.Tensor, "B T"] = h.tensor(model,[r['ctx']])
            q: Int[torch.Tensor, "R S_query"] = h.tensor(model,[r['q']])
            y=model.model.embed_tokens(q)
            gate=mem[0].gate_time(F.rms_norm(y,(y.shape[-1],),eps=1e-6).mean(1)).sigmoid().item()
            mat=gate*m.offsets(model,cp,x,c)+(1-gate)*m.offsets(model,cp,x,dict(decay=1.))
            sc,_=cp.features(model,q)
            addr=sc[:,-24:,0].softmax(1)[:,None]@cp.address[q[:,-24:]]
            vec=(addr[:,None]@mat).squeeze(2)
            boost=recipe['copy_gain']*cp.gain.clamp(-2,2).exp()*(F.normalize(vec,dim=-1)@cp.vocab.T)[:,0]
            def probe(st,label):
                b=[(w,None) for w,_ in st]
                z=s.segment(model,mem,q,b)[:,-1]
                normed=[F.cosine_similarity(a.flatten(),w.flatten(),dim=0) for layer,(weights,_) in zip(mem,st) for a,w in zip(layer.initial.unbind(),weights)]
                for mode,logits in [('neural',z),('both',z+boost)]:
                    assert torch.isfinite(logits).all()
                    top=int(logits.argmax())
                    out.append(dict(task=k,ix=r['ix'],label=label,mode=mode,token=tok.decode([top]),room=int(top in rooms),margin=float(logits[0,rooms].max()-logits.max()),similarity=float(torch.stack(normed).mean())))
            st=start()
            for j,block in enumerate(x.split(128,1),1):
                st=advance(st,block)
                if j*128%size==0 and j*128<=x.size(1):probe(st,str(j*128))
            probe(st,'end')
            for label,tape in [('last',x[:,-size:]),('repeat',x[:,:size].repeat(1,3))]:
                st=start()
                for block in tape.split(128,1):st=advance(st,block)
                probe(st,label)
        print(k,len(out),flush=True)
    return out
@app.function(image=prev.image,**m.opts)
def verify(c):
    start=time.monotonic()
    prev.validate(dict(c,source=c['previous']))
    src=Path('/long157.json')
    assert s.base.digest(src)==c['data'] and s.base.digest(__file__)==c['source']
    model=m.u.load_model().eval().requires_grad_(False)
    tok=s.old.Tokenizer.from_file('/q3tok.json')
    answers=sweep(model,c,tok,panel(c,json.loads(src.read_text())))
    obj=dict(contract=c,logs=[],answers=dict(probes=answers),seconds=time.monotonic()-start)
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
