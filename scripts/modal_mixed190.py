"""Frozen Study 189 checkpoint. Diagnostic probes are fitted offline only."""
from scripts import modal_continue189 as prev
from scripts.modal_continue189 import w,a,s,h,m,e,cap,torch,json,time,digest,Path,modal
from torch.nn import functional as F
NAME='taal-190-mixed-readout'
ROOT=a.ROOT.parent/NAME
T=w.T.parent/'190_mixed'
app=modal.App(NAME,include_source=False)
image=prev.parent.image.add_local_file(T/'data.json','/data190.json')

def check(c):
    prev.check(c['origin'])
    assert c['app']==NAME and c['source']==digest(__file__)
    assert c['name']=='mixed-frozen-wide-V-576' and len(c['sha'])==64

@torch.no_grad()
def evaluate(model,mem,r,ds):
    vocab=ds['vocab']
    vids=h.tensor(model,vocab)
    results=[]
    states=[]
    for j in range(0,len(ds['rows']),4):
        batch=ds['rows'][j:j+4]
        neutral=[]
        for b in batch:
            ctx=b['ctx'].copy()
            for row in b['rows']:ctx[row['pos']]=ds['neutral']
            neutral.append(dict(b,ctx=ctx))
        _,refs,_,_,_=w.write(model,mem,r,neutral)
        st,saved,q,y,n=w.write(model,mem,r,batch)
        assert n==2
        # Fixed coordinate sample from both matrices in every layer, shared over passages.
        sketch=[]
        for layer,weights in zip(mem,st):
            for weight,initial in zip(weights,layer.initial):
                v=weight[::2].flatten(1)
                idx=torch.linspace(0,v.size(1)-1,min(256,v.size(1)),device=v.device).long()
                sketch.append(v[:,idx]-F.normalize(initial,dim=-2).flatten()[idx])
        states.extend(torch.cat(sketch,1).tolist())
        def read(keys,oracle=False):
            z,aux,metrics,rep=w.predict(model,mem,r,(st,keys,q,y,n),prior=q[:,:0],oracle=oracle)
            return z[:,0],aux[:,0],rep[:,0]
        z,aux,rep=read(saved)
        pred=z.argmax(-1)
        stop=w.predict(model,mem,r,(st,saved,q,y,n),prior=pred[:,None])[0][:,1].argmax(-1)
        # Diagnostic address taken from the same name and location with both values masked.
        ctrl,_,masked=read(refs,True)
        oracle,_,_=read(saved,True)
        branches={}
        for name,logits in [('joint',z),('without_direct',z-aux),('direct',aux),('masked',ctrl),('oracle',oracle)]:
            rank=(logits>logits.gather(1,y[:,:1])).sum(1)+1
            branches[name]=list(zip(logits.argmax(-1).tolist(),rank.tolist(),logits[:,vids].tolist()))
        for i,row in enumerate([t for b in batch for t in b['rows']]):
            results.append(dict(key=row['key'],gold=row['y'][0],pos=row['pos'],stop=int(stop[i]),
                read=rep[i].tolist(),masked=masked[i].tolist(),scores={k:list(v[i]) for k,v in branches.items()}))
        if j%48==0:print('passages',j+len(batch),flush=True)
    return dict(states=states,rows=results)

def work(model,c,ds,ck):
    parent=c['origin']['origin']
    r=parent['recipe']
    mem,opt,_=e.init(model,parent)
    cap.widen(mem,opt)
    w.add(model,mem,opt,parent)
    assert digest(ck)==c['sha']
    logs=h.restore(ck,c['origin'],mem,opt)[0]
    assert len(logs)==c['step']
    audit=prev.audit(opt,len(logs))
    print('frozen',audit,flush=True)
    mem.eval().requires_grad_(False)
    versions=[p._version for p in mem.parameters()]
    result=evaluate(model,mem,r,ds)
    assert versions==[p._version for p in mem.parameters()] and prev.audit(opt,len(logs))==audit
    return dict(contract=c,audit=audit,**result)

@app.function(image=image,**dict(m.opts,max_containers=1,timeout=400))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    ck=prev.ROOT/c['origin']['name']/'step576.pt'
    assert c['step']==576 and digest('/data190.json')==c['data']
    ds=json.loads(Path('/data190.json').read_bytes())
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    o=work(a.b.load(c['origin']['origin']['recipe']),c,ds,ck)
    o['seconds']=time.monotonic()-start
    (p/'result.json').write_text(json.dumps(o,allow_nan=False))
    s.base.artifacts.commit()
    return o
