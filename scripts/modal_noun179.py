"""Query-specific independent decoders on frozen Study 174 states."""
from scripts import modal_confirm173 as e
from jaxtyping import Float
from scripts.modal_confirm173 import a,torch,s,h,m,modal,json,digest,time,Path
from unittest.mock import patch
NAME='taal-179-noun-access'
app=modal.App(NAME,include_source=False)
ROOT=a.ROOT.parent/NAME
D=a.D.parent/'179_noun'
image=a.image.add_local_file(D/'inputs.json','/noun179.json')
def check(c):
    assert c['source']==digest(__file__) and c['app']==NAME
    r=c['recipe']
    a.check(r)
    assert r['banks']==2 and r['width']==0 and r['path']=='neural' and r['steps']==256
    assert r==c['binding']['recipe']
def predict(x,n,y):
    x=x.float()
    x=x-x[:n].mean(0)
    x=torch.nn.functional.normalize(x,dim=-1)
    # Separate decoder per familiar question, no probe test labels used to fit.
    kernel=x@x[:n].T
    labels=torch.nn.functional.one_hot(y[:n],8).float()
    eye: Float[torch.Tensor, "n n"] = torch.eye(n,device=x.device)
    return (kernel[n:]@torch.linalg.solve(kernel[:n]+.1*eye,labels)).argmax(1).tolist()
@torch.no_grad()
def work(model,mem,c,ds,tok):
    r=c['recipe']
    mem.eval().requires_grad_(False)
    proj=torch.randn(mem[0].w,8,device=model.device,generator=torch.Generator(device=model.device).manual_seed(179))
    vocab=sorted({t['y'][2] for t in ds['fit']})
    assert len(vocab)==8
    records=[]
    feats={k:[] for k in ['weights','reads','hidden']}
    def grab(*args):
        z=a_recall(*args)
        reads.append(z[:,-1])
        return z
    a_recall=a.recall
    for name in ['fit','test','old']:
        rows=ds[name]
        for i in range(0,len(rows),4):
            batch=rows[i:i+4]
            x,q,y=a.tensors(model,batch)
            st=a.encode(model,mem,r,x)
            reads=[];hidden=[]
            hook=model.lm_head.register_forward_pre_hook(lambda layer,args:hidden.append(args[0][:,-1]))
            try:
                with patch.object(a,'recall',grab):
                    z=a.logits(model,mem,r,st,q,y[:,:2],1)[:,0]
            finally:hook.remove()
            assert torch.isfinite(z).all() and len(reads)==len(mem)
            if name!='old':
                feats['weights'].append(torch.cat([(w@proj).flatten(1) for ws in st[1] for w in ws],1))
                feats['reads'].append(torch.cat(reads,1))
                feats['hidden'].append(hidden[-1])
            if name!='fit':
                native=a.generate(model,mem,r,tok,st,q,batch)
                off=a.logits(model,mem,r,(None,None,None),q,y[:,:2],1)[:,0]
                for j,v in enumerate(native):
                    target=int(y[j,2])
                    v.update(panel=name,forced=int(z[j].argmax()),target=target,rank=1+int((z[j]>z[j,target]).sum()),closed=vocab[int(z[j,vocab].argmax())],off=int(off[j].argmax()),other=int(y[j^1,2]),margin=float(z[j,target]-z[j,y[j^1,2]]))
                    records.append(v)
            if i%128==0:print(c['name'],name,i,flush=True)
    n=len(ds['fit'])//2
    labels=torch.tensor([vocab.index(t['y'][2]) for t in ds['fit']+ds['test']],device=model.device)
    for k,parts in feats.items():
        x=torch.cat(parts)
        for side in [0,1]:
            out=predict(x[side::2],n,labels[side::2])
            for j,label in enumerate(out):records[2*j+side][k]=vocab[label]
    return dict(contract=c,records=records)
@app.function(image=image,**dict(m.opts,max_containers=3))
def run(c):
    check(c)
    t=time.monotonic()
    assert digest('/noun179.json')==c['data']
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    model=a.b.load(c['recipe'])
    mem,opt,logs=e.init(model,c)
    assert len(logs)==256
    del opt
    o=work(model,mem,c,json.loads(Path('/noun179.json').read_text()),s.old.Tokenizer.from_file('/q3tok.json'))
    o['seconds']=time.monotonic()-t
    (p/'result.json').write_text(json.dumps(o,allow_nan=False))
    s.base.artifacts.commit()
    return o
