"""Neural-only recombination, fork the single-digit state and optimizer."""
from scripts import modal_neural168 as orig
from jaxtyping import Float
from scripts.modal_neural168 import a,m,u,h,s,write,assess,torch,F,modal,random,Path,time,json,digest,DIR
NAME='taal-168-neural-pairs'
ROOT=orig.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
def check(c):
    assert c['source']==digest(__file__) and c['original']==digest(orig.__file__)
    assert c['path']=='neural' and c['width']==0 and c['chunk']==128 and c['controller']=='none'
    assert c['mode'] in ['fixed','length','move'] and c['steps']==192
    assert c['name']=='pairs-'+c['mode']

def data(tok):
    def ids(x):return tok.encode(x,add_special_tokens=False).ids
    filler=ids(' The grass is green. The sky is blue.')*180
    def make(v,n=256,p=0,key='amber'):
        x=filler[:p]+ids(f'The secret number for {key} is {v}.')
        assert len(x)<=n-128
        return dict(ix=int(v),ctx=x+filler[:n-len(x)],q=ids(f'What is the secret number for {key}? The number is'),gold=v,y=ids(v)+[151645])
    held=[f'{i}{(i+j)%8}' for j in (1,4) for i in range(8)]
    train=[f'{i}{j}' for i in range(8) for j in range(8) if f'{i}{j}' not in held]
    assert len(train)==48 and len(held)==16 and not set(train)&set(held)
    panels=dict(train=[make(v) for v in train],held=[make(v) for v in held],long=[make(v,512) for v in held],
        longer=[make(v,1024) for v in held],move=[make(v,256,48) for v in held],key=[make(v,key='willow') for v in held])
    return train,make,panels

def fit(model,c,p,tok,commit,parent,small=False):
    mem,opt,ct=a.setup(model,c)
    assert not any(t.requires_grad for t in mem[0].copy_path.parameters())
    assert digest(parent)==c['sha']
    logs,_=h.restore(parent,c['parent'],mem,opt)
    offset=len(logs)
    assert small or offset==128
    train,make,panels=data(tok)
    def tensor(rows,k):
        t=h.tensor(model,[r[k] for r in rows])
        return t%256 if small else t
    checks={}
    for i in range(c['steps']):
        if i%12==0:random.Random(1680+i).shuffle(train)
        n=256 if c['mode']=='fixed' else random.Random(710+i).choice([256,256,384,512])
        p0=random.Random(313+i).choice([0,16,32,64,80]) if c['mode']=='move' else 0
        batch=train[4*(i%12):4*(i%12+1)]
        rows=[make(v,n,p0) for v in batch]
        x,q,y=[tensor(rows,k) for k in ('ctx','q','y')]
        assert x.shape==(4,n) and y.shape==(4,3)
        opt.zero_grad(set_to_none=True)
        st=write(model,mem,x,128)
        assert st[0] is None and st[2] is None
        z=a.logits(model,mem,ct,c,st,q,y[:,:-1],3)
        if i==0 and small:
            with torch.no_grad():
                solo=a.logits(model,mem,ct,c,write(model,mem,x[:1],128),q[:1],y[:1,:-1],3)
                torch.testing.assert_close(solo,z[:1],atol=1e-4,rtol=1e-4)
        loss: Float[torch.Tensor, ""] = F.cross_entropy(z.flatten(0,1),y.flatten())
        loss.backward()
        norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
            mem.parameters(), 1.0, error_if_nonfinite=True
        )
        start=mem[-1].initial.detach().clone()
        opt.step()
        logs.append(dict(step=len(logs)+1,gold=batch,length=n,pos=p0,loss=loss.item(),norm=norm.item(),delta=(start-mem[-1].initial).abs().max().item()))
        del loss,st,z
        if i<2 or (i+1)%32==0:print(c['name'],logs[-1],flush=True)
        if i+1 in (96,c['steps']):
            sha=h.save(p,c,mem,opt,logs,checks.copy())
            commit()
            assert h.restore(p/f'step{len(logs)}.pt',c,mem,opt)==(logs,checks)
            checks[str(len(logs))]=sha
    assert max(r['delta'] for r in logs[offset:])>0
    ans={}
    for k,rows in panels.items():
        if small:
            rows=rows[:2]
            for r in rows:
                for key in ('ctx','q'):r[key]=[i%256 for i in r[key]]
        ans[k]=assess(model,mem,ct,c,rows,tok,k=='held')
        print(c['name'],k,sum(v['hit'] for v in ans[k]),len(rows),flush=True)
    return dict(contract=c,logs=logs,checks=checks,answers=ans)

@app.function(image=orig.image,**dict(m.opts,max_containers=3,timeout=1200))
def run(c):
    check(c)
    t=time.monotonic()
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    tok=s.old.Tokenizer.from_file('/q3tok.json')
    model=u.load_model().eval().requires_grad_(False)
    o=fit(model,c,p,tok,s.base.artifacts.commit,orig.ROOT/c['parent']['name']/'step128.pt')
    o['seconds']=time.monotonic()-t
    (p/'result.json').write_text(json.dumps(o,allow_nan=False))
    s.base.artifacts.commit()
    return o
