"""Fresh interaction replication and independent neural-only acquisition tests."""
from scripts import modal_confirm167 as b
from jaxtyping import Float, Int
from scripts.modal_confirm167 import a,s,w,m,h,u,F,torch,modal,json,time,digest,Path
import random
NAME='taal-168-neural-recall'
DIR=w.DIR.parent/'168_no_copy'
ROOT=w.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
image=w.image.add_local_file(DIR/'data.json','/challenge168.json')
def check(c):
    assert c['source']==digest(__file__) and c['base']==digest(a.__file__)
    assert c['steps'] in (0,128,192) and c['eos']==151645
    assert c['name'].replace('-','').isalnum()

def ids(model,r):
    return [h.tensor(model,[r[k]]) for k in ('ctx','q')]
def write(model,mem,x,chunk):
    st=[(layer.initial.unbind(),(0.,0.,0.)) for layer in mem]
    for z in x.split(chunk,1):st=s.segment(model,mem,z,st,True)
    return None,[(v,None) for v,_ in st],None

@torch.no_grad()
def diagnose(model,mem,ct,c,ds,tok):
    out={}
    for key,rows in ds.items():
        if not key.startswith('niah') and key!='catalogue':continue
        out[key]=[]
        prev=None
        for j,r in enumerate(rows):
            if c['path']=='full':
                out[key].append(b.full(model,r,'niah',tok))
                continue
            mat,bank,cache=a.encode(model,mem,ct,c,*ids(model,r))
            z=a.predict(model,mem,ct,c,r,tok,(mat,bank,cache))
            if c['width'] and bank and key.startswith('niah') and j<16:
                if j==0:assert a.predict(model,mem,ct,c,r,tok,(mat,bank,cache))['ids']==z['ids']
                if prev is None:prev=a.encode(model,mem,ct,c,*ids(model,rows[15]))[1]
                past,n,width=cache
                empty=([(k[:,:,:0],v[:,:,:0]) for k,v in past],n,width)
                probe={}
                for kv,p in [('keep',cache),('mask',empty)]:
                    for which,t in [('native',bank),('off',None),('unrelated',prev)]:
                        if kv=='keep' and which=='native':continue
                        probe[kv+'-'+which]=a.predict(model,mem,ct,c,r,tok,(mat,t,p))
                prev=bank
                z['probe']=probe
            out[key].append(z)
        print(c['name'],key,sum(y['hit'] for y in out[key]),len(rows),flush=True)
    return out

@torch.no_grad()
def assess(model,mem,ct,c,rows,tok,ablate=False):
    out=[]
    for i,r in enumerate(rows):
        x,q=ids(model,r)
        st=write(model,mem,x,c['chunk'])
        z=a.predict(model,mem,ct,c,r,tok,st)
        z['hit']=z['text'].strip()==r['gold']
        if ablate:
            other=rows[i-1]
            z['donor']=a.predict(model,mem,ct,c,r,tok,write(model,mem,ids(model,other)[0],c['chunk']))['text']
            z['off']=a.predict(model,mem,ct,c,r,tok,(None,None,None))['text']
        out.append(z)
    return out

def fit(model,c,ds,p,tok,commit):
    assert c['path']=='neural' and c['width']==0
    mem,opt,ct=a.setup(model,c)
    assert not any(t.requires_grad for t in mem[0].copy_path.parameters())
    logs=[];checks={};out={}
    rng=random.Random(c['seed'])
    for phase,budget in [('one',c['steps']),('two',c['next'])]:
        rows=ds[phase]
        pool=[]
        for i in range(budget):
            if not pool:
                pool=list(range(len(rows)))
                rng.shuffle(pool)
            r=rows[pool.pop()]
            x,q=ids(model,r)
            y: Int[torch.Tensor, "R S_target"] = h.tensor(model,[r['y']])
            for g in opt.param_groups:g['lr']=g['peak']*c['rate']*min(1.,(len(logs)+1)/8)
            opt.zero_grad(set_to_none=True)
            st=write(model,mem,x,c['chunk'])
            z=a.logits(model,mem,ct,c,st,q,y[:,:-1],y.size(1))
            losses=F.cross_entropy(z[0],y[0],reduction='none')
            loss: Float[torch.Tensor, ""] = losses.mean()
            loss.backward()
            norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
                mem.parameters(), 1.0, error_if_nonfinite=True
            )
            start=mem[-1].initial.detach().clone()
            opt.step()
            logs.append(dict(step=len(logs)+1,phase=phase,gold=r['gold'],loss=loss.item(),value=losses[:-1].mean().item(),norm=norm.item(),delta=(start-mem[-1].initial).abs().max().item()))
            del st,z,loss,losses
            if i<2 or (i+1)%32==0:print(c['name'],logs[-1],flush=True)
        assert any(v['delta']>0 for v in logs)
        sha=h.save(p,c,mem,opt,logs,checks.copy())
        commit()
        pt=p/f'step{len(logs)}.pt'
        assert digest(pt)==sha and h.restore(pt,c,mem,opt)==(logs,checks)
        checks[str(len(logs))]=sha
        for key in [phase,phase+'shift',phase+'long']:
            out[key]=assess(model,mem,ct,c,ds[key],tok,key==phase)
        score=sum(z['hit'] for z in out[phase])
        print(phase,score,len(rows),flush=True)
        if score<len(rows):break
        if phase=='two':
            out['otherpair']=assess(model,mem,ct,c,ds['otherpair'],tok)
            out['replay']=assess(model,mem,ct,c,ds['one'],tok)
    return logs,checks,out

@app.function(image=image,**dict(m.opts,max_containers=10,timeout=2400))
def run(c):
    check(c)
    start=time.monotonic()
    src=Path('/challenge168.json')
    assert digest(src)==c['data']
    ds=json.loads(src.read_text())
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    tok=s.old.Tokenizer.from_file('/q3tok.json')
    model=u.load_model().eval().requires_grad_(False)
    logs=[];checks={}
    if c['steps']:
        logs,checks,out=fit(model,c,ds,p,tok,s.base.artifacts.commit)
    else:
        mem,ct=b.restore(model,c['parent']) if c['path']!='full' else (None,None)
        out=diagnose(model,mem,ct,c,ds,tok)
    obj=dict(contract=c,seconds=time.monotonic()-start,logs=logs,checks=checks,answers=out)
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
