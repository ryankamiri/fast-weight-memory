"""Intervene on contributions before the single fast-weight update and probe frozen outputs."""
from scripts import modal_scale199 as base
from jaxtyping import Float
from scripts.modal_scale199 import first,prev,a,s,h,m,torch,json,time,digest,Path,modal,F,Adapter,forward
from scripts.modal_identity196 import w,patch
NAME='taal-200-order-diagnostic'
ROOT=a.ROOT.parent/NAME
T=w.T.parent/'200_order'
app=modal.App(NAME,include_source=False)
image=first.image.add_local_file(T/'data.json','/data200.json')
cuts={'drop-first':(48,57),'drop-second':(304,313),'drop-filler':(260,269),'drop-tail':(313,512),'drop-second-tail':(304,512)}

def check(c):
    base.check(c['parent'])
    assert c['source']==digest(__file__) and c['app']==NAME and c['name']=='fixed-order-interventions'
    assert c['parent']['arm']=='fixed' and len(c['pilot'])==64

def setup(model,c,ck,pilot):
    ref=c['parent']['parent']['ref']
    mem,r=first.setup(model,ref,ck)
    assert digest(pilot)==c['pilot']
    state=torch.load(pilot,map_location='cpu',weights_only=True)
    assert state['contract']==c['parent']
    adapter=Adapter(mem[0].copy_path.vocab,mem[0].w,'address')
    adapter.load_state_dict(state['adapter'])
    return mem,r,adapter,state

def ridge(x,y,z):
    center=x.mean(0)
    x=F.normalize(x-center,dim=1)
    z=F.normalize(z-center,dim=1)
    return (z@x.T@torch.linalg.solve(x@x.T+.01*torch.eye(len(x),device=x.device),y)).argmax(-1)

def probe(ds,features):
    def ids(rows):
        return [tuple(sorted(t['key'] for t in b['rows'])) for b in rows]
    def values(rows):
        return [[t['y'][0] for t in b['rows']] for b in rows]
    fit,test=ds['fit'],ds['test']
    dev=features['fit'][0].device
    labels=torch.tensor(values(fit),device=dev)
    vocab,idx=labels.unique(return_inverse=True)
    onehot=F.one_hot(idx,len(vocab)).float()
    results={key:torch.zeros(len(test),2,dtype=torch.long,device=dev) for key in ['weight','read']}
    for pair in set(ids(test)):
        tr=[i for i,k in enumerate(ids(fit)) if k!=pair]
        te=[i for i,k in enumerate(ids(test)) if k==pair]
        assert len(tr) and (onehot[tr].sum((0,1))>0).all()
        for j in (0,1):
            results['weight'][te,j]=vocab[ridge(features['fit'][0][tr],onehot[tr,j],features['test'][0][te])]
        results['read'][te]=vocab[ridge(features['fit'][1][tr].flatten(0,1),onehot[tr].flatten(0,1),features['test'][1][te].flatten(0,1))].view(-1,2)
    return {k:v.tolist() for k,v in results.items()}

@torch.no_grad()
def work(model,c,ds,ck,pilot):
    mem,r,adapter,state=setup(model,c,ck,pilot)
    head=state['head'].to(model.device)
    vocab=mem[0].copy_path.vocab
    adapter.eval()
    features={}
    preds={k:[] for k in ['normal',*cuts]}
    update=a.update
    write=w.write
    for phase in ['fit','test']:
        rows=ds[phase]
        states,reads=[],[]
        for i in range(0,len(rows),4):
            bs=rows[i:i+4]
            variations={k:[] for k in cuts} if phase=='test' else {}
            cache=[]
            def capture(*args):
                x=write(*args)
                cache.append(x)
                return x
            def mask(
                weights: tuple[Float[torch.Tensor, "*batch H d_in d_out"], ...],
                mu: tuple[Float[torch.Tensor, "B H d_in d_out"], ...] | tuple[float, ...],
                k: Float[torch.Tensor, "B H C d_m"],
                v: Float[torch.Tensor, "B H C d_m"],
                eta: Float[torch.Tensor, "B H C 1"],
                beta: Float[torch.Tensor, "B H 1 1"],
                loss,
            ):
                for key,layers in variations.items():
                    lo,hi=cuts[key]
                    rate=eta.clone()
                    rate[:,:,lo:hi]=0
                    new=update(weights,mu,k,v,rate,beta,loss)[0]
                    layers.append(tuple(t.repeat_interleave(2,0) for t in new))
                return update(weights,mu,k,v,eta,beta,loss)
            with patch.object(a,'update',mask),patch.object(w,'write',capture):
                rep,z,y=forward(model,mem,r,adapter,bs,True)
            st=cache[0]
            gen=torch.Generator().manual_seed(200)
            pieces=[]
            for layer in st[0]:
                for v in layer:
                    t=v[::2].flatten(1)
                    pieces.append(t[:,torch.randint(t.shape[1],(256,),generator=gen)])
            states.append(torch.cat(pieces,1))
            reads.append(rep[:,0].reshape(len(bs),2,-1))
            if phase=='test':
                def score(x):
                    return (F.normalize(F.linear(x[:,0],head),dim=-1)@vocab.T).argmax(-1).view(-1,2).tolist()
                preds['normal'].extend(score(rep))
                for key,layers in variations.items():
                    assert len(layers)==len(mem)
                    with patch.object(w,'write',return_value=(layers,*st[1:])):
                        alt=forward(model,mem,r,adapter,bs,True)[0]
                    preds[key].extend(score(alt))
            if i%128==0:print(phase,i,flush=True)
        features[phase]=(torch.cat(states),torch.cat(reads))
    preds.update(probe(ds,features))
    assert digest(ck)==c['parent']['parent']['ref']['sha'] and digest(pilot)==c['pilot']
    return dict(contract=c,preds=preds)

@app.function(image=image,**dict(m.opts,max_containers=1,timeout=900))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    assert digest('/data200.json')==c['data']
    ds=json.loads(Path('/data200.json').read_bytes())
    ref=c['parent']['parent']['ref']
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    obj=work(a.b.load(ref['origin']['origin']['recipe']),c,ds,prev.ROOT/ref['origin']['name']/'step576.pt',base.ROOT/c['parent']['name']/'step1664.pt')
    obj['seconds']=time.monotonic()-start
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
