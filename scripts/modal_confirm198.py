"""Decompose native and direct ranking at a fixed state under matched position changes."""
from scripts import modal_curriculum197 as curr
from jaxtyping import Int
from scripts.modal_identity196 import first,prev,w,a,s,h,m,torch,json,time,digest,Path,modal,F,Adapter,forward
NAME='taal-198-position-decomposition'
ROOT=a.ROOT.parent/NAME
T=w.T.parent/'198_confirm'
app=modal.App(NAME,include_source=False)
image=first.image.add_local_file(T/'data.json','/data198.json')

def check(c):
    curr.check(c['parent'])
    assert c['source']==digest(__file__) and c['app']==NAME and c['arm']==c['parent']['arm']
    assert c['arm'] in ['mixed','diverse'] and c['name']=='confirm-'+c['arm']
    assert len(c['pilot'])==64 and c['parent']['arch']=='address'

@torch.no_grad()
def evaluate(model,mem,r,adapter,head,stop,tests):
    vocab=mem[0].copy_path.vocab
    results={}
    for k,rows in tests.items():
        out=[]
        for i in range(0,len(rows),4):
            bs=rows[i:i+4]
            rep,base,y=forward(model,mem,r,adapter,bs,True)
            aux=32*(F.normalize(F.linear(rep[:,0],head),dim=-1)@vocab.T)
            native=base[:,0]
            total=native+aux
            eos=(base[:,1]+32*(F.normalize(F.linear(rep[:,1],stop),dim=-1)@vocab.T)).argmax(-1)
            gold=y[:,0,None]
            pred=total.argmax(-1,keepdim=True)
            def rank(z):return 1+(z>z.gather(1,gold)).sum(-1)
            def gap(z):return (z.gather(1,pred)-z.gather(1,gold)).squeeze(1)
            q: Int[torch.Tensor, "R S_query"] = h.tensor(model,[t['q'] for b in bs for t in b['rows']])
            null=w.old.native(model,mem,r,(None,None,None),q,q[:,:0],1)[:,0]
            out.extend(torch.stack([pred[:,0],torch.where(pred[:,0]==gold[:,0],eos,-1),rank(total),rank(native),rank(aux),gap(native),gap(aux),null.argmax(-1),native.argmax(-1),aux.argmax(-1)],1).tolist())
        results[k]=out
        print('scored',k,len(out),flush=True)
    return results

def work(model,c,ds,ck,pilot):
    ref=c['parent']['ref']
    mem,r=first.setup(model,ref,ck)
    assert digest(pilot)==c['pilot']
    state=torch.load(pilot,map_location='cpu',weights_only=True)
    assert state['contract']==c['parent']
    adapter=Adapter(mem[0].copy_path.vocab,mem[0].w,'address')
    adapter.load_state_dict(state['adapter'])
    results=evaluate(model,mem,r,adapter,state['head'].to(model.device),state['stop'].to(model.device),ds['tests'])
    assert digest(ck)==ref['sha'] and digest(pilot)==c['pilot']
    return dict(contract=c,results=results)

@app.function(image=image,**dict(m.opts,max_containers=2,timeout=600))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    assert digest('/data198.json')==c['data']
    ds=json.loads(Path('/data198.json').read_bytes())
    ref=c['parent']['ref']
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    obj=work(a.b.load(ref['origin']['origin']['recipe']),c,ds,prev.ROOT/ref['origin']['name']/'step576.pt',curr.ROOT/c['parent']['name']/'pilot.pt')
    obj['seconds']=time.monotonic()-start
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
