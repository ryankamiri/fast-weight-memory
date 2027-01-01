"""Matched resumes and causal tests on tiny associative retrieval checkpoints."""
from scripts import modal_micro187 as w
from jaxtyping import Int
from scripts.modal_micro187 import a,s,h,m,e,cap,torch,patch,random,json,time,digest,Path,modal
NAME=w.NAME
app=modal.App(NAME,include_source=False)

def check(c):
    p=c['parent']
    w.check(p)
    assert c['source']==digest(__file__) and c['name']==p['name']+'-extend'
    assert c['end']<=384 and c['start']<=c['end'] and len(c['sha'])==64
    assert c['app']==NAME

@torch.no_grad()
def interventions(model,mem,r,batch):
    state=w.write(model,mem,r,batch)
    st,refs,q,y,n=state
    def read(state):
        return w.predict(model,mem,r,state,prior=q[:,:0])[0][:,0].argmax(1).tolist()
    out={'gold':y[:,0].tolist(),'intact':read(state)}
    # Rotate the whole input to move fact positions by 32 tokens in identical text.
    shifted=[dict(b,ctx=b['ctx'][-32:]+b['ctx'][:-32],rows=[dict(t,pos=t['pos']+32) for t in b['rows']]) for b in batch]
    out['shifted']=read(w.write(model,mem,r,shifted))
    # The key at the value token can itself encode the answer. Control for this.
    def oracle(refs):
        return w.predict(model,mem,r,(st,refs,q,y,n),prior=q[:,:0],oracle=True)[0][:,0].argmax(1).tolist()
    out['oracle']=oracle(refs)
    for offset,tag in [(0,'swap_value'),(-2,'swap_name')]:
        swapped=[]
        for b in batch:
            ctx=b['ctx'].copy()
            i,j=[t['pos']+offset for t in b['rows']]
            assert ctx[i]!=ctx[j]
            ctx[i],ctx[j]=ctx[j],ctx[i]
            swapped.append(dict(b,ctx=ctx))
        other=w.write(model,mem,r,swapped)
        out[tag]=oracle(other[1])
        if offset==0:
            out['swapped_state']=read((other[0],refs,q,y,n))
    x: Int[torch.Tensor, "B T"] = h.tensor(model,[b['ctx'] for b in batch])
    if r['banks']==2:
        pos: Int[torch.Tensor, "B N"] = h.tensor(model,[[t['pos'] for t in b['rows']] for b in batch])
        out['write_gate']=s.bank.mix(mem,model.model.embed_tokens(x),True)[:,0,:,0].gather(1,pos).flatten().tolist()
        flipped=[tuple(t.flip(1) for t in layer) for layer in st]
        out['flip']=read((flipped,refs,q,y,n))
    # Replay the same text as four actual writes. Snapshot after every update.
    snapshots=[]
    layer=s.bank.layer
    def trace(*args,**kwargs):
        result=layer(*args,**kwargs)
        snapshots.append(result[1][0])
        return result
    def step(weights,mu,k,v,eta,beta):
        if 'H' in r['mode']:
            eta=eta*((k*mem[0].heads187[None,:,None]).sum(-1,keepdim=True)*5).softmax(1)*k.size(1)
        return a.update(weights,mu,k,v,eta,beta,'dot')
    with patch.object(s.bank,'layer',trace),patch.object(s.bank.m,'step',step):
        a.encode(model,mem,dict(r,chunk=128),x)
    assert len(snapshots)==len(mem)*4
    for i in range(4):
        weights=[tuple(t.repeat_interleave(n,0) for t in l) for l in snapshots[i*len(mem):(i+1)*len(mem)]]
        out['after'+str(i+1)]=read((weights,refs,q,y,n))
    return out

def resume(model,c,data,ck,p,commit):
    parent=c['parent']
    r=parent['recipe']
    mem,opt,_=e.init(model,parent)
    if r['wide']:cap.widen(mem,opt)
    w.add(model,mem,opt,parent)
    assert digest(ck)==c['sha']
    logs=h.restore(ck,parent,mem,opt)[0]
    assert len(logs)==c['start']
    rng=random.Random(17201)
    queue=[]
    scores=[]
    for i in range(1,c['end']+1):
        if not queue:
            queue=data.copy()
            rng.shuffle(queue)
        batch=[queue.pop(),queue.pop()]
        if i<=c['start']:continue
        logs.append(w.train(model,mem,opt,r,batch,i))
        if i%64==0 and i<c['end']:
            hits=sum(t['exact'] for t in w.evaluate(model,mem,r,data))
            scores.append([i,hits])
            if hits==sum(len(b['rows']) for b in data):break
    sha=h.save(p,c,mem,opt,logs,{})
    dest=p/f'step{len(logs)}.pt'
    assert digest(dest)==sha and h.restore(dest,c,mem,opt)[0]==logs
    commit()
    results=w.evaluate(model,mem,r,data,True)
    extra=[interventions(model,mem,r,data[j:j+4]) for j in range(0,min(24,len(data)),4)]
    assert sum((t['intact'] for t in extra),[])==[t['pred'] for t in results if t['p']<24]
    return dict(contract=c,answers=results,extra=extra,logs=logs,checks={str(len(logs)):sha},gates=scores,state=sum(t.numel() for l in mem for t in l.initial)*r['banks'])

@app.function(image=w.image,**dict(m.opts,max_containers=4,timeout=450))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    p=w.ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    assert digest('/micro187.json')==c['parent']['data']
    data=json.loads(Path('/micro187.json').read_bytes())[c['parent']['stage']]
    ck=w.ROOT/c['parent']['name']/f"step{c['start']}.pt"
    o=resume(a.b.load(c['parent']['recipe']),c,data,ck,p,s.base.artifacts.commit)
    o['seconds']=time.monotonic()-start
    (p/'result.json').write_text(json.dumps(o,allow_nan=False))
    s.base.artifacts.commit()
    return o
