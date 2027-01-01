"""Frozen read-vector, embedding and key intervention diagnostics."""
from scripts import modal_decoder191 as dec
from scripts.modal_decoder191 import prev,w,a,s,h,m,e,cap,torch,json,time,digest,Path,modal
NAME='taal-192-held-identity'
ROOT=a.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)

def check(c):
    dec.check(c['parent'])
    assert c['app']==NAME and c['source']==digest(__file__) and c['name']=='frozen-holdout-identity'
    assert len(c['decoder_sha'])==64 and c['neutral']>0

@torch.no_grad()
def panel(model,mem,r,weights,rows,held,neutral,save):
    out=[]
    vocab=mem[0].copy_path.vocab
    for j in range(0,len(rows),4):
        batch=rows[j:j+4]
        masked=[]
        for b in batch:
            x=b['ctx'].copy()
            for t in b['rows']:x[t['pos']]=neutral
            masked.append(dict(b,ctx=x))
        mask=w.write(model,mem,r,masked)[1]
        st,refs,q,y,n=w.write(model,mem,r,batch)
        assert n==2
        target=y[:,0]
        rival=target.view(-1,2).flip(1).flatten()
        assert (rival!=target).all()
        data=[dict(target=t,other=u) for t,u in zip(target.tolist(),rival.tolist())]
        for key,records in [('natural',refs),('oracle',refs),('masked',mask),('wrong',[(k.flip(2),v) for k,v in mask])]:
            z,aux,_,rep=w.predict(model,mem,r,(st,records,q,y,n),prior=q[:,:0],oracle=key!='natural')
            native=(z-aux)[:,0]
            sims=dec.project(weights,rep[:,0])@vocab.T
            logits=native[None]+32*sims
            def at(x,t):
                return x.gather(-1,t[None,:,None].expand(len(weights),-1,1)).squeeze(-1)
            ranks=1+(logits>at(logits,target)[:,:,None]).sum(-1)
            stats=torch.stack([logits.argmax(-1).float(),ranks.float(),at(sims,target),at(sims,rival),at(logits,target)-at(logits,rival),logits[:,:,held].argmax(-1).float()],-1).transpose(0,1).tolist()
            for i,t in enumerate(data):
                t[key]=stats[i]
                if save and key in ('natural','masked'):t[key+'_read']=rep[i,0].tolist()
        out.extend(data)
    return out

def work(model,c,ds,ck,file):
    base=c['parent']['origin']
    parent=base['origin']
    r=parent['recipe']
    mem,opt,_=e.init(model,parent)
    cap.widen(mem,opt)
    w.add(model,mem,opt,parent)
    assert digest(ck)==c['parent']['sha'] and digest(file)==c['decoder_sha']
    logs=h.restore(ck,base,mem,opt)[0]
    assert len(logs)==c['parent']['step']
    audit=prev.audit(opt,len(logs))
    bundle=torch.load(file,map_location='cpu',weights_only=True)
    assert bundle['contract']==c['parent']
    mem.eval().requires_grad_(False)
    model.eval().requires_grad_(False)
    params=list(mem.parameters())+list(model.parameters())
    versions=[t._version for t in params]
    weights=torch.cat([mem[0].decode182.weight.detach()[None],bundle['weights'].to(model.device)])
    print('verified frozen',audit,weights.shape,flush=True)
    tests={}
    for name in ['held','mixed','recombined']:
        tests[name]=panel(model,mem,r,weights,ds['tests'][name],ds['held'],c['neutral'],name=='held')
        print(name,len(tests[name]),flush=True)
    assert versions==[t._version for t in params] and audit==prev.audit(opt,len(logs))
    return dict(contract=c,audit=audit,tests=tests)

@app.function(image=dec.image,**dict(m.opts,max_containers=1,timeout=450))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    assert digest('/data191.json')==c['parent']['data']
    ds=json.loads(Path('/data191.json').read_bytes())
    ck=prev.ROOT/c['parent']['origin']['name']/'step576.pt'
    file=dec.ROOT/c['parent']['name']/'decoders.pt'
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    o=work(a.b.load(c['parent']['origin']['origin']['recipe']),c,ds,ck,file)
    o['seconds']=time.monotonic()-start
    (p/'result.json').write_text(json.dumps(o,allow_nan=False))
    s.base.artifacts.commit()
    return o
