"""Matched vocabulary-size decoder pilots plus direct neural alignment from a separate copy."""
from scripts import modal_decoder191 as dec
from jaxtyping import Float, Int
from scripts.modal_decoder191 import prev,w,a,s,h,m,e,cap,torch,json,time,digest,Path,modal,F
NAME='taal-193-vocabulary-alignment'
ROOT=a.ROOT.parent/NAME
T=w.T.parent/'193_scale'
app=modal.App(NAME,include_source=False)
image=prev.parent.image.add_local_file(T/'data.json','/data193.json')

def check(c):
    prev.check(c['origin'])
    assert c['source']==digest(__file__) and c['app']==NAME
    assert c['step']==576 and c['size'] in (128,512,2048)
    assert c['name']==('aligned' if c['aligned'] else 'decoder')+'-'+str(c['size'])+'-from576'
    if c['aligned']:assert c['size']==128 and c['steps']==256
    else:assert c['steps']==512
    assert c['lr']==.0005 and len(c['sha'])==64

def train_decoder(model,mem,r,c,rows,vocab):
    mem.requires_grad_(False)
    versions=[v._version for v in mem.parameters()]
    initial=mem[0].decode182.weight.detach()
    param=torch.nn.Parameter(initial.clone())
    opt=torch.optim.AdamW([param],lr=c['lr'],weight_decay=.01)
    # Preallocate to avoid a second copy of the full vocabulary logits.
    count=2*len(rows)
    base=torch.empty(count,2,len(vocab),device=model.device)
    x=torch.empty(count,2,initial.size(1),device=model.device)
    y: Int[torch.Tensor, "count 2"] = torch.empty(count,2,dtype=torch.long,device=model.device)
    j=0
    for rep,native,labels in dec.features(model,mem,r,rows,True):
        end=j+len(rep)
        x[j:end]=rep
        base[j:end]=native
        y[j:end]=labels
        j=end
        if j%1024==0:print('cached',c['name'],j,flush=True)
    assert j==count and len(y[:,0].unique())==c['size']
    generator=torch.Generator().manual_seed(17201)
    logs=[]
    for epoch in range(4):
        for b in torch.randperm(len(rows),generator=generator).split(16):
            ix=torch.stack([b*2,b*2+1],1).flatten().to(model.device)
            target=y[ix]
            aux=32*(F.normalize(F.linear(x[ix],param),dim=-1)@vocab.T)
            z=base[ix]+aux
            nll=F.cross_entropy(z.flatten(0,1),target.flatten(),reduction='none').view_as(target)
            loss=nll.mean()+.2*F.cross_entropy(aux[:,0],target[:,0])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
                [param], 1.0, error_if_nonfinite=True
            )
            opt.step()
            logs.append([float(loss.detach()),float(nll[:,0].detach().mean()),float(norm)])
            if len(logs)==1 or len(logs)%128==0:print('step',c['name'],len(logs),logs[-1],float((param.detach()-initial).norm()),flush=True)
    assert versions==[v._version for v in mem.parameters()] and not torch.equal(initial,param)
    return param.detach(),opt,logs

def train_aligned(model,mem,r,c,rows,vocab):
    # The identity head forces the layer-averaged gated read into the Qwen embedding basis.
    head=mem[0].decode182
    assert head.weight.size(0)==head.weight.size(1)
    with torch.no_grad():head.weight.copy_(torch.eye(head.weight.size(0),device=model.device))
    head.requires_grad_(False)
    mem[0].head167.requires_grad_(False)
    if hasattr(mem[0],'bias167'):mem[0].bias167.requires_grad_(False)
    params=[v for v in mem.parameters() if v.requires_grad]
    opt=torch.optim.AdamW(params,lr=c['lr'],betas=(.9,.95),weight_decay=.01)
    logs=[]
    for i in range(1,c['steps']+1):
        opt.zero_grad(set_to_none=True)
        state=w.write(model,mem,r,rows[2*i-2:2*i])
        y=state[3]
        z,_,_,rep=w.predict(model,mem,r,state)
        nll=F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='none').view_as(y)
        reconstruction=(F.normalize(rep[:,0],dim=-1)-vocab[y[:,0]]).square().sum(-1).mean()
        loss=nll.mean()+reconstruction
        loss.backward()
        norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        watch=mem[-1].initial[0]
        before=watch.detach().clone()
        opt.step()
        delta=float((watch.detach()-before).abs().max())
        logs.append([float(loss.detach()),float(nll[:,0].detach().mean()),float(norm),float(reconstruction.detach()),delta])
        if i==1 or i%64==0:print('step',c['name'],i,logs[-1],flush=True)
    assert any(t[-1]>0 for t in logs)
    return head.weight.detach(),opt,logs

def work(model,c,ds,ck,p,commit):
    base=c['origin']
    parent=base['origin']
    r=parent['recipe']
    model.eval().requires_grad_(False)
    versions=[v._version for v in model.parameters()]
    mem,opt,_=e.init(model,parent)
    cap.widen(mem,opt)
    w.add(model,mem,opt,parent)
    assert digest(ck)==c['sha']
    history=h.restore(ck,base,mem,opt)[0]
    assert len(history)==c['step']
    print('source verified',c['name'],prev.audit(opt,c['step']),flush=True)
    del opt
    mem.eval()
    vocab=mem[0].copy_path.vocab.detach()
    rows=ds['fit'][str(c['size'])]
    if c['aligned']:rows=rows[:c['steps']*2]
    assert len({t['y'][0] for b in rows for t in b['rows']})==c['size']
    train=train_aligned if c['aligned'] else train_decoder
    head,newopt,logs=train(model,mem,r,c,rows,vocab)
    assert len(logs)==c['steps'] and any(int(t['step'])==c['steps'] for t in newopt.state.values())
    dest=p/'pilot.pt'
    torch.save(dict(contract=c,weight=head,mem=mem.state_dict() if c['aligned'] else None,opt=newopt.state_dict(),logs=logs),dest)
    saved=torch.load(dest,map_location='cpu',weights_only=True)
    assert saved['contract']==c and torch.equal(saved['weight'],head.cpu()) and saved['logs']==logs
    del saved,newopt
    commit()
    results={}
    for k,data in dict(fit_sample=rows[:72],**ds['tests']).items():
        results[k]=dec.measure(head[None],dec.features(model,mem,r,data,True),vocab)
        print('evaluated',c['name'],k,len(results[k]),flush=True)
    assert versions==[v._version for v in model.parameters()] and digest(ck)==c['sha']
    return dict(contract=c,logs=logs,results=results,checkpoint=digest(dest))

@app.function(image=image,**dict(m.opts,max_containers=4,timeout=900))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    assert digest('/data193.json')==c['data']
    ds=json.loads(Path('/data193.json').read_bytes())
    ck=prev.ROOT/c['origin']['name']/'step576.pt'
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    o=work(a.b.load(c['origin']['origin']['recipe']),c,ds,ck,p,s.base.artifacts.commit)
    o['seconds']=time.monotonic()-start
    (p/'result.json').write_text(json.dumps(o,allow_nan=False))
    s.base.artifacts.commit()
    return o
