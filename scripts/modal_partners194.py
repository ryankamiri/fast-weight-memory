"""Resume the 2048-word decoder with fixed memory. Match exposure by word, name and position."""
from scripts import modal_scale193 as old
from scripts import modal_decoder191 as dec
from jaxtyping import Float, Int
from scripts.modal_decoder191 import prev,w,a,s,h,m,e,cap,torch,json,time,digest,Path,modal,F
NAME='taal-194-partner-control'
ROOT=a.ROOT.parent/NAME
T=w.T.parent/'194_partners'
app=modal.App(NAME,include_source=False)
image=prev.parent.image.add_local_file(T/'data.json','/data194.json')

def check(c):
    old.check(c['decoder'])
    assert c['decoder']['size']==2048 and c['decoder']['origin']==c['origin']
    assert c['sha']==c['decoder']['sha'] and c['source']==digest(__file__)
    assert c['step']==576 and c['size']==2048 and c['lr']==.0005 and c['steps']==512
    assert c['app']==NAME and c['arm'] in ('fresh','replay') and c['name']==c['arm']+'-2048-to1024'
    assert len(c['pilot'])==64

def train_decoder(model,mem,r,c,rows,vocab,state):
    mem.requires_grad_(False)
    versions=[v._version for v in mem.parameters()]
    initial=state['weight'].to(model.device)
    assert initial.shape==mem[0].decode182.weight.shape
    param=torch.nn.Parameter(initial.clone())
    opt=torch.optim.AdamW([param],lr=c['lr'],weight_decay=.01)
    opt.load_state_dict(state['opt'])
    st=opt.state[param]
    assert int(st['step'])==c['steps'] and st['exp_avg'].norm()>0 and st['exp_avg_sq'].norm()>0
    assert opt.param_groups[0]['lr']==c['lr']
    print('resumed AdamW',c['name'],int(st['step']),float(st['exp_avg'].norm()),flush=True)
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
    for _ in range(4):torch.randperm(len(rows),generator=generator)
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

def work(model,c,ds,ck,p,commit,pilot):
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
    assert digest(pilot)==c['pilot']
    state=torch.load(pilot,map_location='cpu',weights_only=True)
    assert state['contract']==c['decoder'] and state['mem'] is None
    rows=ds['fit'][c['arm']]
    head,newopt,logs=train_decoder(model,mem,r,c,rows,vocab,state)
    assert len(logs)==c['steps'] and int(newopt.state[newopt.param_groups[0]['params'][0]]['step'])==2*c['steps']
    dest=p/'pilot.pt'
    torch.save(dict(contract=c,weight=head,mem=None,opt=newopt.state_dict(),logs=logs),dest)
    saved=torch.load(dest,map_location='cpu',weights_only=True)
    assert saved['contract']==c and torch.equal(saved['weight'],head.cpu()) and saved['logs']==logs
    del saved,newopt
    commit()
    results={}
    heads=torch.stack([state['weight'].to(model.device),head])
    for k,data in dict(replay_sample=ds['fit']['replay'][:72],fresh_sample=ds['fit']['fresh'][:72],**ds['tests']).items():
        results[k]=dec.measure(heads,dec.features(model,mem,r,data,True),vocab)
        print('evaluated',c['name'],k,len(results[k]),flush=True)
    assert versions==[v._version for v in model.parameters()] and digest(ck)==c['sha']
    assert digest(pilot)==c["pilot"]
    return dict(contract=c,logs=logs,results=results,checkpoint=digest(dest))

@app.function(image=image,**dict(m.opts,max_containers=2,timeout=600))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    assert digest('/data194.json')==c['data']
    ds=json.loads(Path('/data194.json').read_bytes())
    ck=prev.ROOT/c['origin']['name']/'step576.pt'
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    o=work(a.b.load(c['origin']['origin']['recipe']),c,ds,ck,p,s.base.artifacts.commit,old.ROOT/c["decoder"]["name"]/"pilot.pt")
    o['seconds']=time.monotonic()-start
    (p/'result.json').write_text(json.dumps(o,allow_nan=False))
    s.base.artifacts.commit()
    return o
