"""Matched reversal training and an explicit penalty on normalized vocabulary read vectors."""
from scripts import modal_order200 as diag
from jaxtyping import Float
from scripts.modal_order200 import base,first,prev,a,s,h,m,torch,json,time,digest,Path,modal,F,forward
NAME='taal-201-order-invariance'
ROOT=a.ROOT.parent/NAME
T=diag.T.parent/'201_invariance'
app=modal.App(NAME,include_source=False)
image=first.image.add_local_file(T/'data.json','/data201.json')
arms=['reversal','symmetric','later-teacher']

def check(c):
    base.check(c['parent'])
    assert c['source']==digest(__file__) and c['app']==NAME and c['name']=='order-'+c['arm']
    assert c['arm'] in arms and c['parent']['arm']=='fixed' and len(c['pilot'])==64
    assert c['steps']==192 and c['weight']==2.

def work(model,c,ds,ck,pilot,p,commit):
    mem,r,adapter,state=diag.setup(model,c,ck,pilot)
    head=torch.nn.Parameter(state['head'].to(model.device).clone())
    opt=torch.optim.AdamW([head])
    opt.add_param_group(dict(params=list(adapter.parameters())))
    opt.load_state_dict(state['opt'])
    offset=int(opt.state[head]['step'])
    assert opt.state[head]['exp_avg'].norm()>0 and len(ds['stream'])==c['steps']
    print('resume',c['arm'],offset,flush=True)
    tests=ds['tests']
    milestones={}
    if c['arm']=='reversal':
        milestones['0']=base.score(model,mem,r,adapter,head,{k:tests[k] for k in ('solo','held','mixed','dev','original','three','names')})
    vocab=mem[0].copy_path.vocab
    logs=[]
    for i,batch in enumerate(ds['stream'],1):
        opt.zero_grad(set_to_none=True)
        x,z,y=forward(model,mem,r,adapter,batch)
        rep=F.normalize(F.linear(x,head),dim=-1)
        aux=32*(rep@vocab.T)
        nll: Float[torch.Tensor, ""] = F.cross_entropy((z+aux).flatten(0,1),y.flatten())
        ce: Float[torch.Tensor, ""] = F.cross_entropy(aux[:,0],y[:,0])
        err=rep[:,0]-vocab[y[:,0]]
        edits=2*err.view(2,2,2,-1).diff(dim=1).square().sum(-1).mean()
        assert torch.equal(y[:4],y[4:].view(2,2,2).flip(1).flatten(0,1))
        early=rep[::2,0]
        late=rep[1::2,0].roll(2,0)
        assert torch.equal(y[::2],y[1::2].roll(2,0))
        if c['arm']=='later-teacher':late=late.detach()
        penalty=(early-late).square().sum(-1).mean()
        loss=nll+.2*ce+edits
        if c['arm']!='reversal':loss=loss+c['weight']*penalty
        loss.backward()
        norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
            [head, *adapter.parameters()], 1.0, error_if_nonfinite=True
        )
        opt.step()
        logs.append([float(v.detach()) for v in (loss,nll,ce,edits,penalty,norm)])
        if i==1 or i%48==0:print('update',c['arm'],i,logs[-1],flush=True)
    assert int(opt.state[head]['step'])==offset+c['steps'] and not torch.equal(head.detach().cpu(),state['head'])
    dest=p/('step'+str(offset+c['steps'])+'.pt')
    torch.save(dict(contract=c,adapter=adapter.state_dict(),head=head.detach(),stop=head.detach(),opt=opt.state_dict(),logs=logs),dest)
    copy=torch.load(dest,map_location='cpu',weights_only=True)
    assert torch.equal(copy['head'],head.detach().cpu()) and copy['logs']==logs
    commit()
    milestones[str(c['steps'])]=base.score(model,mem,r,adapter,head,tests)
    assert digest(ck)==c['parent']['parent']['ref']['sha'] and digest(pilot)==c['pilot']
    return dict(contract=c,offset=offset,logs=logs,milestones=milestones,checkpoint=digest(dest))

@app.function(image=image,**dict(m.opts,max_containers=3,timeout=1100))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    assert digest('/data201.json')==c['data']
    ds=json.loads(Path('/data201.json').read_bytes())
    ref=c['parent']['parent']['ref']
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    obj=work(a.b.load(ref['origin']['origin']['recipe']),c,ds,prev.ROOT/ref['origin']['name']/'step576.pt',base.ROOT/c['parent']['name']/'step1664.pt',p,s.base.artifacts.commit)
    obj['seconds']=time.monotonic()-start
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
