"""Trace vanilla MoNe on one balanced binary intervention."""
from scripts import modal_mone139 as s
from jaxtyping import Float
from scripts.modal_mone139 import base,volumes,source,m,F,torch,modal,json,time,Path,np,math
DIR=s.DIR.parent/'140_mone_binary'
NAME='taal-mone140-binary'
app=modal.App(NAME,include_source=False)
image=source.add_local_file(DIR/'panels.npz','/binary.npz')
LIMIT=980
def config(tag):
    arm,prec,seed=tag.split('-')
    assert arm in ('fixed','late','varied','lower','short','long') and prec in ('fp32','bf16') and seed in ('617','717')
    c=s.config('A')
    c.update(name=tag,arm=arm,seed=int(seed),bf=prec=='bf16',domain=arm if arm in ('late','varied') else 'fixed',
             updates=512 if arm=='long' else 256,batch=2,micro=2,warmup=16,data='805e88b46b4980029c8fe6427eb75777314c2d8ff4ee60d639026f8a184d70c9')
    if arm=='lower':c.update(lr=.0001,lr_proj=.000005)
    if arm=='short':c.update(segment=64)
    c['sources'].append(base.digest(Path(__file__)))
    return c

def summaries(z,b):
    assert z.isfinite().all()
    y=b[:,-1]
    hit=z.argmax(1)==y
    v=z.gather(1,torch.stack((y,y.reshape(-1,2).flip(1).flatten()),1))
    return dict(pred=z.argmax(1).tolist(),target=y.tolist(),margin=(v[:,0]-v[:,1]).tolist(),
        rank=((z>v[:,:1]).sum(1)+1).tolist(),nll=F.cross_entropy(z,y,reduction='none').tolist(),
        hits=hit.sum().item(),both=hit.view(-1,2).all(1).sum().item())

def cast(model,c):
    return torch.autocast(model.device.type,dtype=torch.bfloat16,enabled=c['bf'])

@torch.no_grad()
def trace(model,mem,b,c):
    n=c['segment']
    assert b.size(0)==2 and torch.equal(b[0,2*n:-1],b[1,2*n:-1])
    layers=[{} for l in mem]
    def hook(i):
        def fn(layer,args,out):
            if args[-1]:return
            h=out[0].float()
            layers[i]['read']=((h[0]-h[1]).norm()/(h[0].norm()+1e-20)).item()
            x,raw,rope,state,dim,_=args
            with torch.autocast(x.device.type,enabled=False):
                q=layer.address(raw[0].float()+layer.lora[0](x.float()),0)
                r=m.read(q[:1].expand_as(q),state[0])
                layers[i]['same_query']=((r[0]-r[1]).norm()/(r[0].norm()+1e-20)).item()
        return fn
    states=[(l.initial.unbind(),(0.,0.,0.)) for l in mem]
    with cast(model,c):
        for j,ids in enumerate(b[:,:2*n].split(n,1)):
            old=states
            states=m.segment(model,mem,ids,states,True)
            for i,((w,mu),l) in enumerate(zip(states,mem)):
                weight=torch.stack(w,1)
                prev=torch.stack(old[i][0],1 if j else 0)
                layers[i]['update'+str(j)]=((weight-prev).flatten(1).norm(dim=1).mean()/l.initial.norm()).item()
                layers[i]['difference'+str(j)]=((weight[0]-weight[1]).norm()/l.initial.norm()).item()
        handles=[l.register_forward_hook(hook(i)) for i,l in enumerate(mem)]
        try:z=m.segment(model,mem,b[:,2*n:-1],states)[:,0]
        finally:
            for h in handles:h.remove()
        off=s.forward(model,mem,b,c,True)
        rev=[(tuple(u.flip(0) for u in w),None) for w,_ in states]
        flip=m.segment(model,mem,b[:,2*n:-1],rev)[:,0]
    return dict(layers=layers,active=summaries(z,b),off=summaries(off,b),flip=summaries(flip,b),
                max_shift=(z[0]-z[1]).abs().max().item(),swap_error=(flip-z.flip(0)).abs().max().item())

def update(model,mem,opt,b,c,i):
    opt.zero_grad(set_to_none=True)
    h=c['warmup']
    for g in opt.param_groups:
        g['lr']=g['peak']*i/h if i<=h else 1e-5+(g['peak']-1e-5)*.5*(1+math.cos(math.pi*(i-h)/(c['updates']-h)))
    p=mem[-1].gate.weight
    old=p.detach().clone()
    with cast(model,c):
        z=s.forward(model,mem,b,c)
        loss: Float[torch.Tensor, ""] = F.cross_entropy(z,b[:,-1])
    loss.backward()
    grad: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
        mem.parameters(), 1.0, error_if_nonfinite=True
    )
    opt.step()
    change=(p-old).abs().max().item()
    assert math.isfinite(loss.item()) and change>0
    return dict(step=i,nll=loss.item(),grad=grad.item(),change=change,hits=(z.argmax(1)==b[:,-1]).sum().item(),lr=opt.param_groups[0]['lr'])

@torch.no_grad()
def evaluate(model,mem,data,c):
    scores={}
    with cast(model,c):
        for k,x in data.items():
            z=torch.cat([s.forward(model,mem,b,c) for b in x.split(2)])
            scores[k]=summaries(z,x)
    return scores

def fit(model,data,c,out,commit,start,pause=None):
    mem,opt=s.setup(model,c)
    out.mkdir(exist_ok=True,parents=True)
    path=out/'latest.pt'
    def restore():
        r=torch.load(path,map_location=model.device,weights_only=True)
        assert r['contract']==c
        mem.load_state_dict(r['mem'])
        opt.load_state_dict(r['opt'])
        assert all(u['step'].item()==len(r['steps']) for u in opt.state.values())
        torch.set_rng_state(r['rng'].cpu())
        if model.device.type=='cuda':torch.cuda.set_rng_state(r['gpu'].cpu())
        return r['steps'],r['traces']
    train=data[c['domain']]
    anchor=data['late' if c['domain']=='late' else 'fixed']
    steps,traces=restore() if path.exists() else ([],[dict(step=0,**trace(model,mem,anchor,c))])
    for i in range(len(steps)+1,c['updates']+1):
        j=2*((i-1)%(len(train)//2))
        row=update(model,mem,opt,train[j:j+2],c,i)
        steps.append(row)
        if i in (1,8,16,c['updates']) or i%32==0:
            tr=trace(model,mem,anchor,c)
            traces.append(dict(step=i,**tr))
            print(c['name'],i,row['nll'],row['change'],tr['active']['hits'],round(time.monotonic()-start),flush=True)
        if i%128==0 or i==pause or i==c['updates']:
            tmp=out/'next.pt'
            torch.save(dict(contract=c,steps=steps,traces=traces,mem=mem.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),
                 gpu=torch.cuda.get_rng_state() if model.device.type=='cuda' else None),tmp)
            tmp.replace(path)
            commit()
            if i==pause:return
    assert restore()[0]==steps
    scores=evaluate(model,mem,data,c)
    assert scores['late' if c['domain']=='late' else 'fixed']['pred']==traces[-1]['active']['pred']
    r=dict(contract=c,steps=steps,traces=traces,scores=scores,sha=base.digest(path),seconds=time.monotonic()-start)
    (out/'result.json').write_text(json.dumps(r,allow_nan=False))
    commit()
    return r

@app.function(image=image,cpu=3,memory=24576,gpu='A100-40GB',timeout=LIMIT,volumes=volumes,
    retries=0,max_containers=4,single_use_containers=True)
def train(c):
    start=time.monotonic()
    assert c==config(c['name']) and base.digest('/binary.npz')==c['data']
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    weights=Path('/weights/mone128/model.safetensors')
    assert base.digest(weights)==base.contract('random')['model']
    folder=Path('/tmp/qwen140')
    folder.mkdir(exist_ok=True)
    (folder/'model.safetensors').symlink_to(weights)
    (folder/'config.json').write_text(base.CONFIG)
    model=base.Qwen2ForCausalLM.from_pretrained(folder,dtype=torch.bfloat16 if c['bf'] else torch.float32,attn_implementation='sdpa').cuda()
    data={k:torch.tensor(v,dtype=torch.long,device='cuda') for k,v in np.load('/binary.npz').items()}
    if c['arm']=='short':
        data={'fixed':torch.cat((data['fixed'][:,224:352],data['fixed'][:,1024:]),1)}
    return fit(model,data,c,Path('/artifacts/output')/NAME/c['name'],base.artifacts.commit,start)
