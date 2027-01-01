"""Paired question diversity experiments on Qwen2.5."""
from scripts import modal_mone138 as prior, modal_mone139 as vanilla
from jaxtyping import Float, Int
from scripts.modal_mone139 import source,volumes,base,torch,modal,json,time,Path,np
bank=prior.p
DIR=prior.DIR.parent/'141_mone_questions'
NAME='taal-mone141-question-diversity'
app=modal.App(NAME,include_source=False)
image=source.add_local_file(DIR/'bank.npz','/bank.npz').add_local_file(DIR/'vanilla.npz','/vanilla.npz')
LIMIT=1150
hashes=dict(bank='bcda59100e5e1f09f4bae1e45b93b98e47896cf7ea892655d5443e4cc89d04b0',
    vanilla='7c9e7baac4d2758db4459e667f1aa21329b6c0ae38911bba9ce900b3108f5802')
def config(name):
    arch,mode,seed=name.split('-')
    assert seed in ('617','717') and mode in ('fixed','varied')
    c=prior.config('wide-'+seed) if arch=='bank' else vanilla.config('A')
    c.update(name=name,arch=arch,mode=mode,seed=int(seed),filehash=hashes[arch],bf=arch=='bank')
    c['sources'].append(base.digest(Path(__file__)))
    return c

def schedule(c):
    n=c['updates']
    return [0]*n if c['mode']=='fixed' else np.random.default_rng(141).permutation(np.arange(n)%8).tolist()

from scripts.modal_mone139 import math,F
def update(model,mem,opt,x,i,c):
    opt.zero_grad(set_to_none=True)
    h=c['warmup']
    for g in opt.param_groups:
        g['lr']=g['peak']*i/h if i<=h else 1e-5+(g['peak']-1e-5)*.5*(1+math.cos(math.pi*(i-h)/(c['updates']-h)))
    param=mem[-1].gate.weight
    before=param.detach().clone()
    loss=0.
    for b in x.split(c['micro']):
        with torch.autocast(x.device.type,dtype=torch.bfloat16,enabled=False):
            z=vanilla.forward(model,mem,b,c)
            val: Float[torch.Tensor, ""] = F.cross_entropy(z,b[:,-1])*len(b)/len(x)
        val.backward()
        loss+=val.detach()
    norms=[torch.nn.utils.clip_grad_norm_(g['params'],float('inf'),error_if_nonfinite=True).item() for g in opt.param_groups]
    grad: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
        mem.parameters(), 1.0, error_if_nonfinite=True
    )
    opt.step()
    change=(param-before).detach().abs().max().item()
    assert change>0 and math.isfinite(loss.item())
    return dict(step=i,nll=loss.item(),grad=grad.item(),norms=norms,change=change,lr=[g['lr'] for g in opt.param_groups])

@torch.no_grad()
def vanilla_score(model,mem,x,c,off=False):
    with torch.autocast(x.device.type,dtype=torch.bfloat16,enabled=False):
        z=torch.cat([vanilla.forward(model,mem,b,c,off) for b in x.split(8)])
    assert z.isfinite().all()
    y=x[:,-1]
    pred: Int[torch.Tensor, "B"] = z.argmax(1)
    margin: Float[torch.Tensor, "R 1"] = z.gather(1,y[:,None])-z.gather(1,y.view(-1,2).flip(1).reshape(-1,1))
    rank=(z>z.gather(1,y[:,None])).sum(1)+1
    return dict(rank=rank.tolist(),pred=pred.tolist(),target=y.tolist(),margin=margin.flatten().tolist(),nll=F.cross_entropy(z,y,reduction='none').tolist(),
        hits=(pred==y).sum().item(),both=(pred==y).view(-1,2).all(1).sum().item(),swap=(pred==y).view(-1,4).all(1).sum().item())

def fit(model,data,c,out,commit,start,parent=None,pause=None):
    out.mkdir(parents=True,exist_ok=True)
    two=c['arch']=='bank'
    train_step,measure=(bank.update,bank.score) if two else (update,vanilla_score)
    mem,opt=(bank.prev if two else vanilla).setup(model,c)
    if two:bank.add_router(mem,opt,model,c)
    path=out/'latest.pt'
    def load(f,resume):
        ck=torch.load(f,map_location=model.device,weights_only=True)
        if resume:assert ck['contract']==c
        else:
            assert base.digest(f)==c['parent']
            assert ck['contract']['arm']=='contrast-'+str(c['seed']) and len(ck['steps'])==ck['contract']['updates']
        mem.load_state_dict(ck['mem'])
        opt.load_state_dict(ck['opt'])
        torch.set_rng_state(ck['rng'].cpu())
        if model.device.type=='cuda':torch.cuda.set_rng_state(ck['gpu'].cpu())
        age=ck.get('prior',0)+len(ck['steps'])
        assert opt.state and all(s['step'].item()==age for s in opt.state.values())
        if not resume:
            for g,lr in zip(opt.param_groups,[c['lr'],c['lr_proj'],c['router_lr']],strict=True):g['peak']=lr
            return [],age
        return ck['steps'],ck['prior']
    steps,age=load(path,True) if path.exists() else load(parent,False) if two else ([],0)
    forms=schedule(c)
    assert len(data['form0'])==len(forms)*8
    for j in range(len(steps),len(forms)):
        i=j+1
        b=data['form'+str(forms[j])][8*j:8*i]
        row=train_step(model,mem,opt,b,i,c)
        row.update(form=forms[j],elapsed=time.monotonic()-start)
        steps.append(row)
        if i in (1,25) or i%64==0:
            print(c['name'],i,row['nll'],row['change'],round(row['elapsed']),flush=True)
            (out/'updates.json').write_text(json.dumps(steps,allow_nan=False))
            if i==1:commit()
        if i%128==0 or i in (pause,len(forms)):
            tmp=out/'save.pt'
            torch.save(dict(contract=c,steps=steps,prior=age,mem=mem.state_dict(),opt=opt.state_dict(),
                            rng=torch.get_rng_state(),gpu=torch.cuda.get_rng_state() if b.is_cuda else None),tmp)
            tmp.replace(path)
            commit()
            if i==pause:return
    def score(x,off=False):return measure(model,mem,x,c,off)
    probe=score(data['known_original'][:8])
    assert load(path,True)==(steps,age) and probe==score(data['known_original'][:8])
    scores={k:score(v) for k,v in data.items() if not k.startswith('form')}
    for k in ('known_original','new_once','new_original'):
        scores[k+'_off']=score(data[k],True)
    scores["exposed"]=[score(data["form"+str(f)][j*8:(j+1)*8]) for j,f in enumerate(forms[:16])]
    scores['train_original']=score(data['form0'][:128])
    result=dict(contract=c,prior=age,steps=steps,scores=scores,sha=base.digest(path),seconds=time.monotonic()-start)
    (out/'result.json').write_text(json.dumps(result,allow_nan=False))
    commit()
    return result

@app.function(image=image,cpu=3,memory=24576,gpu='A100-40GB',timeout=LIMIT,volumes=volumes,
              retries=0,max_containers=8,single_use_containers=True)
def train(c):
    start=time.monotonic()
    assert c==config(c['name'])
    panel='/'+c['arch']+'.npz'
    assert base.digest(panel)==c['filehash']
    weights=Path('/weights/mone128/model.safetensors')
    assert base.digest(weights)==base.contract('random')['model']
    folder=Path('/tmp/qwen141')
    folder.mkdir(exist_ok=True)
    (folder/'model.safetensors').symlink_to(weights)
    (folder/'config.json').write_text(base.CONFIG)
    torch.backends.cuda.matmul.allow_tf32=False
    model=base.Qwen2ForCausalLM.from_pretrained(folder,dtype=torch.bfloat16 if c['bf'] else torch.float32,attn_implementation='sdpa').cuda()
    data={k:torch.tensor(v,dtype=torch.long,device='cuda') for k,v in np.load(panel).items()}
    parent=Path('/artifacts/output')/bank.NAME/('contrast-'+str(c['seed']))/'latest.pt'
    return fit(model,data,c,Path('/artifacts/output')/NAME/c['name'],base.artifacts.commit,start,parent)
