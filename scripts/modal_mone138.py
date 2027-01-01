"""Continue a frozen-backbone two-bank reader with more varied target words."""
from scripts import modal_mone135 as p
from scripts.modal_mone135 import base,volumes,Path,time,torch,np,json,modal
DIR=p.DIR.parent/'138_mone_diversity'
NAME='taal-mone138-diversity'
app=modal.App(NAME,include_source=False)
image=p.image.add_local_file(DIR/'p.npz','/p138.npz')
LIMIT=850
parents={617:'8eff512bdd19fa7dd7086a9dd7b45941653e8b4437c560d0328b05a8e0cdd550',717:'f3fe8c98477da72f8894a2a45779522300c69eab1485363b72cfa806a559d140',817:'d6fe674fdd365f726656abd0836920e33892e680d6ba3e491f1cee6030a27c81'}
ARMS=[f'{k}-{i}' for i in parents for k in ('narrow','wide')]
def config(a):
    assert a in ARMS
    k,i=a.split('-')
    c=p.config('contrast-'+i)
    c.update(arm=a,name=a,domain=k,parent=parents[int(i)],updates=384,lr=.0003,router_lr=.0003,panels='7c765c390e0d1eb6fd299af89bf76de6d3b163091a5e3e087155aa8237e088bf')
    c['sources'].append(base.digest(Path(__file__)))
    return c

def fit(model,data,c,out,commit,start,parent,pause=None):
    out.mkdir(exist_ok=True,parents=True)
    mem,opt=p.prev.setup(model,c)
    p.add_router(mem,opt,model,c)
    path=out/'latest.pt'
    def restore(resume):
        if not resume:assert base.digest(parent)==c['parent']
        ck=torch.load(path if resume else parent,map_location=model.device,weights_only=True)
        if resume:assert ck['contract']==c
        else:assert ck['contract']['arm']=='contrast-'+str(c['seed']) and len(ck['steps'])==ck['contract']['updates']
        mem.load_state_dict(ck['mem'])
        opt.load_state_dict(ck['opt'])
        torch.set_rng_state(ck['rng'].cpu())
        if model.device.type=='cuda':torch.cuda.set_rng_state(ck['gpu'].cpu())
        age=ck['prior']+len(ck['steps'])
        assert all(s['step'].item()==age for s in opt.state.values())
        for g,lr in zip(opt.param_groups,[c['lr'],c['lr_proj'],c['router_lr']],strict=True):g['peak']=lr
        return (ck['steps'],ck['prior']) if resume else ([],age)
    steps,prior=restore(path.exists())
    dataset=data[c['domain']]
    for i in range(len(steps)+1,c['updates']+1):
        row=p.update(model,mem,opt,dataset[(i-1)*8:i*8],i,c)
        row['elapsed']=time.monotonic()-start
        steps.append(row)
        if i in (1,25) or i%96==0:
            print(c['name'],i,row['nll'],row['change'],round(row['elapsed']),flush=True)
        if i%128==0 or i==pause or i==c['updates']:
            tmp=out/'next.pt'
            torch.save(dict(contract=c,steps=steps,prior=prior,mem=mem.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),
                gpu=torch.cuda.get_rng_state() if model.device.type=="cuda" else None),tmp)
            tmp.replace(path)
            commit()
            if i==pause:return
    before=p.score(model,mem,data['held'][:4],c)
    assert restore(True)[0]==steps and p.score(model,mem,data['held'][:4],c)==before
    scores={k:p.score(model,mem,data[k],c) for k in ('held','original','unseen_original','mixed_original','unseen_query','blind','blind_query')}
    scores['exposed']=p.score(model,mem,dataset[:128],c)
    scores['off']=p.score(model,mem,data['blind'],c,True)
    scores['original_off']=p.score(model,mem,data['original'],c,True)
    result=dict(contract=c,steps=steps,prior=prior,scores=scores,sha=base.digest(path),seconds=time.monotonic()-start)
    (out/'result.json').write_text(json.dumps(result,allow_nan=False))
    commit()
    return result

@app.function(image=image,cpu=3,memory=24576,gpu='A100-40GB',timeout=LIMIT,
    volumes=volumes,retries=0,max_containers=6,single_use_containers=True)
def train(c):
    start=time.monotonic()
    assert c==config(c['arm']) and base.digest('/p138.npz')==c['panels']
    model,_=p.host(c)
    data={k:torch.tensor(v,device='cuda',dtype=torch.long) for k,v in np.load('/p138.npz').items()}
    path=Path('/artifacts/output')/p.NAME/('contrast-'+str(c['seed']))/'latest.pt'
    return fit(model,data,c,Path('/artifacts/output')/NAME/c['name'],base.artifacts.commit,start,path)
