"""Frozen-checkpoint stress tests with identical first token scoring."""
from scripts import modal_mone135 as s
from scripts.modal_mone135 import torch,modal,time,Path,json,base,np
DIR=s.DIR.parent/'137_mone_values'
NAME='taal-mone137-values'
app=modal.App(NAME,include_source=False)
image=s.image.add_local_file(DIR/'stress.npz','/stress.npz')
LIMIT=500

@torch.no_grad()
def run(model,mem,data,c):
    scores={}
    for k,x in data.items():
        if mem is None:
            with torch.autocast(x.device.type,dtype=torch.bfloat16,enabled=x.is_cuda):
                z=torch.cat([model(b[:,:-1],use_cache=False,logits_to_keep=1).logits[:,-1].float() for b in x.split(4)])
            assert z.isfinite().all()
            pred=z.argmax(1)
            r={'pred':pred.tolist(),'target':x[:,-1].tolist()}
        else:
            r=s.score(model,mem,x,c)
            r['route']=s.mix(mem,model.model.embed_tokens(x[:2,2*c['segment']:-1]),False)[:,0,-1,0].tolist()
        scores[k]=r
    return scores

@app.function(image=image,cpu=3,memory=24576,gpu='A100-40GB',timeout=LIMIT,
    volumes=s.volumes,retries=0,max_containers=4,single_use_containers=True)
def evaluate(spec):
    start=time.monotonic()
    assert base.digest(Path(__file__))==spec['source'] and base.digest('/stress.npz')==spec['data']
    a=spec['code']
    c=s.config(a if a!='full' else "contrast-617")
    model,_=s.host(c)
    mem=None
    if a!='full':
        path=Path('/artifacts/output')/s.NAME/c['name']/'latest.pt'
        assert base.digest(path)==spec['sha']
        ck=torch.load(path,map_location='cuda',weights_only=True)
        assert ck['contract']==c and len(ck['steps'])==c['updates']
        mem,opt=s.prev.setup(model,c)
        s.add_router(mem,opt,model,c)
        mem.load_state_dict(ck['mem'])
    data={k:torch.tensor(x,device='cuda',dtype=torch.long) for k,x in np.load('/stress.npz').items()}
    if a=="full":data={k:v for k,v in data.items() if "_" in k and k!="new_filler"}
    res=dict(spec=spec,scores=run(model,mem,data,c),seconds=time.monotonic()-start)
    path=Path('/artifacts/output')/NAME
    path.mkdir(exist_ok=True,parents=True)
    (path/(a+'.json')).write_text(json.dumps(res,allow_nan=False))
    base.artifacts.commit()
    return res
