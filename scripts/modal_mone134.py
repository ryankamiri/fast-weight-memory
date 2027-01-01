"""Interventions on fixed memory checkpoints. No gradient updates."""
from scripts import modal_mone133 as s
from scripts import modal_mone132 as orig
from scripts import modal_mone131 as prev
from jaxtyping import Float
from scripts.modal_mone133 import base,torch,modal,time,Path,json,F
from unittest.mock import patch
DIR=s.DIR.parent/'134_mone_audit'
NAME='taal-mone134-audit'
app=modal.App(NAME,include_source=False)
LIMIT=510

def cfg(code,sha,full=False):
    src=prev if code in ['M','S'] else orig if code.isupper() else s
    return dict(source=src.NAME,recipe=src.config(code),sha=sha,full=full,script=base.digest(Path(__file__)))

def center(model,data,n):
    # Unlabelled query-only contrast. With two fixed templates this isolates
    # the only varying token, so this is a diagnostic upper bound.
    x: Float[torch.Tensor, "B S D_model"] = model.model.embed_tokens(data['train'][:2,2*n:-1]).float()
    x=F.normalize(x,dim=-1)
    return F.normalize((x[0]-x[1]).sum(0),dim=-1)

def template(x,direction,write):
    z=F.normalize(x.float(),dim=-1)@direction
    width=12 if write else 24
    w=F.pad(z,(width-1,0)).unfold(1,width,1)
    p=w.gather(2,w.abs().argmax(2,keepdim=True))
    return (p.sign()*((p.abs()-.15)*4).clamp(0,1))[:,None,:,:]

@torch.no_grad()
def audit(model,data,mem,c,full):
    n=c['segment']
    dev=data['held']
    result={}
    result['baseline']=s.score(model,mem,dev,c)
    uses_router=c['route']
    if uses_router:
        q=orig.mix(mem,model.model.embed_tokens(dev[:2,2*n:-1]),False)
        result['query_gate']=q[:,0,-1,0].tolist()
        ctx=dev[::2,:2*n]
        gates=torch.cat([orig.mix(mem,model.model.embed_tokens(ids),True)[:,0,:,0] for ids in ctx.split(n,1)],1)
        locations=(ctx[:,:,None]==dev[:,-1].view(-1,2)[:,None,:])
        if (locations.sum(1)==1).all():result['write_gate']=(gates[:,:,None]*locations).sum(1).tolist()
    direction=center(model,data,n)
    for kind in (['inverted','neutral'] if uses_router else [])+['template','template-flip','template-neutral']:
        def control(mem,x,write):
            z=template(x,direction,write) if kind.startswith('template') else orig.mix(mem,x,write)
            if write:return z
            return z*(0 if kind.endswith('neutral') else -1 if kind in ('inverted','template-flip') else 1)
        with patch.object(s,'mix',control):
            result[kind]=s.score(model,mem,dev,c)
    if full:
        test=data['confirm']
        for key,arr in [('train',data['train']),('confirm',test),('off',test),('renamed',test.clone())]:
            if key=='renamed':
                for a,b in zip(orig.WORDS if c['lexical'] else [32,33],[34,35]):arr[arr==a]=b
            result[key]=s.score(model,mem,arr,c,key=='off')
    return result

@app.function(image=s.image,cpu=3,memory=24576,gpu='A100-40GB',timeout=LIMIT,
    volumes=s.volumes,retries=0,max_containers=8,single_use_containers=True)
def audit_remote(spec):
    start=time.monotonic()
    c=spec['recipe'].copy()
    assert spec==cfg(c['arm'],spec['sha'],spec['full'])
    path=Path('/artifacts/output')/spec['source']/c['name']/'latest.pt'
    assert base.digest(path)==spec['sha']
    ck=torch.load(path,map_location='cuda',weights_only=True)
    assert ck['contract']==c and len(ck['steps'])==c['updates']
    if 'route' not in c:c.update(route=False,banks=True,lexical=False)
    model,data=s.host(c)
    mem,opt=s.prev.setup(model,c)
    if c['route']:orig.add_router(mem,opt,model,c)
    mem.load_state_dict(ck['mem'])
    result=audit(model,data,mem,c,spec['full'])
    out=dict(spec=spec,result=result,seconds=time.monotonic()-start)
    folder=Path('/artifacts/output')/NAME/c['name']
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'result.json').write_text(json.dumps(out,allow_nan=False))
    base.artifacts.commit()
    return out
