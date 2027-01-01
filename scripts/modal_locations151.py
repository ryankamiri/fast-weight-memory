"""QA1 synthetic history adaptation, with a fixed decay ablation."""
from jaxtyping import Float
import json,time,torch,modal
from pathlib import Path
from torch.nn import functional as F
from scripts import modal_density149 as v
from scripts.modal_density149 import u,s
DIR=v.DIR.parent/'151_locations'
NAME='taal-151-locations'
app=modal.App(NAME,include_source=False)
image=v.image.add_local_file(DIR/'locations.json','/loc151.json')
arms=['copy','copy-recent','joint','joint-recent']
def config(name):
    assert name in arms
    return dict(name=name,source=s.base.digest(__file__),parent=u.parents['one-paired'],
                decay=0.5 if 'recent' in name else 1.,joint=name.startswith('joint'),steps=128,
                rate=.0005,loc='050ec8619bdd6ac480dbf619e64adf6ab162f615a2efcb34839218d2d12de5e1')

def offsets(model,cp,x,c):
    out=0.
    for i in range(0,x.size(1),104):
        start=max(i-16,0)
        ids=x[:,start:i+112]
        score,tokens=cp.features(model,ids)
        lo=max(i-start,1)
        hi=min(i-start+104,ids.size(1))
        p=torch.arange(ids.size(1),device=x.device)
        delta=p[lo:hi,None]-p[None,:]
        mask=(delta>=1)&(delta<=12)
        keys: Float[torch.Tensor, "B C D_addr"] = F.normalize(
            score[:, None, :, 0].masked_fill(~mask[None], -torch.inf).softmax(-1) @ tokens, dim=-1
        )
        w=score[:,lo:hi,1:].softmax(1)
        weight=c['decay']**((x.size(1)-1-start-p[lo:hi])/128.)
        shifted: Float[torch.Tensor, "B 8 C D_model"] = (
            F.pad(tokens, (0, 0, 0, 7)).unfold(1, 8, 1).permute(0, 3, 1, 2)[:, :, lo:hi]
        )
        out=out+(keys*w*weight[None,:,None]).transpose(1,2)[:,None]@shifted
    return out

def state(model,mem,recipe,c,x,n):
    mat=offsets(model,mem[0].copy_path,x,c)
    states=[(r.initial.unbind(),(0.,0.,0.)) for r in mem]
    for z in x.split(recipe['segment'],1):states=s.segment(model,mem,z,states,True)
    return mat.expand(n,-1,-1,-1),[(tuple(t.expand(n,*t.shape[1:]) for t in w),None) for w,_ in states]

def adapt(model,mem,opt,recipe,c,loc,numbers):
    if not c['joint']:
        mem.requires_grad_(False)
        mem[0].copy_path.requires_grad_(True)
    for group in opt.param_groups:group['lr']=group['peak']*.5
    logs=[]
    ids=lambda x:torch.tensor(x,device=model.device)
    for i in range(c['steps']):
        replay=i%4==3
        r=numbers[i] if replay else loc[i]
        x,q,y=ids([r['ctx']]),ids(r['q']),ids(r['y'])
        if replay:y=F.pad(y,(0,1),value=recipe['eos'])
        opt.zero_grad(set_to_none=True)
        st=state(model,mem,recipe,c,x,len(q))
        z=s.read(model,mem,recipe,st,q,y[:,:-1],y.size(1))
        loss: Float[torch.Tensor, ""] = F.cross_entropy(z.flatten(0,1),y.flatten())
        loss.backward()
        grad: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
            mem.parameters(), 1.0, error_if_nonfinite=True
        )
        p=mem[0].copy_path.where.weight
        before=p.detach().clone()
        opt.step()
        logs.append([loss.item(),grad.item(),(p-before).abs().max().item()])
        if i in (0,62,126):print(c['name'],i+1,logs[-1],flush=True)
    return logs

@torch.no_grad()
def evaluate(model,mem,recipe,c,data,tok,names,lo=0,hi=16):
    out={}
    for k in names:
        a=[]
        for r in data[k][lo:hi]:
            st=state(model,mem,recipe,c,torch.tensor([r['ctx']],device=model.device),1)
            gen,stop=u.generate(model,mem,recipe,r['ctx'],r['q'],'native',st)
            z=s.prior.grade(tok,k,r,gen)
            z['stop']=stop
            a.append(z)
        out[k]=a
        print(c['name'],k,sum(x['hit'] for x in a),flush=True)
    return out
@app.function(image=image,cpu=3,memory=24576,gpu='A100-40GB',timeout=850,volumes=s.old.core.volumes,retries=0,max_containers=4,single_use_containers=True)
def train(c):
    start=time.monotonic()
    assert c==config(c['name']) and s.base.digest('/loc151.json')==c['loc']
    assert s.base.digest('/density.json')==v.config('dense')['training'] and s.base.digest('/panels148.json')==u.sha
    model=u.load_model()
    mem,opt,recipe=u.load_parent(model,'one-paired')
    loc=json.loads(Path('/loc151.json').read_text())
    logs=adapt(model,mem,opt,recipe,c,loc,json.loads(Path('/density.json').read_text()))
    p=Path('/artifacts/output')/NAME/c['name']
    p.mkdir(parents=True,exist_ok=True)
    torch.save(dict(contract=c,mem=mem.state_dict(),opt=opt.state_dict(),steps=logs),p/'latest.pt')
    mem.load_state_dict(torch.load(p/'latest.pt',map_location='cpu',weights_only=True)['mem'])
    data=json.loads(Path('/panels148.json').read_text())
    data['qa1-synthetic']=[dict(ix=i,ctx=r['ctx'],q=r['q'][i%4],gold=dict(r['updates'])[r['updates'][i%4][0]]) for i,r in enumerate(loc[128:])]
    ans=evaluate(model,mem,recipe,c,data,s.old.Tokenizer.from_file('/q3tok.json'),['qa1-synthetic']+u.babi+u.ruler)
    obj=dict(contract=c,answers=ans,steps=logs,sha=s.base.digest(p/'latest.pt'),seconds=time.monotonic()-start)
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
