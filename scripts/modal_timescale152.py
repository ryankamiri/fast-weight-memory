"""Two bounded copies with question-conditioned mixing versus fixed timescales."""
from scripts import modal_locations151 as b
from scripts.modal_locations151 import s,u
from jaxtyping import Float
import torch,time,json,modal
from torch.nn import functional as F
from pathlib import Path
DIR=b.DIR.parent/'152_timescale'
NAME='taal-152-timescales'
app=modal.App(NAME,include_source=False)
image=b.image.add_local_file(DIR/'training.json','/num152.json').add_local_file(DIR/'locations.json','/loc152.json')
rates={'stable':1.,'slow':.8,'recent':.5,'adaptive':.25}
arms=list(rates)
def config(name):
    return dict(name=name,decay=rates[name],adaptive=name=='adaptive',steps=128,source=s.base.digest(__file__),
                parent='35de3b651845df5bb157f60c48c0e77eec64fc930459f94ae5cb686a0d0f8d69',
                loc='684e2e09fd342c325be1cc6338b866fb44383c42e54eee066ec4740836485e3e',
                num='995ea09c1dd9630352ff1ed8109a127ab44dd1a9c83bbd9128e86b7f24d4e98b')
def add(model,mem,opt,c):
    if c['adaptive']:
        gate=torch.nn.Linear(model.config.hidden_size,1,bias=False,device=model.device)
        torch.nn.init.zeros_(gate.weight)
        mem[0].gate_time=gate
        opt.add_param_group(dict(params=list(gate.parameters()),lr=.003,peak=.003))
def state(model,mem,recipe,c,x,q):
    mat,banks=b.state(model,mem,recipe,c,x,len(q))
    if not c['adaptive']:return (mat,banks),None
    stable=b.offsets(model,mem[0].copy_path,x,dict(decay=1.))
    h=model.model.embed_tokens(q)
    gate=mem[0].gate_time(F.rms_norm(h,(h.shape[-1],),eps=1e-6).mean(1)).sigmoid()
    g=gate[:,:,None,None]
    return (g*mat+(1-g)*stable,banks),gate

def adapt(model,mem,opt,recipe,c,loc,nums):
    ids=lambda x:torch.tensor(x,device=model.device)
    for group in opt.param_groups:group['lr']=group['peak']*.25
    add(model,mem,opt,c)
    logs=[]
    for i in range(c['steps']):
        r=nums[i] if i%2 else loc[i]
        x,q,y=ids([r['ctx']]),ids(r['q']),ids(r['y'])
        if i%2:y=F.pad(y,(0,1),value=recipe['eos'])
        opt.zero_grad(set_to_none=True)
        st,g=state(model,mem,recipe,c,x,q)
        z=s.read(model,mem,recipe,st,q,y[:,:-1],y.size(1))
        loss: Float[torch.Tensor, ""] = F.cross_entropy(z.flatten(0,1),y.flatten())
        loss.backward()
        norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
            mem.parameters(), 1.0, error_if_nonfinite=True
        )
        p=mem[0].copy_path.where.weight
        old=p.detach().clone()
        opt.step()
        logs.append([loss.item(),norm.item(),(p-old).abs().max().item(),None if g is None else g.mean().item()])
        if i in (0,63,126,127):print(c['name'],i+1,logs[-1],flush=True)
    return logs
@torch.no_grad()
def evaluate(model,mem,recipe,c,data,tok,names,lo=0,hi=16):
    out={}
    ids=lambda x:torch.tensor([x],device=model.device)
    for k in names:
        a=[]
        for r in data[k][lo:hi]:
            st,g=state(model,mem,recipe,c,ids(r['ctx']),ids(r['q']))
            gen,stop=u.generate(model,mem,recipe,r['ctx'],r['q'],'native',st)
            z=s.prior.grade(tok,k,r,gen)
            z.update(stop=stop,gate=None if g is None else g.item())
            a.append(z)
        out[k]=a
        print(c['name'],k,sum(x['hit'] for x in a),flush=True)
    return out
def init(model):
    path=Path('/artifacts/output')/b.NAME/'joint-recent/latest.pt'
    assert s.base.digest(path)==config('stable')['parent']
    t=torch.load(path,map_location='cpu',weights_only=True)
    assert t['contract']==b.config('joint-recent')
    recipe=u.w.config('one-paired')
    mem,opt=u.w.restore(model,recipe,t)
    return mem,opt,recipe
@app.function(image=image,cpu=3,memory=24576,gpu='A100-40GB',timeout=900,volumes=s.old.core.volumes,retries=0,max_containers=4,single_use_containers=True)
def train(c):
    start=time.monotonic()
    assert c==config(c['name']) and s.base.digest('/loc152.json')==c['loc'] and s.base.digest('/num152.json')==c['num']
    model=u.load_model()
    mem,opt,recipe=init(model)
    loc=json.loads(Path('/loc152.json').read_text())
    logs=adapt(model,mem,opt,recipe,c,loc,json.loads(Path('/num152.json').read_text()))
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
