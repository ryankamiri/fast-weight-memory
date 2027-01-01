"""RULER development transfer. Change copy path only."""
from jaxtyping import Float
import json,time,torch,modal
from torch.nn import functional as F
from pathlib import Path
from scripts import modal_transfer148 as u
from scripts.modal_transfer148 import s
DIR=u.DIR.parent/'149_density'
NAME='taal-149-density'
app=modal.App(NAME,include_source=False)
image=u.image.add_local_file(DIR/'training.json','/density.json')
arms=['overlap','dense','dense-overlap','dense-overlap-local']
def config(name):
    assert name in arms
    return dict(name=name,overlap='overlap' in name,local='local' in name,steps=0 if name=='overlap' else 128,
        parent=u.parents['one-paired'],source=s.base.digest(__file__),training='ad56984bdae9f1349ec3605e46260e8a1f9628828f07a315ecda5725a9af5fb3',
        rate=.0003,panels=u.sha)
def offsets(model,cp,x,c):
    if not c['overlap']:return s.old.offsets(model,cp,x,dict(segment=128))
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
        w=score[:,lo:hi,1:]
        if c['local']:
            top=F.max_pool1d(w.transpose(1,2),17,stride=1,padding=8).transpose(1,2)
            weights=(w-top).exp()*w.sigmoid()
        else:weights=w.softmax(1)
        shifted: Float[torch.Tensor, "B 8 C D_model"] = (
            F.pad(tokens, (0, 0, 0, 7)).unfold(1, 8, 1).permute(0, 3, 1, 2)[:, :, lo:hi]
        )
        out=out+(keys*weights).transpose(1,2)[:,None]@shifted
    return out

def adapt(model,mem,c,rows):
    cp=mem[0].copy_path
    opt=torch.optim.AdamW(cp.where.parameters(),lr=c['rate'],betas=(.9,.95),weight_decay=.1)
    steps=[]
    for i,r in enumerate(rows[:c['steps']]):
        def ids(x):return torch.tensor(x,device=model.device)
        opt.zero_grad(set_to_none=True)
        mat=offsets(model,cp,ids([r['ctx']]),c)
        scores,tokens=cp.features(model,ids(r['q']))
        addr=scores[:,-24:,0].softmax(1)[:,None]@tokens[:,-24:]
        vec=(addr[:,None]@mat[:,:7]).squeeze(2)
        logits=32*cp.gain.detach().clamp(-2,2).exp()*(F.normalize(vec,dim=-1)@cp.vocab.T)
        loss: Float[torch.Tensor, ""] = F.cross_entropy(logits.flatten(0,1),ids(r['y']).flatten())
        loss.backward()
        grad: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
            cp.where.parameters(), 1.0, error_if_nonfinite=True
        )
        before=cp.where.weight.detach().clone()
        opt.step()
        steps.append([loss.item(),grad.item(),(cp.where.weight-before).abs().max().item()])
        if i in [0,63,127]:print(c['name'],i+1,steps[-1],flush=True)
    return steps,opt
@torch.no_grad()
def evaluate(model,mem,recipe,c,data,tok,tasks,lo=0,hi=16,modes=('native',)):
    answers={}
    for name in tasks:
        for row in data[name][lo:hi]:
            x=row['ctx']
            tensor=torch.tensor([x],device=model.device)
            mat=offsets(model,mem[0].copy_path,tensor,c)
            banks=None if modes==('copy',) else s.encode(model,mem,tensor,recipe)[1]
            for mode in modes:
                gen,stop=u.generate(model,mem,recipe,x,row['q'],mode,(mat,banks))
                ans=s.prior.grade(tok,name,row,gen)
                ans.update(stop=stop)
                answers.setdefault(name+'/'+mode,[]).append(ans)
        print(c['name'],name,[sum(a['hit'] for a in answers[name+'/'+mode]) for mode in modes],flush=True)
    return answers

@app.function(image=image,cpu=3,memory=24576,gpu='A100-40GB',timeout=750,volumes=s.old.core.volumes,retries=0,max_containers=4,single_use_containers=True)
def train(c):
    start=time.monotonic()
    assert c==config(c['name']) and s.base.digest('/density.json')==c['training'] and s.base.digest('/panels148.json')==u.sha
    model=u.load_model()
    mem,_,recipe=u.load_parent(model,'one-paired')
    data=json.loads(Path('/panels148.json').read_text())
    tok=s.old.Tokenizer.from_file('/q3tok.json')
    steps,opt=adapt(model,mem,c,json.loads(Path('/density.json').read_text()))
    p=Path('/artifacts/output')/NAME/c['name']
    p.mkdir(parents=True,exist_ok=True)
    torch.save(dict(contract=c,copy_path=mem[0].copy_path.state_dict(),opt=opt.state_dict(),steps=steps),p/'copy.pt')
    mem[0].copy_path.load_state_dict(torch.load(p/'copy.pt',weights_only=True)['copy_path'])
    ans=evaluate(model,mem,recipe,c,data,tok,u.ruler,modes=('native','copy'))
    obj=dict(contract=c,answers=ans,steps=steps,sha=s.base.digest(p/'copy.pt'),seconds=time.monotonic()-start)
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
