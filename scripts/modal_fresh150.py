import json,time,modal,torch
from pathlib import Path
from scripts import modal_density149 as v
from scripts.modal_density149 import s,u
DIR=v.DIR.parent/'150_fresh'
NAME='taal-150-frozen-ruler'
app=modal.App(NAME,include_source=False)
image=v.image.add_local_file(DIR/'fresh.json','/fresh.json')
arms=['full','last128','overlap-1k','overlap-4k']
def config(name):
    assert name in arms
    return dict(name=name,source=s.base.digest(__file__),data='2d3767a02a8a632210356922d663873930f68a3ed7cb5fbd9edc6b106f31d556',base=v.config('overlap'))
@torch.no_grad()
def evaluate(model,mem,c,tok,data,arm):
    answers={}
    for name,rows in data.items():
        if mem is not None and not arm.endswith(name.split('-')[-1]):continue
        for r in rows:
            x,q=r['ctx'],r['q']
            if mem is None:
                if arm=='last128':x=x[-(128-len(q)):]
                modes=['full']
                st=None
            else:
                ids=torch.tensor([x],device=model.device)
                mat=v.offsets(model,mem[0].copy_path,ids,dict(overlap=True,local=False))
                states=[(r.initial.unbind(),(0.,0.,0.)) for r in mem]
                for z in ids.split(c['segment'],1):states=s.segment(model,mem,z,states,True)
                st=mat,[(w,None) for w,_ in states]
                modes=['native','copy']
            for m in modes:
                gen,stop=u.generate(model,mem,c,x,q,m,st)
                a=s.prior.grade(tok,name,r,gen)
                a.update(gap=r['gap'],stop=stop)
                answers.setdefault(name+'/'+m,[]).append(a)
        print(arm,name,[sum(x['hit'] for x in answers[name+'/'+m]) for m in modes],flush=True)
    return answers
@app.function(image=image,cpu=3,memory=24576,gpu='A100-40GB',timeout=1150,volumes=s.old.core.volumes,retries=0,max_containers=4,single_use_containers=True)
def train(c):
    start=time.monotonic()
    arm=c['name']
    assert c==config(arm) and s.base.digest('/fresh.json')==c['data']
    model=u.load_model()
    mem=recipe=None
    if arm.startswith('overlap'):mem,_,recipe=u.load_parent(model,'one-paired')
    answers=evaluate(model,mem,recipe,s.old.Tokenizer.from_file('/q3tok.json'),json.loads(Path('/fresh.json').read_text()),arm)
    obj=dict(contract=c,answers=answers,seconds=time.monotonic()-start)
    p=Path('/artifacts/output')/NAME/arm
    p.mkdir(parents=True,exist_ok=True)
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
