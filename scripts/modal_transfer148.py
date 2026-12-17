"""Ordered S transfer and read-path interventions. Frozen dev indices."""
import time,json,modal,torch
from pathlib import Path
from scripts import modal_selection147 as w
from scripts.modal_selection147 import s
from torch.nn import functional as F
DIR=w.DIR.parent/'148_transfer'
NAME='taal-148-benchmark-probes'
app=modal.App(NAME,include_source=False)
image=s.image.add_local_file(DIR/'panels.json','/panels148.json').add_local_file(s.DIR/'tokenizer.json','/q3tok.json')
sha='06503b042cc1d866a2f5f83e73bce27a5fa172df52e12cac3298e82d6c412633'
ruler=['niah_single_2-1k','niah_multikey_1-1k']
babi=['qa1-1k','qa2-1k']
parents={'one-paired':'17c6e2939f0f2c49e205364e16bd118c4e7216697b85cece9ab12aca017b177f'}
parents.update({'two-paired': 'd13cbf1b0ee9e014c53bb0c6cd3cb98db54b05a7bb6da4f8642fd6fdb6977530', 'two-replay': 'e121cf7b34cb4c507848edcac17b26c1a2b3b87a2f26393b8ce40914f88c6be3'})
arms=[*parents,'full']
def config(arm):
    assert arm in arms
    return dict(name=arm,parent=parents.get(arm),source=s.base.digest(__file__),panels=sha,model=s.files['model.safetensors'])
def load_model():
    for f,h in s.files.items():assert s.base.digest('/q3/'+f)==h
    torch.backends.cuda.matmul.allow_tf32=False
    return s.Qwen3ForCausalLM.from_pretrained('/q3',dtype=torch.float32,attn_implementation='sdpa').cuda()
def load_parent(model,name):
    p=Path('/artifacts/output')/w.NAME/name/'latest.pt'
    assert s.base.digest(p)==parents[name]
    t=torch.load(p,map_location='cpu',weights_only=True)
    c=t['contract']
    assert c==w.config(name)
    mem,opt=w.restore(model,c,t)
    return mem,opt,c

@torch.no_grad()
def generate(model,mem,c,x,q,mode,st=None,limit=10):
    ids=lambda a:torch.tensor([a],device=model.device)
    question=ids(q)
    if mode=='full':
        inp=ids(x+q)
        cache=None
    else:
        mat,banks=st
        if mode=='banks':mat=None
        if mode=='copy':banks=None
        if mat is not None:
            cp=mem[0].copy_path
            scores,tokens=cp.features(model,question)
            addr=scores[:,-24:,0].softmax(1)[:,None]@tokens[:,-24:]
            v=(addr[:,None]@mat).squeeze(2)
            boost=c['copy_gain']*cp.gain.clamp(-2,2).exp()*(F.normalize(v,dim=-1)@cp.vocab.T)
    gen=[]
    for j in range(limit):
        if mode=='full':
            a=model(input_ids=inp,past_key_values=cache,use_cache=True,logits_to_keep=1)
            cache=a.past_key_values
            z=a.logits[:,-1]
        else:
            z=s.segment(model,mem,ids(q+gen),banks)[:,-1]
            if mat is not None and j<8:z=z+boost[:,j]
        assert z.isfinite().all()
        token=int(z.argmax())
        if token in [151643,151645]:return gen,True
        gen.append(token)
        if mode=='full':inp=ids([token])
    return gen,False

def evaluate(model,mem,c,data,tok,names,modes,lo=0,hi=16):
    answers={}
    for name in names:
        rows=data[name][lo:hi]
        for row in rows:
            x=row['ctx']
            with torch.no_grad():
                st=s.encode(model,mem,torch.tensor([x],device=model.device),c) if mem is not None else None
            for mode in modes:
                if mode=='space' and name.startswith('qa'):continue
                q=row['q']+([tok.encode(' ',add_special_tokens=False).ids[0]] if mode=='space' else [])
                gen,stop=generate(model,mem,c,x,q,mode,st)
                ans=s.prior.grade(tok,name,row,gen)
                ans.update(stop=stop)
                answers.setdefault(name+'/'+mode,[]).append(ans)
        print(name,{k:sum(t['hit'] for t in a) for k,a in answers.items() if k.startswith(name+'/')},flush=True)
    return answers

@app.function(image=image,cpu=3,memory=24576,gpu='A100-40GB',timeout=900,volumes=s.old.core.volumes,retries=0,max_containers=4,single_use_containers=True)
def train(c):
    start=time.monotonic()
    arm=c['name']
    assert c==config(arm) and s.base.digest('/panels148.json')==sha
    model=load_model()
    mem=recipe=None
    if arm!='full':mem,opt,recipe=load_parent(model,arm)
    data=json.loads(Path('/panels148.json').read_text())
    tok=s.old.Tokenizer.from_file('/q3tok.json')
    modes=['full'] if mem is None else ['native','space','copy','banks'] if arm=='one-paired' else ['native']
    results=evaluate(model,mem,recipe,data,tok,ruler+babi if arm in ('one-paired','full') else ruler,modes)
    obj=dict(contract=c,answers=results,seconds=time.monotonic()-start)
    p=Path('/artifacts/output')/NAME/arm
    p.mkdir(parents=True,exist_ok=True)
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
