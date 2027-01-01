"""Independent ownership, person location and object location probes."""
from scripts import modal_select163 as g, modal_locked162 as lock
from jaxtyping import Int
from scripts.modal_select163 import h,m,s,u,w,F,torch,json,time,modal,Path
import re
NAME='taal-165-three-hops'
DIR=g.DIR.parent/'165_hops'
ROOT=g.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
image=h.image.add_local_file(DIR/'data.json','/hops165.json')
def generate(model,mem,c,x,q,mode,pair,st=None,limit=10):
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
            addr=(scores[:,-24:,0]*cp.temp).softmax(1)[:,None]@cp.address[question[:,-24:]]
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
        if j==0: margin=float(z[0,pair[0]].float()-z[0,pair[1]].float())
        token=int(z.argmax())
        if token in [151643,151645]:return gen,True,margin
        gen.append(token)
        if mode=='full':inp=ids([token])
    return gen,False,margin
@torch.no_grad()
def bind(model,c,tok,data,small):
    mem,recipe=lock.load(model,c,small)
    cp=mem[0].copy_path
    out=[]
    for i,fam in enumerate(data):
        group={}
        for v in fam:
            x: Int[torch.Tensor, "B T"] = h.tensor(model,[v['ctx']])
            recent=m.offsets(model,cp,x,c['training'])
            stable=m.offsets(model,cp,x,dict(decay=1.))
            banks=g.banks(model,mem,x,[True]*len(x.split(128,1)))
            group[v['mode']]=[]
            for r in v['queries']:
                q: Int[torch.Tensor, "R S_query"] = h.tensor(model,[r['q']])
                y=model.model.embed_tokens(q)
                a=mem[0].gate_time(F.rms_norm(y,(y.shape[-1],),eps=1e-6).mean(1)).sigmoid().item()
                st=(a*recent+(1-a)*stable,banks)
                row={'subject':r['subject']}
                for mode in ['native','full']:
                    gen,stop,margin=generate(model,mem,recipe,v['ctx'],r['q'],mode,r['pair'],st,10)
                    text=tok.decode(gen)
                    words=re.findall(r'[a-z]+',text.lower())
                    hits=[x for x in words if x in ['mary','john','daniel','sandra','kitchen','office','bedroom','bathroom','garden','hallway']]
                    row[mode]=dict(ids=gen,text=text,stop=stop,margin=margin,correct=hits==[r['gold'].lower()],exact=words==[r['gold'].lower()])
                group[v['mode']].append(row)
        out.append(group)
        print('binding completed family',i+1,'of',len(data),flush=True)
    return out
def report(out):
    lines=['# 165 | Ownership, location and composition','','Correct answers and positive first-token margins against the paired alternative. Each question runs independently.','','| Model | Edit | Ownership | Location | Composition | All three | Both intermediate correct |','|---|---|---|---|---|---|---|']
    for n in ['native','full']:
        for v in out[0]:
            x=[[z[n] for z in f[v][j:j+3]] for f in out for j in [0,3]]
            cells=[f"{sum(r[i]['correct'] for r in x)}/{len(x)} ({sum(r[i]['margin']>0 for r in x)} preferred)" for i in range(3)]
            joined=[str(sum(all(z['correct'] for z in r[:k]) for r in x)) for k in [3,2]]
            lines.append('| '+' | '.join([n,v]+cells+joined)+' |')
    return '\n'.join(lines)+'\n'
@app.function(image=image,**dict(m.opts,timeout=900,max_containers=1,retries=0))
def run(c):
    path=Path('/hops165.json')
    assert c['source']==s.base.digest(__file__) and c['data']==s.base.digest(path) and c['helper']==s.base.digest(g.__file__)
    ROOT.mkdir(parents=True,exist_ok=False)
    tok=s.old.Tokenizer.from_file('/q3tok.json')
    start=time.monotonic()
    out=bind(u.load_model().eval().requires_grad_(False),c,tok,json.loads(path.read_text()),False)
    obj=dict(contract=c,answers=out,seconds=time.monotonic()-start)
    (ROOT/'result.json').write_text(json.dumps(obj,allow_nan=False))
    (ROOT/'RESULTS.md').write_text(report(out))
    s.base.artifacts.commit()
    return obj
