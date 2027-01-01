"""Matched full KV comparison on the new long stories."""
from scripts import modal_repair161 as r
from scripts.modal_repair161 import DIR,h,s,u,json,time,torch,modal,Path
NAME='taal-161-reference'
app=modal.App(NAME,include_source=False)
@torch.no_grad()
def decode(model,r,block):
    cache=None
    for x in h.tensor(model,[r['ctx']+r['q']]).split(block,1):
        a=model(input_ids=x,past_key_values=cache,use_cache=True,logits_to_keep=1)
        cache=a.past_key_values
    assert cache.get_seq_length()==len(r['ctx'])+len(r['q'])
    gen=[]
    for j in range(10):
        z=a.logits[0,-1]
        assert z.isfinite().all()
        v=int(z.argmax())
        if v in (151643,151645):return gen,True
        gen.append(v)
        if j<9:
            a=model(input_ids=h.tensor(model,[[v]]),past_key_values=cache,use_cache=True,logits_to_keep=1)
            cache=a.past_key_values
    return gen,False
def evaluate(model,ds,tok,chunk):
    out={}
    for k,v in ds.items():
        out[k]=[]
        for row in v:
            gen,stop=decode(model,row,chunk)
            out[k].append(dict(s.prior.grade(tok,k,row,gen),stop=stop))
        print(k,len(v),flush=True)
    return out
@app.function(image=r.image,**dict(r.m.opts,max_containers=1,timeout=1500))
def train(c):
    start=time.monotonic()
    src=Path('/repair161.json')
    assert c['data']==s.base.digest(src) and c['source']==s.base.digest(__file__)
    ds={k:v[16:] for k,v in json.loads(src.read_text()).items()}
    model=u.load_model().eval().requires_grad_(False)
    ans=evaluate(model,ds,s.old.Tokenizer.from_file('/q3tok.json'),1024)
    obj=dict(contract=c,answers=ans,seconds=time.monotonic()-start,logs=[])
    p=r.ROOT/c['name']
    p.mkdir(exist_ok=False,parents=True)
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
