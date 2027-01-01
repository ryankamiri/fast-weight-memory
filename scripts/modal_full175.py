"""Exact full attention with a bounded query tile and no KV eviction."""
from scripts import modal_confirm173 as e
from scripts.modal_confirm173 import a,torch,json,s,m,modal,D,Path,time,digest
NAME='taal-175-full'
ROOT=a.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
def check(c):
    assert c['source']==digest(__file__) and c['app']==NAME and c['name']=='full-retained'
    assert c['recipe']['path']=='full'
def tiled(model,tok,r,x,q,rows,limit):
    class AllKV:
        def __call__(self,input_ids,use_cache,past_key_values,logits_to_keep):
            for block in input_ids.split(512,dim=1):
                out=model(input_ids=block,use_cache=True,past_key_values=past_key_values,logits_to_keep=1)
                past_key_values=out.past_key_values
            return out
    return e.full(AllKV(),tok,r,x,q,rows,limit)
@torch.no_grad()
def work(model,c,tok,ds):
    answers={}
    for k in c['panels']:
        rs=ds[k]
        out=[]
        for j in range(0,len(rs),2):
            rows=rs[j:j+2]
            x,q=[a.h.tensor(model,[t[name] for t in rows]) for name in ['ctx','q']]
            z=tiled(model,tok,c['recipe'],x,q,rows,7)
            if not j and not answers:assert z==e.full(model,tok,c['recipe'],x,q,rows,7)
            out.extend(z)
        answers[k]=dict(native=out)
        print(k,len(out),sum(r['hit'] for r in out),flush=True)
    return dict(contract=c,answers=answers)
@app.function(image=e.image,**dict(m.opts,max_containers=1))
def run(c):
    check(c)
    t=time.monotonic()
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    assert digest('/confirm173.json')==c['testhash']
    o=work(a.b.load(c['recipe']),c,s.old.Tokenizer.from_file('/q3tok.json'),json.loads(Path('/confirm173.json').read_text()))
    o.update(seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    (p/'result.json').write_text(json.dumps(o,allow_nan=False))
    s.base.artifacts.commit()
    return o
