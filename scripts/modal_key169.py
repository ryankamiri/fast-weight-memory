"""Independent position controls for neural-only two-key readout."""
from scripts import modal_neural169 as n
from scripts.modal_neural169 import DIR,modal,digest,Path,s,u,a,h,time,json,random,m
NAME='taal-169-key-order'
ROOT=n.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
def check(c):
    assert c['source']==digest(__file__) and c['original']==digest(n.__file__)
    assert c['name'] in ('key-order-0','key-order-128')
def panels(tok):
    def ids(x):return tok.encode(x,add_special_tokens=False).ids
    used=set(tuple(sorted({r['gold'] for r in n.gen(tok,'keys',2,i,True)})) for i in range(4))
    pool=[f'{x:02d}' for x in range(0,100,7)]
    combinations=[(x,y) for x in pool for y in pool if x<y and (x,y) not in used]
    random.Random(169808).shuffle(combinations)
    out={}
    f=ids(' The grass is green. The sky is blue.')*120
    for name,length,reverse in [('normal',384,False),('reverse',384,True),('long',1024,False)]:
        rows=[]
        for x,y in combinations[:12]:
            for v,w in [(x,y),(y,x)]:
                words=[('amber',v),('silver',w)]
                fact=ids(' '.join(f'The secret number for {k} is {val}.' for k,val in (words[::-1] if reverse else words)))
                for k,val in words:
                    rows.append(dict(ix=len(rows),ctx=fact+f[:length-len(fact)],q=ids(f'What is the secret number for {k}? The number is'),gold=val))
        out[name]=rows
    return out
@app.function(image=n.image,**dict(m.opts,max_containers=2,timeout=900))
def run(c):
    check(c)
    t=time.monotonic()
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    model=u.load_model().eval().requires_grad_(False)
    tok=s.old.Tokenizer.from_file('/q3tok.json')
    mem,opt,ct=a.setup(model,c)
    ck=n.ROOT/c['parent']['name']/'step800.pt'
    assert digest(ck)==c['sha']
    h.restore(ck,c['parent'],mem,opt)
    answers={k:n.evaluate(model,mem,ct,c,v,tok) for k,v in panels(tok).items()}
    o=dict(contract=c,answers=answers,logs=[],checks={},seconds=time.monotonic()-t)
    (p/'result.json').write_text(json.dumps(o,allow_nan=False))
    s.base.artifacts.commit()
    return o
