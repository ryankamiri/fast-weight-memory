"""Does the neural read help avoid copying a forbidden QA3 room?"""
from scripts import modal_confirm167 as b
from scripts.modal_confirm167 import w,a,h,m,s,u,torch,modal,Path,digest,json,time,DIR
NAME='taal-167-before-room'
ROOT=w.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
def check(c):
    assert c['source']==digest(__file__) and c['app']==NAME and c['steps']==0
@torch.no_grad()
def probe(model,mem,ct,c,rows,tok):
    out={}
    prev=None
    for j in [-1]+list(range(len(rows))):
        r=rows[j]
        mat,banks,cache=a.encode(model,mem,ct,c,*[h.tensor(model,[r[k]]) for k in ('ctx','q')])
        if j>=0:
            for arm,bank in [('native',banks),('off',None),('unrelated',prev)]:
                z=a.predict(model,mem,ct,c,r,tok,(mat,bank,cache))
                z['echo']=bool(z['text'].strip() and z['text'].strip() in tok.decode(r['q']))
                out.setdefault(arm,[]).append(z)
        prev=banks
    return out
@app.function(image=b.image,**dict(m.opts,timeout=1800,max_containers=3))
def run(c):
    check(c)
    t=time.monotonic()
    src=Path('/lock167.json')
    assert digest(src)==c['locked']
    rows=json.loads(src.read_text())['panel']['qa3-2k']
    model=u.load_model().eval().requires_grad_(False)
    mem,ct=b.restore(model,c['parent'])
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    tok=s.old.Tokenizer.from_file('/q3tok.json')
    out=probe(model,mem,ct,c,rows,tok)
    assert w.digest([r['ids'] for r in out['native']])==c['expected']
    obj=dict(contract=c,logs=[],checks={},order=w.digest(rows),seconds=time.monotonic()-t,gpu=torch.cuda.get_device_name(),answers=out)
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
