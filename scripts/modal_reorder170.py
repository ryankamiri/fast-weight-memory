"""Frozen confirmation of order versus bag interference."""
from scripts import modal_gram170 as g
from scripts.modal_gram170 import b,DIR,Path,digest,modal,m,torch,time,s,json,F
NAME='taal-170-order-test'
ROOT=g.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
image=g.image.add_local_file(DIR/'order.json','/order170.json')
def check(c):
    assert c['source']==digest(__file__) and c['worker']==digest(g.__file__)
    assert c['steps']==0 and c['parent']['source']==c['worker'] and c['gram']==c['parent']['gram']
@torch.no_grad()
def work(model,ds,c,tok,ck):
    mem,opt,ct=b.setup(model,c)
    assert digest(ck)==c['sha']
    b.h.restore(ck,c['parent'],mem,opt)
    cp=mem[0].copy_path
    if c['gram']==4:cp.address=g.Codes(cp.address)
    out={}
    for k,v in ds.items():
        out[k]=[b.predict(model,mem,ct,c,r,tok) for r in v]
        print(c['name'],k,sum(z['hit'] for z in out[k]),len(v),flush=True)
    return dict(contract=c,answers=out,logs=[],checks={})
@app.function(image=image,**dict(m.opts,max_containers=4,timeout=1200))
def run(c):
    check(c)
    t=time.monotonic()
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    assert digest('/order170.json')==c['order']
    ds=json.loads(Path('/order170.json').read_text())
    o=work(b.load(c),ds,c,s.old.Tokenizer.from_file('/q3tok.json'),g.ROOT/c['parent']['name']/'step192.pt')
    o['seconds']=time.monotonic()-t
    (p/'result.json').write_text(json.dumps(o,allow_nan=False))
    s.base.artifacts.commit()
    return o
