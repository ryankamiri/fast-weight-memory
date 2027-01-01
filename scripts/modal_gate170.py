"""Use the unfused PyTorch attention kernel for differentiable logit biases."""
from scripts import modal_icml170 as b
from scripts.modal_icml170 import DIR,Path,digest,modal,m,torch,time,s,json
from torch.nn.attention import SDPBackend, sdpa_kernel
NAME='taal-170-head-gate'
ROOT=b.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
def check(c):
    assert c['source']==digest(__file__) and c['base']==digest(b.__file__)
    b.check(dict(c,source=c['base']))
    assert c['arm']=='gate'
def work(*args):
    original=b.reader
    def reader(*v):
        with sdpa_kernel(SDPBackend.MATH):return original(*v)
    b.reader=reader
    try:return b.work(*args)
    finally:b.reader=original
@app.function(image=b.image,**dict(m.opts,max_containers=3,timeout=1600))
def run(c):
    check(c)
    start=time.monotonic()
    assert digest('/data170.json')==c['data'] and digest('/inputs159.json')==c['training']
    ds=json.loads(Path('/data170.json').read_text())
    raw=json.loads(Path('/inputs159.json').read_text())
    rows=b.training(c,ds,raw)
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    o=work(b.load(c),c,rows,{k:ds[k] for k in c['panels']},s.old.Tokenizer.from_file('/q3tok.json'),p,s.base.artifacts.commit)
    o['seconds']=time.monotonic()-start
    (p/'result.json').write_text(json.dumps(o,allow_nan=False))
    s.base.artifacts.commit()
    return o
