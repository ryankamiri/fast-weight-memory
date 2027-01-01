"""Fixed random addresses for contiguous ngrams. No oracle field boundaries."""
from scripts import modal_icml170 as b
from scripts.modal_icml170 import DIR,Path,digest,modal,m,torch,time,s,json,F
NAME='taal-170-grams'
ROOT=b.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
image=b.image.add_local_file(DIR/'extra.json','/extra170.json')
class Codes:
    def __init__(self,table):
        self.table=table
    def __getitem__(self,x):
        y=F.pad(x,(3,0)).unfold(1,4,1)
        idx=(((y[...,0]*1000003+y[...,1])*1000033+y[...,2])*1000037+y[...,3])%self.table.size(0)
        return self.table[idx]
def check(c):
    assert c['source']==digest(__file__) and c['base']==digest(b.__file__)
    assert c['gram'] in [1,4] and c['arm']=='copy'
def work(model,c,*args):
    setup=b.setup
    def new(model,c):
        mem,opt,ct=setup(model,c)
        cp=mem[0].copy_path
        if c['gram']==4:cp.address=Codes(cp.address)
        return mem,opt,ct
    b.setup=new
    try:return b.work(model,c,*args)
    finally:b.setup=setup
@app.function(image=image,**dict(m.opts,max_containers=4,timeout=1300))
def run(c):
    check(c)
    t=time.monotonic()
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    assert digest('/data170.json')==c['data'] and digest('/inputs159.json')==c['training'] and digest('/extra170.json')==c['extra']
    ds=json.loads(Path('/data170.json').read_text())
    raw=json.loads(Path('/inputs159.json').read_text())
    rows=b.training(c,ds,raw)
    ds.update(json.loads(Path('/extra170.json').read_text()))
    o=work(b.load(c),c,rows,{k:ds[k] for k in c['panels']},s.old.Tokenizer.from_file('/q3tok.json'),p,s.base.artifacts.commit)
    o['seconds']=time.monotonic()-t
    (p/'result.json').write_text(json.dumps(o,allow_nan=False))
    s.base.artifacts.commit()
    return o
