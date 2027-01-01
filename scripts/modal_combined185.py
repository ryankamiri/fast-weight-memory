"""Study 182 follow-up. Preserve 182 training code, change only data and contract."""
from scripts import modal_objectives182 as w
from scripts.modal_objectives182 import T,modal,m,digest,json,Path,time,a,s,work
NAME='taal-185-combined-retention'
ROOT=a.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
image=a.image.add_local_file(T/'later.json','/later183.json')
def check(c):
    assert c['source']==digest(__file__) and c['app']==NAME
    assert c['worker']==digest(w.__file__)
    w.check(dict(c,app=w.NAME,source=c['worker']))
    assert c['train']!='train'
    assert not set(c['recipe']['terms']) & {'swap','invariant'}
    if c['train'] in ('multi','fixed'):
        assert 'route' not in c['recipe']['terms']
@app.function(image=image,**dict(m.opts,max_containers=6,timeout=1550,gpu='A100-80GB'))
def run(c):
    check(c)
    t=time.monotonic()
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    assert digest('/later183.json')==c['data']
    ds=json.loads(Path('/later183.json').read_text())
    o=work(a.b.load(c['recipe']),c,ds,s.old.Tokenizer.from_file('/q3tok.json'),p,s.base.artifacts.commit,256)
    o['seconds']=time.monotonic()-t
    (p/'result.json').write_text(json.dumps(o,allow_nan=False))
    s.base.artifacts.commit()
    return o
