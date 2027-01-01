"""Frozen 156 retrieval and 155 location specialists at longer contexts."""
from scripts import modal_hill156 as m
from scripts.modal_hill156 import s,h,json,modal,time,Path
NAME='taal-157-length'
DIR=h.DIR.parent/'157_length'
ROOT=h.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
image=h.image.add_local_file(DIR/'long.json','/long157.json')
def panel(c,data):
    return {k:v for k,v in data.items() if k.endswith('-'+str(c['length'])+'k') and k.startswith('niah')==(c['arm']=='A')}
def validate(c):
    assert c['final'] and c['steps']==0 and c['limit']==10 and c['length'] in (8,16)
    assert c['source']==s.base.digest(__file__) and c['worker']==s.base.digest(m.__file__) and c['base']==s.base.digest(h.__file__)
    assert c['policy']=='full' or (c['arm']=='A' and c['code']=='random') or (c['arm']=='C' and c['adaptive'])
def evaluate(model,c,tok,data,small=False):
    mem,opt,recipe=m.init(model,c,small)
    m.g.b.offsets=m.offsets
    m.u.generate=m.generate
    return h.evaluate(model,mem,recipe,c,tok,data)
@app.function(image=image,**m.opts)
def verify(c):
    start=time.monotonic()
    validate(c)
    src=Path('/long157.json')
    assert s.base.digest(src)==c['data']
    data=panel(c,json.loads(src.read_text()))
    model=m.u.load_model().eval().requires_grad_(False)
    tok=s.old.Tokenizer.from_file('/q3tok.json')
    answers=evaluate(model,c,tok,data)
    obj=dict(contract=c,logs=[],answers=answers,seconds=time.monotonic()-start)
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
