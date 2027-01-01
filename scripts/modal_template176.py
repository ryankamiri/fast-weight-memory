"""Matched question template perturbation. No tuning."""
from scripts import modal_confirm173 as e
from scripts.modal_confirm173 import a,torch,json,s,m,modal,D,Path,time,digest
NAME='taal-176-templates'
ROOT=a.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
def check(c):
    assert c['source']==digest(__file__) and c['app']==NAME and c['name'].replace('-','').isalnum()
    a.check(c['recipe'])
def panels(ds,tok):
    out={}
    def encode(t):return tok.encode(t,add_special_tokens=False).ids
    for n in (1,4):
        for pre in ('for','of','assigned to'):
            rows=[]
            for r in ds['word1k'+str(n)]:
                q=tok.decode(r['q']).replace(' for ',' '+pre+' ')
                ids=encode(q)
                assert r['key'] in q and (ids==r['q'])==(pre=='for')
                rows.append(dict(r,q=ids))
            assert len(set(len(r['q']) for r in rows))==1
            out[f'word{n}-{pre}']=rows
    return out
@app.function(image=e.image,**dict(m.opts,max_containers=4))
def run(c):
    check(c)
    t=time.monotonic()
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    assert digest('/confirm173.json')==c['testhash']
    tok=s.old.Tokenizer.from_file('/q3tok.json')
    o=e.evaluate(a.b.load(c['recipe']),c,panels(json.loads(Path('/confirm173.json').read_text()),tok),tok)
    o.update(contract=c,seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    (p/'result.json').write_text(json.dumps(o,allow_nan=False))
    s.base.artifacts.commit()
    return o
