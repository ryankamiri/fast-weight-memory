"""Separate selection of familiar values from generalization to new keys."""
from scripts import modal_confirm173 as e
from scripts.modal_confirm173 import a,torch,json,s,h,m,modal,D,Path,time,digest
NAME='taal-174-binding'
ROOT=a.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
image=a.image.add_local_file(D/'binding.json','/binding174.json')
def check(c):
    a.check(c['recipe'])
    assert c['source']==digest(__file__) and c['app']==NAME and c['name'].replace('-','').isalnum()
    assert c['cell'] in ('k2v4','k2v64','k96v4','k96v64')
def work(model,c,ds,tok,p,commit,steps):
    mem,opt,logs=e.init(model,c)
    r=c['recipe']
    checks={}
    for i in range(steps):
        rows=ds['train'][4*i:4*i+4]
        logs.append(a.learn(model,mem,opt,r,rows,i+1,True))
        if i+1 in (128,steps):
            checks[str(i+1)]=h.save(p,c,mem,opt,logs,checks.copy())
            commit()
            ck=p/f'step{i+1}.pt'
            assert digest(ck)==checks[str(i+1)] and h.restore(ck,c,mem,opt)[0]==logs
    answers={}
    for k in ['paired','renamed']:
        answers[k]=a.test(model,mem,r,tok,ds[k])
    with torch.no_grad():
        z=answers['paired']
        for j in range(0,len(ds['paired']),4):
            rows=ds['paired'][j:j+4]
            x,q,_=a.tensors(model,rows)
            mat,banks,cache=a.encode(model,mem,r,x)
            for key,w in [('off',None),('donor',[tuple(t.roll(2,0) for t in states) for states in banks]),('unwritten',[tuple(t[None,None].expand(4,2,*t.shape) for t in l.initial.unbind()) for l in mem])]:
                z.setdefault(key,[]).extend(a.generate(model,mem,r,tok,(mat,w,cache),q,rows))
    return dict(contract=c,logs=logs,checks=checks,answers=answers)
@app.function(image=image,**dict(m.opts,max_containers=4))
def run(c):
    check(c)
    t=time.monotonic()
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    assert digest('/binding174.json')==c['data']
    o=work(a.b.load(c['recipe']),c,json.loads(Path('/binding174.json').read_text())[c['cell']],s.old.Tokenizer.from_file('/q3tok.json'),p,s.base.artifacts.commit,256)
    o['seconds']=time.monotonic()-t
    (p/'result.json').write_text(json.dumps(o,allow_nan=False))
    s.base.artifacts.commit()
    return o
