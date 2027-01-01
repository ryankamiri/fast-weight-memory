"""Frozen two-key checkpoints. Add distractors without changing the target."""
from scripts import modal_retention183 as u
from scripts.modal_retention183 import w,a,s,T,time,m,json,Path,modal,digest
from scripts.modal_objectives182 import e,h,torch,patch,inference,add_heads
NAME='taal-184-frozen-count'
ROOT=u.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
image=u.image.add_local_file(T/'familiar.json','/familiar184.json')
def check(c):
    assert c['source']==digest(__file__) and c['app']==NAME
    assert c['parent']['recipe']==c['recipe']
    u.check(c['parent'])
def evaluate(c,model,mem,data,tok):
    answers={}
    with patch.object(a,'logits',inference),torch.no_grad():
        for panel in c['eval']:
            z=answers[panel]={'native':[]}
            for i in range(0,len(data[panel]),4):
                rows=data[panel][i:i+4]
                x,q,y=a.tensors(model,rows)
                st=a.encode(model,mem,c['recipe'],x)
                z['native'].extend(a.generate(model,mem,c['recipe'],tok,st,q,rows))
    return answers
@app.function(image=image,**dict(m.opts,max_containers=3,timeout=600))
def run(c):
    check(c)
    t=time.monotonic()
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    assert digest('/familiar184.json')==c['data']
    ds=json.loads(Path('/familiar184.json').read_bytes())
    parent=c['parent']
    model=a.b.load(c['recipe'])
    mem,opt,_=e.init(model,parent)
    add_heads(model,mem,opt,c['recipe'])
    ck=u.ROOT/parent['name']/'step256.pt'
    assert digest(ck)==c['sha']
    logs,_=h.restore(ck,parent,mem,opt)
    assert len(logs)==256
    ans=evaluate(c,model,mem,ds,s.old.Tokenizer.from_file('/q3tok.json'))
    o=dict(contract=c,answers=ans,seconds=time.monotonic()-t)
    (p/'result.json').write_text(json.dumps(o,allow_nan=False))
    s.base.artifacts.commit()
    return o
