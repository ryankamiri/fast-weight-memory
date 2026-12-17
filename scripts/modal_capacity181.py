"""Study 181. Match the dynamic state size of two banks with one wider SiLU MLP."""
from scripts import modal_confirm173 as e
from scripts.modal_confirm173 import a,torch,json,s,h,m,modal,D,Path,time,digest
NAME='taal-181-bank-capacity'
ROOT=a.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
image=a.image.add_local_file(D/'pairhold.json','/pairs178.json').add_local_file(D/'binding.json','/binding174.json')
from torch.nn import functional as F
from unittest.mock import patch
from contextlib import ExitStack

class WideWeights(torch.nn.ParameterList):
    def unbind(self):
        return tuple(self)

def wide_recall(layer,u,q,w,route,c):
    assert route is None and c['banks']==1 and c['norm']
    q=layer.address(q+layer.lora[0](u),0)
    ref=a.read(q,tuple(F.normalize(t,dim=-2) for t in layer.initial))
    z=F.rms_norm(a.read(q,w)-ref,(layer.w,),eps=1e-12)
    return (z.transpose(1,2)*F.silu(layer.gate(u)).unsqueeze(-1)).flatten(2)

def widen(mem,opt):
    for l in mem:
        old=l.initial
        x,y=old.detach().unbind()
        # Add independent hidden units with the same marginal initialization.
        xx=torch.cat((x,F.normalize(torch.randn_like(x),dim=-2)),dim=-1)
        yy=torch.cat((y,F.normalize(torch.randn_like(y),dim=-2)),dim=-2)
        del l.initial
        l.initial=WideWeights([torch.nn.Parameter(xx),torch.nn.Parameter(F.normalize(yy,dim=-2))])
        assert sum(t.numel() for t in l.initial)==2*old.numel()
        for g in opt.param_groups:
            g['params']=[v for t in g['params'] for v in (list(l.initial) if t is old else [t])]
        assert all(any(t is p for g in opt.param_groups for p in g['params']) for t in l.initial)

def check(c):
    r=c['recipe']
    assert r['chunk'] in (128,256,512) and r['width']==0 and r['path']=='neural' and r['banks'] in (1,2)
    assert r['chunk']==512 and (not r['wide'] or (r['banks']==1 and r['mlp']=='silu'))
    assert r['contrast']==(r['mlp']=='swiglu')
    a.check(dict(r,chunk=128) if r['chunk']==256 else r)
    assert c['source']==digest(__file__) and c['app']==NAME and c['name'].replace('-','').isalnum()
    assert c['cell'] in ('k2v4','k2v64','k96v4','k96v64')
def work(model,c,ds,tok,p,commit,steps):
    with ExitStack() as stack:
        if c['recipe']['wide']:
            stack.enter_context(patch.object(a,'recall',wide_recall))
        return fit(model,c,ds,tok,p,commit,steps)

def fit(model,c,ds,tok,p,commit,steps):
    mem,opt,logs=e.init(model,c)
    r=c['recipe']
    if r['wide']:
        widen(mem,opt)
    state=sum(t.numel() for l in mem for t in l.initial)*r['banks']
    trained=sum(t.numel() for t in mem.parameters() if t.requires_grad)
    assert all(l.cfg['route']==(r['banks']==2) for l in mem)
    if r['banks']==1:
        assert not any(t.requires_grad for t in mem[0].routing.parameters())
        assert s.bank.mix(mem,model.model.embed_tokens(a.tensors(model,ds['train'][:1])[1]),False) is None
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
    for k in ['paired','renamed','held']:
        answers[k]=a.test(model,mem,r,tok,ds[k])
    with torch.no_grad():
      for panel in ('paired','held'):
        z=answers[panel]
        for j in range(0,len(ds[panel]),4):
            rows=ds[panel][j:j+4]
            x,q,_=a.tensors(model,rows)
            mat,banks,cache=a.encode(model,mem,r,x)
            for key,w in [('off',None),('donor',[tuple(t.roll(2,0) for t in states) if states else None for states in banks]),('unwritten',[tuple((t[None,None].expand(4,2,*t.shape) if r['banks']==2 else t[None].expand(4,*t.shape)) for t in l.initial.unbind()) if l.active else None for l in mem])]:
                z.setdefault(key,[]).extend(a.generate(model,mem,r,tok,(mat,w,cache),q,rows))
            if r['banks']==2 and panel=='held':
                for mode in ['uniform','flip']:
                    with patch.dict(mem[0].cfg,ablation=mode):
                        z.setdefault(mode,[]).extend(a.generate(model,mem,r,tok,(mat,banks,cache),q,rows))
    return dict(contract=c,logs=logs,checks=checks,answers=answers,state=state,trained=trained)
@app.function(image=image,**dict(m.opts,max_containers=12,timeout=900))
def run(c):
    check(c)
    t=time.monotonic()
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    assert digest('/binding174.json')==c['data']
    assert digest('/pairs178.json')==c['hold']
    ds=json.loads(Path('/binding174.json').read_text())[c['cell']]
    ds['held']=json.loads(Path('/pairs178.json').read_text())['wordbind512']
    o=work(a.b.load(c['recipe']),c,ds,s.old.Tokenizer.from_file('/q3tok.json'),p,s.base.artifacts.commit,256)
    o['seconds']=time.monotonic()-t
    (p/'result.json').write_text(json.dumps(o,allow_nan=False))
    s.base.artifacts.commit()
    return o
