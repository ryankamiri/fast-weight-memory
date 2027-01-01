import json
import torch
import pytest
from scripts.legacy.qwen_pilots import modal_paired_aj as m
from tests.test_qwen_heads import fixture

def test_contracts():
    tok=m.p.base.Tokenizer.from_file(str(next(m.LOCAL.parent.glob('79_*/tokenizer/tokenizer.json'))))
    seen=set()
    for graph in range(4):
        d=m.panel(tok,m.p.base.suite.TEMPLATE,graph)
        assert len(d['train'])==48
        assert len(d['held'])==len(d['keys'])==(48 if not graph else 72)
        if graph==0:
            dev={tuple(x) for x,y in d['held']}
        else:
            assert not dev.intersection(tuple(x) for x,y in d['held'])
        seen.add(frozenset(tuple(x) for x,y in d['train']))
        for seed in ((316,) if not graph else (416,516)):
            plan=m.schedule(seed)
            assert len(plan)==1200
            for n,count in enumerate(m.PASSES,1):
                for j in range(n):
                    assert plan.count((n,j))==count
            for rate in m.RATES:
                for arm in 'AJ':
                    c=m.settings(arm,graph,seed,rate)
                    assert c['order']==m.p.digest(plan) and c['lr']==rate/10000
                    assert c['config']['kv']==c['config']['dual']==(arm=='J')
    assert len(seen)==4 and 18*m.TIMEOUT*m.RATE<19

@pytest.mark.parametrize('arm','AJ')
def test_resume(arm,tmp_path):
    torch.set_num_threads(1)
    model,_,_=fixture('shared')
    c=m.settings(arm,1,416,6)
    c['config']['layers']=[0,1]
    plan=[(1,0)]*2+[(2,1),(2,0)]
    c['order']=m.p.digest(plan)
    rows=[(u.tolist(),j%2+1) for j,u in enumerate(torch.randint(1,38,(16,16)))]
    data={s:rows for s in ('train','held','keys')}
    a,b=tmp_path/'full',tmp_path/'resumed'
    a.mkdir()
    b.mkdir()
    def run(path,k=None):
        return m.fit(model,data,c,path,lambda:None,pause=k,plan=plan)
    full=run(a)
    run(b,2)
    resumed=run(b)
    assert json.loads(json.dumps(resumed))['steps']==full['steps']
    for s in data:
        assert resumed['probes'][-1][s]==full['probes'][-1][s]
    def load(z):
        return torch.load(z/'latest.pt',weights_only=True)
    for k,t in load(a)['memory'].items():
        assert torch.equal(t,load(b)['memory'][k])
    assert all(x['step']==4 for x in load(b)['optimizer']['state'].values())
