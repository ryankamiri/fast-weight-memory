import json
import torch
import pytest
from scripts.legacy.qwen_pilots import modal_partner_graphs as m
from tests.test_qwen_heads import fixture

def test_graphs():
    tok=m.p.base.Tokenizer.from_file(str(next(m.LOCAL.parent.glob('79_*/tokenizer/tokenizer.json'))))
    dev,b,t=[m.panel(tok,m.p.base.suite.TEMPLATE,i) for i in range(3)]
    assert m.p.digest(dev)==json.loads((m.prev.LOCAL/'manifest.json').read_text())['panels'][0]
    assert b['train'][:64]==t['train'][:64] and b['train'][64:]!=t['train'][64:]
    for split in ('held','keys'):
        assert b[split]==t[split] and len(b[split])==112
        assert not set(tuple(x) for x,y in b[split]) & set(tuple(x) for x,y in dev[split])
    for r in m.RATES:
        assert m.settings('D',0,316,r)['config']['kv']
    for seed in m.SEEDS:
        plan=m.schedule(seed)
        assert len(plan)==1200
        for graph,edges in m.EDGES.items():
            assert all(sum(i in e for e in edges)==3 for i in range(8))
            assert sum((m.ORDER.index(i)-m.ORDER.index(j))%2==0 for i,j in edges)==(0 if graph==1 else 2)
            for a,r in [('A',3),('D',1),('J',6)]:
                c=m.settings(a,graph,seed,r)
                assert c['order']==m.p.digest(plan)
                assert c['config']['kv']==(a!='A') and c['config']['dual']==(a=='J')
        assert sorted(i for n,j in plan for i in m.EDGES[1][j])==sorted(i for n,j in plan for i in m.EDGES[2][j])
    assert 15*m.RATE*m.TIMEOUT<16
@pytest.mark.parametrize('arm','ADJ')
def test_resume(arm,tmp_path):
    torch.set_num_threads(1)
    model,_,_=fixture('shared')
    c=m.settings(arm,1,617,3 if arm=='A' else 6)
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
