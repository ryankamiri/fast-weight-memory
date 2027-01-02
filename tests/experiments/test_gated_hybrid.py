import json
from jaxtyping import Int
import torch
import pytest
from tests.experiments.test_qwen_heads import fixture
from scripts.legacy.qwen_pilots import modal_gated_hybrid as g

def test_recipe():
    tok=g.p.base.Tokenizer.from_file(str(next(g.LOCAL.parent.glob('79_*/tokenizer/tokenizer.json'))))
    data=g.p.panel(tok,g.p.base.suite.TEMPLATE,g.CYCLE)
    assert [len(data[k]) for k in ['train','held','keys']]==[48,72,72]
    for rows in data.values():
        for (x,y),(u,v) in zip(rows[::2],rows[1::2]):
            assert [i for i,(a,b) in enumerate(zip(x,u)) if a!=b]==[229,246]
            assert x[229]==x[246] and x[229]!=u[229] and y!=v
    for arm in 'ADJ':
        for seed in g.SEEDS:
            c=g.config(arm,seed)
            assert c['layers']==[12,18,24] and c['kv']==(arm!='A') and c['dual']==(arm=='J')
            assert not c['dot'] and not c['rank']

def test_streak():
    assert g.transition(1,12,2,3,12)['streak']==0
    assert g.transition(1,12,2,4,12)==dict(stage=2,passes=0,streak=0,terminal='')
    assert g.transition(6,12,2,24,820)['terminal']=='mastered'
    assert g.transition(2,160,1,8,400)['terminal']=='stage_cap'
    assert g.transition(6,12,1,24,1440)['terminal']=='step_cap'

@pytest.mark.parametrize('arm','ADJ')
def test_resume(arm,tmp_path):
    torch.set_num_threads(1)
    model,_,_=fixture('shared')
    cfg=dict(g.config(arm,42),layers=[0,1])
    contract=dict(config=cfg)
    mem=g.p.build(model,cfg)
    assert mem['0'].additive==(arm!='D')
    x: Int[torch.Tensor, "8 16"] = torch.randint(1,38,(8,16))
    rows=[(u.tolist(),j%2+1) for j,u in enumerate(x)]
    data={s:rows for s in ('train','held','keys')}
    a,b=tmp_path/'full',tmp_path/'resumed'
    a.mkdir()
    b.mkdir()
    full=g.fit(model,data,contract,a,lambda:None,pause=8)
    g.fit(model,data,contract,b,lambda:None,pause=4)
    resumed=g.fit(model,data,contract,b,lambda:None,pause=8)
    assert json.loads(json.dumps(resumed))['steps']==full['steps']
    assert resumed['probes'][-1]['train']==full['probes'][-1]['train']
    load=lambda z:torch.load(z/'latest.pt',weights_only=True)
    for k,t in load(a)['memory'].items():assert torch.equal(t,load(b)['memory'][k])
    assert all(x['step']==8 for x in load(b)['optimizer']['state'].values())
