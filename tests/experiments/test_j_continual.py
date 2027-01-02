import json
import torch
from scripts.legacy.qwen_pilots import modal_j_continual as m
from tests.experiments.test_qwen_heads import fixture

def test_continual(tmp_path):
    torch.set_num_threads(1)
    tok=m.p.base.Tokenizer.from_file(str(next(m.DIR.parent.glob('79_*/tokenizer/tokenizer.json'))))
    data=m.prev.panel(tok,m.p.base.suite.TEMPLATE,1)
    x,y=m.p.tensors(data,'cpu')['train']
    for ix in m.matched(data['train']):
        for j in (0,2):
            assert (x[ix[j]]!=x[ix[j+1]]).sum()==1 and y[ix[j]]==y[ix[j+1]]
            assert y[ix[j+4]]!=y[ix[j+5]]
    model,_,_=fixture("shared")
    cfg=dict(m.g.config("J",42),layers=[0,1])
    vals={v:i+1 for i,v in enumerate(sorted(set(y.tolist())))}
    def tiny(rows):
        return [([1]*4+[vals[r[34]],vals.get(r[51],9)]+[2]*10+[r[229]-30]*8,vals[t]) for r,t in rows]
    small={k:tiny(rows) for k,rows in data.items()}
    panels=m.p.tensors(small,'cpu')
    for arm in m.ARMS:
        mem=m.p.build(model,cfg)
        opt=torch.optim.AdamW(mem.parameters(),lr=.0006)
        out=tmp_path/arm
        out.mkdir()
        for n in (1,2):
            state=m.fit(model,mem,opt,small,panels,dict(name=arm),out,lambda:None,n,0)
            json.dumps(state,allow_nan=False)
    assert all(m.replay_step(i,[1]*8,True)>=8 for i in range(288,384))
    assert m.replay_step(193,[0,99999]+[0]*6,True)==1
    batch=panels['held']
    short={k:tuple(z[:8] for z in panels[k]) for k in ('train','held')}
    json.dumps(m.credit(model,mem,short,16,(0,8)),allow_nan=False)
    rows=m.cross(model,mem,tuple(z[[0,1,8,9]] for z in batch),16)
    assert len(rows)==2
    json.dumps(rows,allow_nan=False)
