from jaxtyping import Float, Int
import json,pytest,torch
from tests.test_qwen_heads import fixture
from scripts.legacy.qwen_pilots import modal_architecture_pilots as w
from architectures.taal.qwen.head_memory import hidden,gradients

def test_panel():
    data=w.panel(w.base.Tokenizer.from_file(str(next(w.LOCAL.parent.glob("79_*/tokenizer/tokenizer.json")))),w.base.suite.TEMPLATE)
    assert len(w.schedule())==640
    assert [len(set(w.schedule()[:i])) for i in (128,320,640)]==[1,4,16]
    for rows in data.values():
        for (x,y),(u,v) in zip(rows[::2],rows[1::2]):
            assert x[:216]==u[:216] and y!=v
    assert w.digest(data)==json.loads((w.LOCAL/'panel.json').read_text())['digest']

@pytest.mark.parametrize('arm', w.ARMS)
def test_pilot(arm):
    torch.set_num_threads(1)
    m,_,_=fixture('shared')
    cfg=dict(w.recipe(arm),layers=[0,1])
    mem=w.build(m,cfg)
    ctrl=w.build(m,dict(w.recipe('A'),layers=[0,1]))
    for i in mem:torch.testing.assert_close(mem[i].a,ctrl[i].a)
    x: Int[torch.Tensor, "8 24"] = torch.randint(0,38,(8,24))
    if arm in 'ABCE':
        torch.testing.assert_close(w.logits(m,mem,x),m.lm_head(hidden(m,ctrl,x)[:,-1]))
    a=w.logits(m,mem,x,16)
    assert not torch.equal(a,w.logits(m,mem,x))
    q: Float[torch.Tensor, "2 24 16 4"] = torch.randn(2,24,16,4)
    k: Float[torch.Tensor, "2 24 8 4"] = torch.randn(2,24,8,4)
    u: Float[torch.Tensor, "2 24 32"] = torch.randn(2,24,32)
    r=mem["0"](u,q,k,k,16)
    k[:,16:]+=10
    torch.testing.assert_close(r,mem["0"](u,q,k,k,16))
    trace={}
    w.logits(m,mem,x,trace=trace)
    assert len(trace)==2
    rows=[(v.tolist(),i%2+1) for i,v in enumerate(x)]
    result=w.run(m,cfg,{s:rows for s in ('train','held','keys')},1,print,float('inf'))
    assert json.loads(json.dumps(result))['done']==1
    assert all(p.grad is None for p in m.parameters())

def test_dot():
    a,b=[torch.randn(2,1,4,4,requires_grad=True) for _ in range(2)]
    k,v=[torch.randn(2,1,5,4) for _ in range(2)]
    weight: Float[torch.Tensor, "2 1 5 1"] = torch.rand(2,1,5,1)
    loss=-(torch.nn.functional.silu(k@a)@b*v*weight).sum()
    torch.testing.assert_close(gradients(a,b,k,v,weight,True),torch.autograd.grad(loss,(a,b)))
