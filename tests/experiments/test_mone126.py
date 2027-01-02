from jaxtyping import Float, Int
import torch
import torch.nn.functional as F
from tests.experiments.test_qwen_heads import fixture
from scripts.legacy.qwen_pilots import modal_mone126 as s
m=s.m

def test_equation():
    torch.manual_seed(12)
    w=tuple(torch.randn(2,4,8,8,dtype=torch.double,requires_grad=True) for _ in range(3))
    mu=tuple(torch.randn_like(t) for t in w)
    k,v=[torch.randn(2,4,7,8,dtype=torch.double) for _ in range(2)]
    eta: Float[torch.Tensor, "2 4 7 1"] = torch.rand(2,4,7,1,dtype=torch.double)
    beta: Float[torch.Tensor, "2 4 1 1"] = torch.rand(2,4,1,1,dtype=torch.double)
    grad=torch.autograd.grad(-(m.read(k,w)*v*eta).sum()/7,w)
    new,velocity=m.step(w,mu,k,v,eta,beta)
    for i in range(3):
        torch.testing.assert_close(velocity[i],mu[i]*beta-grad[i])
        torch.testing.assert_close(new[i],F.normalize(w[i]+velocity[i],dim=-2))

def test_learning(tmp_path):
    torch.set_num_threads(1)
    model,_,_=fixture('shared')
    mem=m.build(model,617)
    opt=s.optim(mem)
    x: Int[torch.Tensor, "8 24"] = torch.randint(1,38,(8,24))
    y: Int[torch.Tensor, "8"] = torch.arange(1,9)
    for i in (1,2):
        s.update(model,mem,opt,x,y,i,16)
    assert all(t.grad is not None and t.grad.isfinite().all() for t in mem.parameters())
    assert all(t.grad is None for t in model.parameters())
    v=s.pairs(model,mem,(x,y),16)
    path=tmp_path/'latest.pt'
    s.old.g.save(path,mem,opt,dict(contract={},steps=[1,2]))
    fresh=m.build(model,717)
    op=s.optim(fresh)
    s.old.g.restore(path,fresh,op,{})
    assert v==s.pairs(model,fresh,(x,y),16)
    states=m.encode(model,mem,x[:,:16],8)
    assert all(torch.isfinite(t).all() for w,mu in states for t in w+mu)
    z=m.answer(model,mem,x[:,16:],states)
    z.sum().backward()
    assert mem[0].decay.weight.grad.abs().max()>0
    assert torch.equal(z,m.answer(model,mem,x[:,16:],states))
    assert not torch.equal(z,m.answer(model,mem,x[:,16:],m.encode(model,mem,x[:,:16].flip(1),8)))
    class Tok:
        def encode(self,*args,**kwargs):return type('Tokens',(),dict(ids=[39]))
        def decode(self,ids):return '1234567'
    rows=[[v.tolist()+[39,2],'1234567'] for v in x[:2]]
    assert all(z['correct'] for z in s.generate(model,mem,rows,Tok()))
