from jaxtyping import Float, Int
import torch
import pytest
from scripts.legacy.qwen_pilots import modal_j_forks as m
from tests.experiments.test_qwen_heads import fixture

def test_data():
    tok=m.p.base.Tokenizer.from_file(str(next(m.LOCAL.parent.glob('79_*/tokenizer/tokenizer.json'))))
    x,y=[m.panel(tok,m.p.base.suite.TEMPLATE,i) for i in (1,2)]
    for key in x:
        if key!='train':assert x[key]==y[key]
    assert x['train'][:64]==y['train'][:64]
    for a,b in zip(x['held'],x['paraphrase']):
        assert a[1]==b[1] and a[0][:216]==b[0][:216] and a!=b
    for s in m.SEEDS:
        assert len(m.schedule(s))==384
        assert all(m.schedule(s).count(i)==32 for i in range(12))
    q: Float[torch.Tensor, "4 32 128"] = torch.randn(4,32,128)
    r=m.perturb(q,torch.Generator())
    assert torch.allclose(r.norm(dim=-1),q.norm(dim=-1))
    assert torch.allclose(torch.cosine_similarity(q,r,-1),torch.full((4,32),.95))

@pytest.mark.parametrize('arm',list(m.ARMS))
def test_forks(tmp_path,arm):
    torch.set_num_threads(1)
    model,_,_=fixture('shared')
    cfg=dict(m.g.config('J',42),layers=[0,1])
    parent=dict(config=cfg)
    mem=m.p.build(model,cfg)
    opt=torch.optim.AdamW(mem.parameters(),lr=.0006)
    x: Int[torch.Tensor, "8 16"] = torch.randint(1,38,(8,16))
    y: Int[torch.Tensor, "8"] = torch.tensor([1,2]*4)
    m.p.update(model,mem,opt,(x,y))
    file=tmp_path/'parent.pt'
    m.g.save(file,mem,opt,dict(steps=[1],contract=parent))
    sha=m.p.file_sha256(file)
    c=m.contract(arm,818,'test','test')
    init,_=m.init(model,c,file,parent,1,8)
    init.eval()
    assert torch.equal(m.p.logits(model,mem,x),m.p.logits(model,init,x))
    rows=list(zip(x.tolist(),y.tolist()))
    data=dict(train=rows*12,held=rows,first=rows,keys=rows,paraphrase=rows)
    def run(tag,stop=None):
        out=tmp_path/tag
        out.mkdir(exist_ok=True)
        return m.fit(model,data,c,file,parent,out,lambda:None,1,8,3,stop)
    full=run('full')
    run('resumed',1)
    resumed=run('resumed')
    assert full==resumed and sha==m.p.file_sha256(file)
    ck=torch.load(tmp_path/'full/latest.pt',weights_only=True)
    assert any(k.endswith('address') and v.abs().max()>0 for k,v in ck['memory'].items())==c['mapped']
