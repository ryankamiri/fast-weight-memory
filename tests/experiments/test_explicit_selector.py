import copy,json,time
from jaxtyping import Float
import torch
from tests.experiments.test_fixed_readout import fixture
from evaluation.legacy.taal.fixed_readout import query_logits,bank_digest
from evaluation.legacy.taal.explicit_selector import logits,configure,SelectorConvs
from scripts.modal_explicit_selector import train_loop,evaluate,recipe


def test_natural_parity_and_selector_independence():
    model,cs,bank=fixture();before=bank_digest(bank)
    expected=query_logits(model,bank,cs,[(0,0),(0,1)])
    actual=logits(model,bank,cs,[(0,0),(0,1)],'natural')
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    configure(model,'explicit')
    memory=model.model.layers[0].taal.neural_memory
    inputs: Float[torch.Tensor, "2 4 D"] = torch.randn(2,4,memory.config.dim)
    with SelectorConvs(model,torch.tensor([0,1])):
        a,h=memory.query_conv(inputs,None);b,_=memory.query_conv(inputs*10,None)
        torch.testing.assert_close(a,b,atol=0,rtol=0)
        assert not torch.equal(a[0],a[1])
    for flip in (False,True):assert torch.isfinite(logits(model,bank,cs,[(0,0),(0,1)],'explicit',flip)).all()
    assert bank_digest(bank)==before


def test_both_arm_training_and_artifacts(tmp_path):
    original,cs,bank=fixture();contexts=[];states=[]
    for split in ('train','val','test'):
        for i,c in enumerate(cs):
            row=copy.deepcopy(c);row.update(id=f'{split}-{i}',split=split,family=split,labels=[i,1-i]);contexts.append(row);states.append(copy.deepcopy(bank[i]))
    digest=bank_digest(states)
    for arm in ('natural','explicit'):
        model=copy.deepcopy(original);old={n:p.clone() for n,p in model.named_parameters()}
        out=tmp_path/arm;out.mkdir();progress=[]
        result=train_loop(model,states,contexts,arm,out,progress.append,time.time()+60,max_steps=4)
        assert result['steps']==4
        assert all(torch.equal(old[n],p) for n,p in model.named_parameters() if n in old and not p.requires_grad)
        history=json.loads((out/'training-history.json').read_text())
        assert all(h['preclip_gradient_norm']>0 and h['parameter_delta']>0 for h in history)
        if arm=='explicit':assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.selector_queries)
        assert (out/'reader-final.safetensors').exists()
        score=evaluate(model,states,contexts,'test',arm,flip=arm=='explicit')
        assert len(score['tokens'])==4
        assert bank_digest(states)==digest
    assert recipe('natural')['steps']==recipe('explicit')['steps']==128
