import pytest
from jaxtyping import Int
import torch
from tests.experiments.test_qwen_heads import fixture
from architectures.taal.gated_delta import GatedDeltaAdapter
from scripts.legacy.qwen_pilots.pilot_cache import cached, storage_bytes
from scripts.legacy.qwen_pilots.modal_gated_hybrid import p,config

@pytest.mark.parametrize('arm',['full','SW128','A','J','delta'])
def test_chunked(arm):
    torch.manual_seed(121)
    torch.set_num_threads(1)
    model,_,_=fixture('shared')
    mem={}
    if arm in ('A','J'):
        mem=p.build(model,dict(config(arm,42),layers=[0,1]))
    if arm=='delta':
        mem=torch.nn.ModuleDict({str(i):GatedDeltaAdapter(32,4) for i in range(2)})
        for m in mem.values():m.residual_gate.data.fill_(.2)
    ids: Int[torch.Tensor, "2 60"] = torch.randint(1,38,(2,60))
    cache={}
    window=100 if arm=='full' else 16
    left=0
    for end in [7,8,10,25,32,33,40,41,49,60]:
        out=cached(model,mem,ids[:,left:end],cache,window)
        ref=cached(model,mem,ids[:,:end],{},window) if arm=='delta' else p.logits(model,mem,ids[:,:end],window=window)
        torch.testing.assert_close(out,ref,atol=1e-5,rtol=1e-4)
        assert torch.equal(out.argmax(1),ref.argmax(1))
        if end==33:before=storage_bytes(cache)
        if end==49 and arm!='full':assert before==storage_bytes(cache)
        left=end
