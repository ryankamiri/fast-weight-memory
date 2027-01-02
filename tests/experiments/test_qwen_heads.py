import json, time
from pathlib import Path
import pytest
from jaxtyping import Float
import torch
from tests.experiments.test_address_alignment import tiny
from tests.taal_fixtures import head_model
from architectures.taal.qwen.head_memory import make_memories
import scripts.modal_qwen_heads as w


def fixture(arm):
    _, cs = tiny()
    cfg = dict(
        w.recipe(arm),
        steps=2,
        milestones=[1, 2],
        layers_zero_based=[0, 1],
        kv_window=16,
    )
    return head_model(), cs, cfg


@pytest.mark.parametrize("arm", w.ARMS)
def test_fit(arm, tmp_path):
    m, cs, cfg = fixture(arm)
    before = {k: t.clone() for k, t in m.state_dict().items()}
    log = []
    result = w.fit(m, cs, cfg, tmp_path, time.time(), lambda **x: log.append(x))
    assert result["target_reached"] and all(
        torch.equal(t, before[k]) for k, t in m.state_dict().items()
    )
    saved = torch.load(tmp_path / "memory.pt", weights_only=True)
    mem = make_memories(m, cfg)
    mem.load_state_dict(saved["memory"])
    assert (
        w.evaluate(m, mem, cs, "test", cfg)
        == json.loads((tmp_path / "results.json").read_text())["final"]["test"]
    )
    assert len(torch.load(tmp_path / "traces.pt", weights_only=True)) == 6
    assert sum("weight_changes" in x for x in log) == 2


@pytest.mark.parametrize("arm", w.ARMS)
def test_real_prompt_dimensions(arm):
    from types import SimpleNamespace
    from architectures.taal.qwen.head_memory import HeadMemory

    torch.set_num_threads(2)
    cfg = w.recipe(arm)
    cs = w.select(
        json.loads(
            next(
                Path("experiment_results/taal").glob("81_*/dataset/contexts.json")
            ).read_text()
        )
    )
    t = len(cs[0]["questions"][0]["prompt_input_ids"])
    assert t == 253 and cfg["steps"] == 96
    m = HeadMemory(
        SimpleNamespace(
            head_dim=128,
            num_key_value_heads=8,
            num_attention_heads=16,
            hidden_size=1024,
        ),
        arm,
    )
    assert m.banks == cfg["banks"]
    x: Float[torch.Tensor, "1 t 1024"] = torch.randn(1, t, 1024)
    q: Float[torch.Tensor, "1 t 16 128"] = torch.randn(1, t, 16, 128)
    k: Float[torch.Tensor, "1 t 8 128"]
    v: Float[torch.Tensor, "1 t 8 128"]
    k, v = torch.randn(2, 1, t, 8, 128)
    y = m(x, q, k, v)
    assert y.shape == q.shape
    (y[:, -1] * m.gate.tanh()).square().mean().backward()
    assert all(
        p.grad.isfinite().all() and p.grad.abs().max() > 0 for p in m.parameters()
    )
    # k at the last token of chunk 1 cannot affect a shifted write until chunk 2.
    k[:, 7].neg_()
    diff = (m(x, q, k, v) - y).abs().amax((0, 2, 3))
    assert int(torch.nonzero(diff > 1e-6)[0]) == (15 if arm == "shifted" else 7)
