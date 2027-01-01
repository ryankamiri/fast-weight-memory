import json, time
from pathlib import Path
import pytest
from jaxtyping import Float, Int
import torch
from tests.test_address_alignment import tiny
from architectures.taal.qwen.configuration import TaalQwen3Config
from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from architectures.taal.qwen.head_memory import gradients, hidden, make_memories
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
    c = TaalQwen3Config(
        vocab_size=40,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=4,
        memory_dim=4,
        memory_depth=2,
        memory_chunk_size=8,
        memory_conv_kernel_size=4,
        num_persistent_tokens=8,
        working_memory_size=16,
        eos_token_id=39,
        execution_precision="fp32",
        memory_max_write_grad_norm=1.0,
    )
    return TaalQwen3ForCausalLM(c).eval(), cs, cfg


def test_gradient():
    a: Float[torch.Tensor, "2 3 4 4"]
    b: Float[torch.Tensor, "2 3 4 4"]
    a, b = [torch.randn(2, 3, 4, 4, requires_grad=True) for _ in range(2)]
    k: Float[torch.Tensor, "2 3 8 4"]
    v: Float[torch.Tensor, "2 3 8 4"]
    k, v = torch.randn(2, 2, 3, 8, 4)
    s: Float[torch.Tensor, "2 3 8 1"] = torch.rand(2, 3, 8, 1)
    loss = ((torch.nn.functional.silu(k @ a) @ b - v).square() * s).sum() / 4
    torch.testing.assert_close(
        gradients(a, b, k, v, s), torch.autograd.grad(loss, (a, b))
    )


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
def test_causal(arm):
    m, cs, cfg = fixture(arm)
    mem = make_memories(m, cfg)
    ids: Int[torch.Tensor, "2 33"] = torch.randint(1, 38, (2, 33))
    full = hidden(m, mem, ids, 16)
    for end in (7, 8, 9, 16, 29):
        torch.testing.assert_close(
            hidden(m, mem, ids[:1, :end], 16), full[:1, :end], atol=1e-5, rtol=1e-5
        )
    for layer in mem.values():
        layer.gate.data.zero_()
    for layer in m.model.layers:
        layer.taal.residual_gate.data.zero_()
    torch.testing.assert_close(
        m.lm_head(hidden(m, mem, ids, 16)[:, -1]),
        m(ids, logits_to_keep=1).logits[:, -1],
        atol=1e-5,
        rtol=1e-5,
    )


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
