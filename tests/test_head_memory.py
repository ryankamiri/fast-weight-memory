"""Memory-head math and causal behavior without archived workers or datasets."""

import pytest
import torch
from jaxtyping import Float, Int

from architectures.taal.qwen.head_memory import HeadMemory, gradients, hidden, make_memories
from tests.taal_fixtures import head_model


@pytest.fixture(autouse=True)
def seeded_heads():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        yield


@pytest.mark.parametrize("dot", [False, True], ids=["mse", "dot"])
@pytest.mark.parametrize("heads, shared", [(1, False), (3, False), (3, True)])
def test_write_gradient_matches_autograd(dot, heads, shared):
    # Non-square projections expose transposes that a square test can miss.
    a: Float[torch.Tensor, "2 H 4 7"] = torch.randn(2, heads, 4, 7, requires_grad=True)
    b: Float[torch.Tensor, "2 H 7 4"] = torch.randn(2, heads, 7, 4, requires_grad=True)
    k: Float[torch.Tensor, "2 H 8 4"]
    v: Float[torch.Tensor, "2 H 8 4"]
    k, v = torch.randn(2, 2, heads, 8, 4)
    weight: Float[torch.Tensor, "2 #H 8 1"] = torch.rand(2, 1 if shared else heads, 8, 1)
    weight[0] = 0
    prediction: Float[torch.Tensor, "2 H 8 4"] = torch.nn.functional.silu(k @ a) @ b
    loss = -prediction * v if dot else (prediction - v).square() / v.size(-1)
    expected = torch.autograd.grad((loss * weight).sum(), (a, b))
    actual = gradients(a, b, k, v, weight, dot)
    torch.testing.assert_close(actual, expected)
    assert all(torch.count_nonzero(grad[0]) == 0 for grad in actual)


@pytest.mark.parametrize("arm", ["shared", "per-head", "shifted"])
def test_causal(arm):
    m = head_model()
    mem = make_memories(m, {"arm": arm, "layers_zero_based": [0, 1]})
    ids: Int[torch.Tensor, "2 33"] = torch.randint(1, 38, (2, 33))
    full = hidden(m, mem, ids, 16)
    for end in (7, 8, 9, 16, 29):
        torch.testing.assert_close(hidden(m, mem, ids[:1, :end], 16), full[:1, :end], atol=1e-5, rtol=1e-5)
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


@pytest.mark.parametrize("arm", ["shared", "per-head", "shifted"])
def test_freeze_between_chunk_boundaries_discards_only_later_writes(arm):
    memory = HeadMemory(head_model().config, arm)
    x: Float[torch.Tensor, "2 19 32"] = torch.randn(2, 19, 32)
    q: Float[torch.Tensor, "2 19 16 4"] = torch.randn(2, 19, 16, 4)
    k: Float[torch.Tensor, "2 19 8 4"]
    v: Float[torch.Tensor, "2 19 8 4"]
    k, v = torch.randn(2, 2, 19, 8, 4)
    frozen = memory(x, q, k, v, freeze_at=8)
    torch.testing.assert_close(memory(x, q, k, v, freeze_at=15), frozen)
    v[:, 8:] += 2
    torch.testing.assert_close(memory(x, q, k, v, freeze_at=8), frozen)
    updated = memory(x, q, k, v)
    torch.testing.assert_close(updated[:, :15], frozen[:, :15])
    assert not torch.allclose(updated[:, 15:], frozen[:, 15:])
