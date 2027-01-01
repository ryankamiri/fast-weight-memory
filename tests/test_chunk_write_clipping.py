"""Chunk commit clipping must be independent of prefill/decode segmentation."""
import copy
from types import MethodType
import unittest

from jaxtyping import Bool, Float, Int
import torch

from architectures.titans.configuration import NeuralMemoryConfig
from architectures.titans.neural_memory import NeuralMemory
from test_neural_memory import always_vmap_chunk_gradient
from test_taal_minibatch import memory_tensors
from test_taal_qwen_causal_lm import TaalQwen3CausalLMTests
from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM


class ChunkWriteClippingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(61)

    def test_streamed_autograd_matches_full_explicit_forward_and_backward(self):
        for B in (1, 2):
            for C in (1, 4, 8):
                for depth in (1, 3):
                    with self.subTest(B=B, C=C, depth=depth):
                        memory = NeuralMemory(NeuralMemoryConfig(
                            dim=4, depth=depth, chunk_size=C, conv_kernel_size=3,
                            max_write_grad_norm=1e-5)).train()
                        memory.memory_mlp.requires_grad_(False)
                        reference = copy.deepcopy(memory)
                        reference._chunk_gradient = MethodType(always_vmap_chunk_gradient, reference)
                        x: Float[torch.Tensor, "B 2*C+3 4"] = torch.randn(B, 2 * C + 3, 4, requires_grad=True)
                        y: Float[torch.Tensor, "B 2*C+3 4"] = x.detach().clone().requires_grad_(True)
                        mask: Bool[torch.Tensor, "B S"] = torch.ones(B, x.shape[1], dtype=torch.bool)
                        mask[:, 1::3] = False
                        if B == 2:
                            mask[1] = False  # A zero-write lane must have finite derivatives.
                        actual, state = memory(x, write_mask=mask)
                        expected, other = [], None
                        for i in range(x.shape[1]):
                            part, other = reference(y[:, i:i+1], state=other, write_mask=mask[:, i:i+1])
                            expected.append(part)
                        torch.testing.assert_close(actual, torch.cat(expected, dim=1))
                        for name, value in memory_tensors(state).items():
                            torch.testing.assert_close(value, memory_tensors(other)[name])
                        actual.square().mean().backward()
                        torch.cat(expected, dim=1).square().mean().backward()
                        torch.testing.assert_close(x.grad, y.grad, atol=2e-6, rtol=2e-4)
                        for (name, parameter), (_, oracle) in zip(memory.named_parameters(), reference.named_parameters()):
                            if parameter.grad is not None:
                                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                                torch.testing.assert_close(parameter.grad, oracle.grad, atol=2e-6, rtol=2e-4)

    def test_commit_bounds_joint_gradient_and_keeps_raw_token_proposals(self):
        for C in (4, 8):
            memory = NeuralMemory(NeuralMemoryConfig(dim=4, depth=2, chunk_size=C,
                initial_momentum=0.5, max_write_grad_norm=0.01)).train()
            state = memory.initial_state(2)
            events = []
            memory.trace_observer = lambda before, gradients, after, *args: events.append((gradients, after))
            inputs: Float[torch.Tensor, "2 C 4"] = torch.randn(2, C, 4)
            keys: Float[torch.Tensor, "2 C 4"] = torch.randn(2, C, 4)
            values: Float[torch.Tensor, "2 C 4"] = 100 * torch.randn(2, C, 4)
            mask: Bool[torch.Tensor, "2 C"] = torch.ones(2, C, dtype=torch.bool)
            complete = memory._update(state, inputs, keys, values, mask)
            norm = torch.cat([g.flatten(1) for g in complete.momentum.values()], dim=1).norm(dim=1)
            torch.testing.assert_close(norm, torch.full_like(norm, 0.01))
            raw = torch.cat([g.sum(1).flatten(1) for g in events[-1][0].values()], dim=1).norm(dim=1)
            self.assertTrue((raw > 0.01).all())
            memory.trace_observer = None
            partial = memory._update(state, inputs[:, :1], keys[:, :1], values[:, :1], mask[:, :1])
            self.assertEqual(partial.pending_count, 1)
            self.assertGreater(sum(g.square().sum() for g in partial.pending_gradient.values()).sqrt().item(), 0.01)
            streamed = memory._update(partial, inputs[:, 1:], keys[:, 1:], values[:, 1:], mask[:, 1:])
            for name in complete.weights:
                torch.testing.assert_close(complete.weights[name], streamed.weights[name])
                torch.testing.assert_close(complete.momentum[name], streamed.momentum[name])

    def test_qwen_clipped_chunks_match_training_and_cached_decode(self):
        ids: Int[torch.Tensor, "1 12"] = torch.tensor([list(range(1, 12)) + [39]])
        for C in (4, 8):
            model = TaalQwen3ForCausalLM(TaalQwen3CausalLMTests().config(
                num_hidden_layers=2, memory_chunk_size=C, memory_max_write_grad_norm=1e-5,
                memory_conv_kernel_size=4, max_persistent_kv_tokens=0))
            with torch.no_grad():
                for layer in model.model.layers:
                    layer.taal.residual_gate.fill_(0.1)
            model.train()
            reference = model(ids, use_cache=False).logits.detach()
            model.eval()
            with torch.no_grad():
                torch.testing.assert_close(model(ids, use_cache=False).logits, reference)
                for sizes in ((12,), (1,) * 12, (3, 5, 4), (9, 1, 2)):
                    outputs, state, offset = [], None, 0
                    for size in sizes:
                        result = model(ids[:, offset:offset+size], state=state, use_cache=True)
                        outputs.append(result.logits)
                        state = result.state
                        offset += size
                    torch.testing.assert_close(torch.cat(outputs, dim=1), reference, atol=2e-5, rtol=2e-4)
