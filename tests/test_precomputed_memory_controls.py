"""Input-only C1 controls preserve recurrence, outer gradients and diagnostic scopes."""

import copy
from dataclasses import replace
import tempfile
import unittest

from jaxtyping import Bool, Float, Int
import torch

from architectures.titans.configuration import NeuralMemoryConfig
from architectures.titans.neural_memory import NeuralMemory, TokenUpdateControls
from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from evaluation.taal.query_write_replay import QueryWriteReplay
import test_taal_qwen_causal_lm


class PrecomputedMemoryControlsTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(73)

    def memory(self, C=1, depth=2, clip=0.01):
        memory = NeuralMemory(NeuralMemoryConfig(dim=4, depth=depth, conv_kernel_size=3,
                            chunk_size=C, pre_rmsnorm=True, max_write_grad_norm=clip))
        with torch.no_grad():
            for projection in (memory.write_strength_projection, memory.forget_projection, memory.momentum_projection):
                projection.weight.normal_(std=0.1)
        return memory

    def states_close(self, actual, expected, exact=False):
        tolerance = {"atol": 0, "rtol": 0} if exact else {"atol": 2e-6, "rtol": 2e-4}
        for field, value in vars(expected).items():
            other = getattr(actual, field)
            if isinstance(value, dict):
                self.assertEqual(value.keys(), other.keys())
                for name in value:
                    torch.testing.assert_close(other[name], value[name], **tolerance)
            elif isinstance(value, torch.Tensor):
                torch.testing.assert_close(other, value, **tolerance)
            else:
                self.assertEqual(other, value)

    def test_forward_outer_gradients_and_Adam_match_token_controls(self):
        for B, S, depth, clip in ((1, 1, 1, None), (2, 17, 3, 1e-5), (16, 17, 2, 0.01), (1, 320, 2, 0.01)):
            with self.subTest(B=B, S=S, depth=depth):
                reference = self.memory(depth=depth, clip=clip).train()
                actual = copy.deepcopy(reference)
                actual.precompute_controls = True
                x: Float[torch.Tensor, "B S 4"] = torch.randn(B, S, 4, requires_grad=True)
                y: Float[torch.Tensor, "B S 4"] = x.detach().clone().requires_grad_(True)
                mask: Bool[torch.Tensor, "B S"] = torch.ones(B, S, dtype=torch.bool)
                mask[:, 1::3] = False
                if B > 1:
                    mask[-1] = False
                expected, old_state = reference(x, write_mask=mask)
                output, new_state = actual(y, write_mask=mask)
                torch.testing.assert_close(output, expected, atol=2e-6, rtol=2e-4)
                self.states_close(new_state, old_state)
                # Include early reads and final state in a nontrivial outer objective.
                loss = output.square().mean() + sum(w.square().mean() for w in new_state.weights.values())
                old_loss = expected.square().mean() + sum(w.square().mean() for w in old_state.weights.values())
                loss.backward()
                old_loss.backward()
                torch.testing.assert_close(y.grad, x.grad, atol=2e-6, rtol=2e-4)
                for (name, p), (_, q) in zip(actual.named_parameters(), reference.named_parameters()):
                    self.assertIsNotNone(p.grad, name)
                    self.assertTrue(torch.isfinite(p.grad).all(), name)
                    torch.testing.assert_close(p.grad, q.grad, atol=2e-6, rtol=2e-4)
                optimizers = [torch.optim.AdamW(m.parameters(), lr=0.0012, betas=(0.9, 0.95)) for m in (actual, reference)]
                for optimizer in optimizers:
                    optimizer.step()
                for p, q in zip(actual.parameters(), reference.parameters()):
                    torch.testing.assert_close(p, q, atol=2e-6, rtol=2e-4)

    def test_each_projection_runs_once_for_sequence(self):
        memory = self.memory().train()
        memory.precompute_controls = True
        calls = {name: [] for name in ('write_strength_projection', 'forget_projection', 'momentum_projection')}
        handles = [getattr(memory, name).register_forward_pre_hook(
            lambda module, args, name=name: calls[name].append(tuple(args[0].shape))) for name in calls]
        try:
            memory(torch.randn(16, 17, 4))
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(calls, {name: [(16, 17, 4)] for name in calls})

    @torch.no_grad()
    def test_streaming_and_sessions_match_full_sequence(self):
        memory = self.memory().eval()
        memory.precompute_controls = True
        x: Float[torch.Tensor, "3 19 4"] = torch.randn(3, 19, 4)
        mask: Bool[torch.Tensor, "3 19"] = torch.ones(3, 19, dtype=torch.bool)
        mask[1, 6:] = False
        full, full_state = memory(x, write_mask=mask)
        state = None
        chunks = []
        start = 0
        for size in (3, 1, 8, 7):
            output, state = memory(x[:, start:start+size], state, mask[:, start:start+size])
            chunks.append(output)
            start += size
        torch.testing.assert_close(torch.cat(chunks, 1), full, atol=2e-6, rtol=2e-4)
        self.states_close(state, full_state)
        for lane in range(3):
            independent, _ = memory(x[lane:lane+1], write_mask=mask[lane:lane+1])
            torch.testing.assert_close(full[lane:lane+1], independent, atol=2e-6, rtol=2e-4)

    def test_chunked_and_pending_states_keep_original_path_exactly(self):
        for C in (4, 8):
            reference = self.memory(C).train()
            actual = copy.deepcopy(reference)
            actual.precompute_controls = True
            x: Float[torch.Tensor, "2 11 4"] = torch.randn(2, 11, 4)
            expected_state = actual_state = None
            for begin, end in ((0, 2), (2, 7), (7, 11)):
                expected, expected_state = reference(x[:, begin:end], expected_state)
                output, actual_state = actual(x[:, begin:end], actual_state)
                torch.testing.assert_close(output, expected, rtol=0, atol=0)
                self.states_close(actual_state, expected_state, exact=True)
            self.assertGreater(actual_state.pending_count, 0)

    def test_direct_update_default_and_supplied_controls_agree(self):
        memory = self.memory().train()
        inputs, keys, values = [torch.randn(2, 1, 4) for _ in range(3)]
        state = memory.initial_state(2)
        mask: Bool[torch.Tensor, "2 1"] = torch.tensor([[True], [False]])
        controls = TokenUpdateControls(memory.write_strength_projection(inputs).sigmoid().reshape(2, 1),
            memory.forget_projection(inputs[:, 0]).sigmoid().reshape(2, 1, 1),
            memory.momentum_projection(inputs[:, 0]).sigmoid().reshape(2, 1, 1))
        expected = memory._update(state, inputs, keys, values, mask)
        actual = memory._update(state, inputs, keys, values, mask, controls)
        self.states_close(actual, expected, exact=True)
        with self.assertRaisesRegex(ValueError, 'no pending chunk'):
            memory._update(replace(state, pending_count=1), inputs, keys, values, mask, controls)
        other = self.memory(C=4)
        with self.assertRaisesRegex(ValueError, 'C1'):
            other._update(state, inputs, keys, values, mask, controls)

    @torch.inference_mode()
    def test_trace_masks_and_frozen_updates_are_unchanged(self):
        reference = self.memory().eval()
        actual = copy.deepcopy(reference)
        actual.precompute_controls = True
        x: Float[torch.Tensor, "1 7 4"] = torch.randn(1, 7, 4)
        mask: Bool[torch.Tensor, "1 7"] = torch.tensor([[True, False, True, False, True, False, True]])
        for frozen in (False, True):
            captures = [[], []]
            for memory, captured in zip((reference, actual), captures):
                memory.updates_enabled = not frozen
                memory.trace_observer = lambda before, gradients, after, mask, strength, captured=captured, **kwargs: captured.append(
                    (strength.clone(), mask.clone(), {k:v.clone() for k,v in gradients.items()}))
            expected, old_state = reference(x, write_mask=mask)
            output, new_state = actual(x, write_mask=mask)
            torch.testing.assert_close(output, expected)
            self.states_close(new_state, old_state)
            self.assertEqual(len(captures[0]), 7)
            for left, right in zip(*captures):
                torch.testing.assert_close(left[0], right[0])
                torch.testing.assert_close(left[1], right[1])
                for name in left[2]:
                    torch.testing.assert_close(left[2][name], right[2][name])

    def test_execution_flag_not_saved_and_replay_restores_it_on_error(self):
        model = TaalQwen3ForCausalLM(test_taal_qwen_causal_lm.TaalQwen3CausalLMTests().config(num_hidden_layers=2)).eval()
        for layer in model.model.layers:
            layer.taal.neural_memory.precompute_controls = True
        with self.assertRaisesRegex(RuntimeError, 'fixture'):
            with QueryWriteReplay(model, 3):
                self.assertTrue(all(not layer.taal.neural_memory.precompute_controls for layer in model.model.layers))
                raise RuntimeError('fixture')
        self.assertTrue(all(layer.taal.neural_memory.precompute_controls for layer in model.model.layers))
        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            restored = TaalQwen3ForCausalLM.from_pretrained(directory)
            self.assertTrue(all(not layer.taal.neural_memory.precompute_controls for layer in restored.model.layers))
            self.assertEqual(set(restored.state_dict()), set(model.state_dict()))

    def test_qwen_checkpointed_backward_and_cached_generation_match(self):
        reference = TaalQwen3ForCausalLM(test_taal_qwen_causal_lm.TaalQwen3CausalLMTests().config(
            num_hidden_layers=2, memory_max_write_grad_norm=0.01, memory_pre_rmsnorm=True))
        with torch.no_grad():
            for layer in reference.model.layers:
                layer.taal.residual_gate.fill_(0.1)
                memory = layer.taal.neural_memory
                for projection in (memory.write_strength_projection, memory.forget_projection, memory.momentum_projection):
                    projection.weight.normal_(std=0.1)
        actual = copy.deepcopy(reference)
        for layer in actual.model.layers:
            layer.taal.neural_memory.precompute_controls = True
        ids: Int[torch.Tensor, "2 13"] = torch.randint(1, 30, (2, 13))
        for model in (reference, actual):
            model.train()
            model.gradient_checkpointing_enable({"use_reentrant": False})
        left = reference(ids, labels=ids, use_cache=False)
        right = actual(ids, labels=ids, use_cache=False)
        torch.testing.assert_close(right.logits, left.logits, atol=2e-6, rtol=2e-4)
        right.loss.backward()
        left.loss.backward()
        for (name, p), (_, q) in zip(actual.named_parameters(), reference.named_parameters()):
            if p.grad is not None:
                torch.testing.assert_close(p.grad, q.grad, atol=2e-6, rtol=2e-4)
        actual.eval()
        with torch.no_grad():
            full = actual(ids[:1], use_cache=False).logits
            state = None
            parts = []
            for offset in range(ids.shape[1]):
                result = actual(ids[:1, offset:offset+1], state=state, use_cache=True)
                parts.append(result.logits)
                state = result.state
            torch.testing.assert_close(torch.cat(parts, 1), full, atol=2e-5, rtol=2e-4)
