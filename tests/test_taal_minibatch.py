import copy
import unittest

from jaxtyping import Bool, Float, Int
import torch
from torch import nn

from architectures.taal.qwen.retrieval_loss import retrieval_loss
from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from tests.taal_fixtures import tiny_config
from architectures.titans.configuration import NeuralMemoryConfig
from architectures.titans.neural_memory import ChunkGradientResult, NeuralMemory, clip_write_gradient


def memory_tensors(state):
    tensors = {}
    for field, value in vars(state).items():
        if isinstance(value, dict):
            tensors.update({f"{field}.{name}": tensor for name, tensor in value.items()})
        elif isinstance(value, torch.Tensor):
            tensors[field] = value
    return tensors


def model_memory_snapshot(state):
    return {
        f"{layer}.{name}": value.detach().clone()
        for layer, memory in state.memory_states.items()
        for name, value in memory_tensors(memory).items()
    }


def tiny_model(pre_rmsnorm=False):
    config = tiny_config(
        vocab_size=48, num_hidden_layers=2, memory_conv_kernel_size=3,
        memory_max_write_grad_norm=1e-5, memory_pre_rmsnorm=pre_rmsnorm,
        pad_token_id=0, eos_token_id=47,
    )
    model = TaalQwen3ForCausalLM(config).train()
    with torch.no_grad():
        for layer in model.model.layers:
            layer.taal.residual_gate.fill_(0.3)
            # Exercise the memory path, rather than zero-injection host parity.
            for name, parameter in layer.taal.named_parameters():
                if "projection" in name and name.endswith("weight"):
                    parameter.mul_(4.0)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(".taal." in name)
    return model


class TaalMinibatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(913)

    def assert_gradients_equal(self, actual, expected):
        expected_parameters = dict(expected.named_parameters())
        for name, parameter in actual.named_parameters():
            reference = expected_parameters[name]
            if not parameter.requires_grad:
                self.assertIsNone(parameter.grad, name)
                continue
            self.assertIsNotNone(parameter.grad, name)
            self.assertIsNotNone(reference.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            torch.testing.assert_close(parameter.grad, reference.grad, rtol=5e-4, atol=2e-6, msg=name)

    def assert_memory_lane_equal(self, actual, expected, lane):
        self.assertEqual(actual.pending_count, expected.pending_count)
        observed, reference = memory_tensors(actual), memory_tensors(expected)
        self.assertEqual(observed.keys(), reference.keys())
        for name, value in reference.items():
            torch.testing.assert_close(observed[name][lane:lane + 1], value, rtol=3e-5, atol=2e-6, msg=name)

    def test_inner_clipping_is_per_session_and_outer_gradients_stay_separate(self):
        values: Float[torch.Tensor, "2 1 2"] = torch.tensor(
            [[[3.0, 4.0]], [[0.03, 0.04]]], requires_grad=True
        )
        actual = clip_write_gradient(ChunkGradientResult({"weight": values}), 1.0).chunk_gradients["weight"]
        expected: Float[torch.Tensor, "2 1 2"] = torch.tensor([[[0.6, 0.8]], [[0.03, 0.04]]])
        torch.testing.assert_close(actual, expected)
        actual[0].square().sum().backward()
        torch.testing.assert_close(values.grad[1], torch.zeros_like(values.grad[1]), rtol=0, atol=0)

    def test_memory_b2_b4_matches_independent_recurrences_and_gradients(self):
        for B in (2, 4):
            for C in (1, 3):
                with self.subTest(B=B, C=C):
                    memory = NeuralMemory(NeuralMemoryConfig(
                        dim=4, depth=3, conv_kernel_size=3, chunk_size=C,
                        max_write_grad_norm=0.01 if C == 1 else None,
                    )).train()
                    reference = copy.deepcopy(memory)
                    inputs = (torch.randn(B, 8, 4) * 3).requires_grad_()
                    independent_inputs = inputs.detach().clone().requires_grad_()
                    mask: Bool[torch.Tensor, "B 8"] = torch.ones(B, 8, dtype=torch.bool)
                    mask[0, 3] = False
                    output, state = memory(inputs, write_mask=mask)
                    loss = output[:, -2:].square().mean()
                    loss = loss + sum(value.square().mean() for value in state.weights.values())
                    loss.backward()
                    expected_losses = []
                    for lane in range(B):
                        expected, expected_state = reference(independent_inputs[lane:lane + 1], write_mask=mask[lane:lane + 1])
                        torch.testing.assert_close(output[lane:lane + 1], expected, rtol=3e-5, atol=2e-6)
                        self.assert_memory_lane_equal(state, expected_state, lane)
                        expected_losses.append(expected[:, -2:].square().mean() + sum(value.square().mean() for value in expected_state.weights.values()))
                    torch.stack(expected_losses).mean().backward()
                    torch.testing.assert_close(inputs.grad, independent_inputs.grad, rtol=3e-4, atol=2e-6)
                    self.assert_gradients_equal(memory, reference)

    def test_weighted_retrieval_loss_and_gradients(self):
        head = nn.Linear(5, 11, bias=False)
        hidden: Float[torch.Tensor, "3 4 5"] = torch.randn(3, 4, 5, requires_grad=True)
        labels: Int[torch.Tensor, "3 5"] = torch.tensor([
            [-100, -100, 3, 4, 10],
            [-100, 2, 3, 4, 10],
            [10, 6, -100, -100, -100],  # EOS in the unpredicted first column
        ])
        targets = labels[:, 1:]
        counts = (targets != -100).sum(1)
        for weight in (0.0, 0.25, 1.0, 2.0):
            for reduction in ("example_mean", "token_mean"):
                with self.subTest(weight=weight, reduction=reduction):
                    # EOS scales the numerator only. Compute both reductions independently.
                    nll = nn.functional.cross_entropy(head(hidden).transpose(1, 2), targets, reduction="none")
                    sums = (nll * torch.where(targets == 10, weight, 1.0)).sum(1)
                    expected = (sums / counts).mean() if reduction == "example_mean" else sums.sum() / counts.sum()
                    actual = retrieval_loss(head, hidden.flatten(0, 1), labels, 10, weight, reduction)
                    torch.testing.assert_close(actual, expected)
                    inputs = (hidden, head.weight)
                    torch.testing.assert_close(torch.autograd.grad(actual, inputs), torch.autograd.grad(expected, inputs))

    def test_invalid_retrieval_loss_inputs(self):
        head = nn.Linear(5, 11, bias=False)
        hidden: Float[torch.Tensor, "2 5"] = torch.zeros(2, 5)
        labels: Int[torch.Tensor, "2 2"] = torch.tensor([[1, 2], [1, -100]])
        for weight in (-1.0, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "finite and nonnegative"):
                retrieval_loss(head, hidden, labels, 10, weight)
        with self.assertRaisesRegex(ValueError, "EOS token ID"):
            retrieval_loss(head, hidden, labels, eos_weight=0.5)
        with self.assertRaisesRegex(ValueError, "loss_reduction"):
            retrieval_loss(head, hidden, labels, loss_reduction="sum")
        with self.assertRaisesRegex(ValueError, "supervised next tokens"):
            retrieval_loss(head, hidden, labels, loss_reduction="example_mean")

    def test_padded_b2_b4_real_tokens_and_outer_gradients_match_independent_b1(self):
        for B in (2, 4):
            for checkpointing in (False, True):
                for pre_rmsnorm in (False, True):
                    with self.subTest(B=B, checkpointing=checkpointing, pre_rmsnorm=pre_rmsnorm):
                        batched = tiny_model(pre_rmsnorm)
                        reference = copy.deepcopy(batched)
                        if checkpointing:
                            batched.gradient_checkpointing_enable()
                            reference.gradient_checkpointing_enable()
                        lengths = [7, 11, 8, 10][:B]
                        ids: Int[torch.Tensor, "B S"] = torch.zeros(B, max(lengths), dtype=torch.long)
                        labels = torch.full_like(ids, -100)
                        mask: Bool[torch.Tensor, "B S"] = torch.zeros_like(ids, dtype=torch.bool)
                        for lane, length in enumerate(lengths):
                            ids[lane, :length] = torch.randint(1, 47, (length,))
                            ids[lane, length - 1] = 47
                            mask[lane, :length] = True
                            # Different answer lengths must not reweight the examples.
                            labels[lane, length - 2 - lane:length] = ids[lane, length - 2 - lane:length]
                        output = batched(ids, labels=labels, attention_mask=mask, write_mask=mask, logits_to_keep=ids.shape[1], eos_loss_weight=0.0, loss_reduction="example_mean")
                        output.loss.backward()
                        expected_losses = []
                        for lane, length in enumerate(lengths):
                            independent = reference(ids[lane:lane + 1, :length], labels=labels[lane:lane + 1, :length], logits_to_keep=length, eos_loss_weight=0.0)
                            torch.testing.assert_close(output.logits[lane, :length], independent.logits[0], rtol=3e-5, atol=2e-6)
                            expected_losses.append(independent.loss)
                            if length == ids.shape[1]:
                                for layer in output.state.memory_states:
                                    self.assert_memory_lane_equal(output.state.memory_states[layer], independent.state.memory_states[layer], lane)
                            else:
                                # Right padding follows every supervised prediction, so
                                # it is safe for this fresh-batch loss. It still advances
                                # forgetting/momentum/history: discard this final state.
                                self.assertEqual(output.state.tokens_seen, ids.shape[1])
                                self.assertEqual(independent.state.tokens_seen, length)
                                actual_history = output.state.memory_states[0].key_conv_history[lane:lane + 1]
                                self.assertFalse(torch.allclose(actual_history, independent.state.memory_states[0].key_conv_history))
                        expected_loss = torch.stack(expected_losses).mean()
                        torch.testing.assert_close(output.loss, expected_loss)
                        expected_loss.backward()
                        self.assert_gradients_equal(batched, reference)
                        self.assertGreater(float(batched.model.layers[0].taal.persistent_tokens.grad.norm()), 0.0)
                        # Clip the averaged optimizer gradient, not each example
                        # separately. A small threshold exercises clipping here.
                        actual_norm = torch.nn.utils.clip_grad_norm_(batched.parameters(), 1e-8)
                        expected_norm = torch.nn.utils.clip_grad_norm_(reference.parameters(), 1e-8)
                        self.assertGreater(float(actual_norm), 1e-8)
                        torch.testing.assert_close(actual_norm, expected_norm)
                        for actual, expected in zip(batched.parameters(), reference.parameters()):
                            if actual.grad is not None:
                                torch.testing.assert_close(actual.grad, expected.grad, rtol=5e-4, atol=1e-12)

    def test_equal_length_cached_sessions_match_independent_b1_and_final_states(self):
        for B in (2, 4):
            with self.subTest(B=B), torch.no_grad():
                model = tiny_model().eval()
                ids: Int[torch.Tensor, "B 11"] = torch.randint(1, 47, (B, 11))
                batched = model(ids[:, :9], use_cache=True)
                for position in (9, 10):
                    batched = model(ids[:, position:position + 1], state=batched.state, use_cache=True)
                for lane in range(B):
                    independent = model(ids[lane:lane + 1, :9], use_cache=True)
                    for position in (9, 10):
                        independent = model(ids[lane:lane + 1, position:position + 1], state=independent.state, use_cache=True)
                    torch.testing.assert_close(batched.logits[lane:lane + 1], independent.logits, rtol=3e-5, atol=2e-6)
                    self.assertEqual(batched.state.tokens_seen, independent.state.tokens_seen)
                    for layer in batched.state.memory_states:
                        self.assert_memory_lane_equal(batched.state.memory_states[layer], independent.state.memory_states[layer], lane)
                    for actual, expected in zip(batched.state.past_key_values.layers, independent.state.past_key_values.layers):
                        torch.testing.assert_close(actual.keys[lane:lane + 1], expected.keys)
                        torch.testing.assert_close(actual.values[lane:lane + 1], expected.values)
                        torch.testing.assert_close(actual.positions, expected.positions)
                        torch.testing.assert_close(actual.is_persistent, expected.is_persistent)

    def test_lane_perturbation_does_not_change_other_outputs_or_memory(self):
        model = tiny_model().eval()
        ids: Int[torch.Tensor, "4 9"] = torch.randint(1, 47, (4, 9))
        changed: Int[torch.Tensor, "4 9"] = ids.clone()
        changed[2] = torch.randint(1, 47, (9,))
        with torch.no_grad():
            before = model(ids, use_cache=True)
            after = model(changed, use_cache=True)
        for lane in (0, 1, 3):
            torch.testing.assert_close(before.logits[lane], after.logits[lane], rtol=0, atol=0)
            for layer in before.state.memory_states:
                for key, tensor in memory_tensors(before.state.memory_states[layer]).items():
                    torch.testing.assert_close(tensor[lane], memory_tensors(after.state.memory_states[layer])[key][lane], rtol=0, atol=0)
            for left, right in zip(before.state.past_key_values.layers, after.state.past_key_values.layers):
                torch.testing.assert_close(left.keys[lane], right.keys[lane], rtol=0, atol=0)
                torch.testing.assert_close(left.values[lane], right.values[lane], rtol=0, atol=0)
        self.assertFalse(torch.allclose(before.logits[2], after.logits[2]))

    def test_checkpointing_recomputes_memory_without_mutating_states_and_preserves_gradients(self):
        ordinary = tiny_model()
        checked = copy.deepcopy(ordinary)
        checked.gradient_checkpointing_enable()
        calls = [0, 0]
        handles = []
        for index, layer in enumerate(checked.model.layers):
            def count_call(module, arguments, index=index):
                calls[index] += 1
            handles.append(layer.taal.neural_memory.register_forward_pre_hook(count_call))
        ids: Int[torch.Tensor, "2 9"] = torch.randint(1, 47, (2, 9))
        ids[:, -1] = 47
        labels: Int[torch.Tensor, "2 9"] = torch.full_like(ids, -100)
        labels[:, -3:] = ids[:, -3:]
        outputs = []
        try:
            for model in (ordinary, checked):
                output = model(ids, labels=labels, loss_reduction="example_mean")
                before = model_memory_snapshot(output.state)
                output.loss.backward()
                after = model_memory_snapshot(output.state)
                self.assertEqual(output.state.tokens_seen, 9)
                self.assertIsNone(output.state.past_key_values)
                for key in before:
                    torch.testing.assert_close(before[key], after[key], rtol=0, atol=0)
                outputs.append(output)
        finally:
            for handle in handles:
                handle.remove()
        torch.testing.assert_close(outputs[0].loss, outputs[1].loss, rtol=0, atol=0)
        for layer in outputs[0].state.memory_states:
            for key, value in memory_tensors(outputs[0].state.memory_states[layer]).items():
                torch.testing.assert_close(value, memory_tensors(outputs[1].state.memory_states[layer])[key], rtol=0, atol=0)
        self.assertTrue(all(count >= 2 for count in calls), calls)
        self.assert_gradients_equal(checked, ordinary)
