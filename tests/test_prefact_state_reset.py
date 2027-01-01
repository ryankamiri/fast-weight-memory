"""Actual cached-state replacement, generation and input immutability on CPU."""

import copy
import unittest
from dataclasses import asdict

from jaxtyping import Int
import torch
from test_chunk8_lr_resume import assert_tree_equal
from test_ruler_gradient_distance import fixture

from evaluation.shared.batched_generation import capture_equal_length_generation
from scripts.prefact_state_reset import prefact_intervention, replace_memory


class PrefactResetTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.model, self.tokenizer, _, _, self.rows, _ = fixture()
        self.model.eval()

    def test_complete_reset_preserves_cache_and_does_not_alias(self):
        ids: Int[torch.Tensor, "1 S"] = torch.tensor([self.rows[0]["prompt_input_ids"][:48]])
        before = ids.clone()
        with torch.inference_mode():
            state = self.model.prefill(ids[:, :24], execution_block_size=128).state
            original = copy.deepcopy(state)
            reset = replace_memory(self.model, state, True)
            self.assertEqual(reset.tokens_seen, 24)
            for old, new in zip(
                state.past_key_values.layers, reset.past_key_values.layers
            ):
                self.assertTrue(torch.equal(old.keys, new.keys))
                self.assertNotEqual(old.keys.data_ptr(), new.keys.data_ptr())
            cleared = replace_memory(self.model, state, True, clear_kv=True)
            self.assertEqual(cleared.tokens_seen, 24)
            for layer in cleared.past_key_values.layers:
                self.assertEqual(layer.get_seq_length(), 24)
                self.assertIsNone(layer.keys)
                self.assertIsNone(layer.values)
                self.assertIsNone(layer.positions)
            for layer, memory in cleared.memory_states.items():
                for name, weight in memory.weights.items():
                    self.assertTrue(
                        torch.equal(weight, reset.memory_states[layer].weights[name])
                    )
                    self.assertTrue(
                        torch.equal(
                            memory.momentum[name],
                            reset.memory_states[layer].momentum[name],
                        )
                    )
            continued = self.model.prefill(
                ids[:, 24:], state=cleared, prepend_memory_tokens=False
            )
            self.assertEqual(continued.state.tokens_seen, 48)
            for layer in continued.state.past_key_values.layers:
                self.assertEqual(layer.positions.tolist(), list(range(24, 48)))
            kv_only = replace_memory(self.model, state, False, clear_kv=True)
            for index, memory in state.memory_states.items():
                assert_tree_equal(
                    self, asdict(memory), asdict(kv_only.memory_states[index])
                )
                for name, weight in memory.weights.items():
                    self.assertNotEqual(
                        weight.data_ptr(),
                        kv_only.memory_states[index].weights[name].data_ptr(),
                    )
            self.assertEqual(kv_only.past_key_values.layers[0].get_seq_length(), 24)
            self.assertIsNone(kv_only.past_key_values.layers[0].keys)
            initial = self.model.model.initial_memory_states(1)
            for layer, memory in reset.memory_states.items():
                for name, value in memory.weights.items():
                    self.assertTrue(torch.equal(value, initial[layer].weights[name]))
                    self.assertEqual(torch.count_nonzero(memory.momentum[name]), 0)
                self.assertIsNone(memory.query_conv_history)
                self.assertIsNone(memory.key_conv_history)
                self.assertIsNone(memory.value_conv_history)
                self.assertEqual(memory.pending_count, 0)
            self.model.prefill(ids[:, 24:], state=reset, prepend_memory_tokens=False)
            self.assertTrue(
                torch.equal(
                    state.past_key_values.layers[0].keys,
                    original.past_key_values.layers[0].keys,
                )
            )
            self.assertEqual(state.tokens_seen, original.tokens_seen)
            state.memory_states[0].pending_count = 1
            with self.assertRaisesRegex(ValueError, "complete memory chunk"):
                replace_memory(self.model, state, True)
        self.assertTrue(torch.equal(ids, before))

    def test_real_batched_trace_generation_and_normal_parity(self):
        prompts = [row["prompt_input_ids"][:48] for row in self.rows]
        original = copy.deepcopy(prompts)
        normal = capture_equal_length_generation(
            self.model,
            prompts,
            max_new_tokens=3,
            execution_block_size=128,
            trace_memory=True,
        )
        events = []
        saved = self.model.prefill
        with prefact_intervention(self.model, 24, False, events):
            split = capture_equal_length_generation(
                self.model,
                prompts,
                max_new_tokens=3,
                execution_block_size=128,
                trace_memory=True,
            )
        self.assertEqual(split.token_ids, normal.token_ids)
        self.assertEqual(split.stop_reasons, normal.stop_reasons)
        self.assertEqual(self.model.prefill, saved)
        self.assertEqual(events[0]["batch_size"], 4)
        self.assertEqual(events[0]["pending_counts"], [0])
        with prefact_intervention(self.model, 24, True, events):
            reset = capture_equal_length_generation(
                self.model,
                prompts,
                max_new_tokens=3,
                execution_block_size=128,
                trace_memory=True,
            )
        self.assertEqual(len(reset.token_ids), 4)
        self.assertEqual(prompts, original)
        self.assertEqual(len(reset.recorders), 4)
        self.assertTrue(events[-1]["reset"])
        self.assertFalse(events[-1]["persistent_tokens_reinserted"])

    def test_real_clear_batched_generation(self):
        prompts = [row["prompt_input_ids"][:48] for row in self.rows]
        events = []
        with prefact_intervention(self.model, 24, True, events, clear_kv=True):
            result = capture_equal_length_generation(
                self.model,
                prompts,
                max_new_tokens=3,
                execution_block_size=128,
                trace_memory=True,
            )
        self.assertEqual(len(result.token_ids), 4)
        self.assertEqual(len(result.recorders), 4)
        self.assertTrue(events[0]["qwen_kv_cleared"])
        self.assertFalse(events[0]["qwen_kv_preserved"])
        self.assertEqual(events[0]["kv_cumulative_lengths"], [24])
        with prefact_intervention(self.model, 24, False, events, clear_kv=True):
            result = capture_equal_length_generation(
                self.model,
                prompts,
                max_new_tokens=3,
                execution_block_size=128,
                trace_memory=True,
            )
        self.assertEqual(len(result.token_ids), 4)
        self.assertTrue(events[-1]["memory_preserved"])
        self.assertFalse(events[-1]["reset"])
