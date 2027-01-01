"""Equal-length greedy generation matches independent fresh sessions and traces."""

from contextlib import contextmanager
from dataclasses import asdict
import unittest
from unittest.mock import patch

import torch

from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from evaluation.shared.batched_generation import capture_equal_length_generation
from evaluation.shared.generation import capture_generation
import test_taal_qwen_causal_lm


@contextmanager
def forced_answers(model, lengths):
    counter = 0
    def project(hidden):
        nonlocal counter
        logits = hidden.new_full((*hidden.shape[:-1], model.config.vocab_size), -100)
        for lane, length in enumerate(lengths):
            logits[lane, :, 39 if counter >= length - 1 else 11] = 100
        counter += 1
        return logits
    with patch.object(model.lm_head, "forward", side_effect=project):
        yield


class EqualLengthGenerationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(73)
        self.model = TaalQwen3ForCausalLM(test_taal_qwen_causal_lm.TaalQwen3CausalLMTests().config(
            num_hidden_layers=2, memory_max_write_grad_norm=1.0, memory_pre_rmsnorm=True,
            max_persistent_kv_tokens=0)).eval()
        with torch.no_grad():
            for layer in self.model.model.layers:
                layer.taal.residual_gate.fill_(0.1)
        self.prompts = [[2, 3+i, 5, 6, 7, 8, 9] for i in range(4)]

    def compare_traces(self, left, right):
        self.assertEqual(left.token_count, right.token_count)
        for field in ('writes', 'reads', 'internal_prefixes'):
            actual, expected = getattr(left, field), getattr(right, field)
            self.assertEqual(len(actual), len(expected))
            for a,b in zip(actual, expected):
                for key, value in asdict(a).items():
                    reference = asdict(b)[key]
                    if isinstance(value, float):
                        self.assertAlmostEqual(value, reference, delta=2e-5 + abs(reference)*2e-4)
                    else:
                        self.assertEqual(value, reference)

    def test_B1_B2_B4_match_independent_greedy_and_traces(self):
        for B in (1, 2, 4):
            for scale in (0.0, 1.0):
                with self.subTest(B=B, scale=scale):
                    batch = capture_equal_length_generation(self.model, self.prompts[:B], 3, eos_token_id=[],
                                                            execution_block_size=3, memory_read_scale=scale)
                    for lane in range(B):
                        single = capture_generation(self.model, torch.tensor([self.prompts[lane]]),
                            {'max_new_tokens':3, 'do_sample':False, 'eos_token_id':[],
                             'execution_block_size':3, 'memory_read_scale':scale}, True)
                        self.assertEqual(batch.token_ids[lane], single.token_ids)
                        self.assertEqual(batch.stop_reasons[lane], single.stop_reason)
                        self.compare_traces(batch.recorders[lane], single.recorder)

    def test_different_EOS_times_and_permutation_keep_lane_ownership(self):
        lengths = [1, 3, 2, 5]
        with forced_answers(self.model, lengths):
            result = capture_equal_length_generation(self.model, self.prompts, 4, 39)
        self.assertEqual(result.token_ids, [[39], [11,11,39], [11,39], [11]*4])
        self.assertEqual(result.stop_reasons, ['eos','eos','eos','max_new_tokens'])
        for lane in range(4):
            with forced_answers(self.model, [lengths[lane]]):
                single = capture_generation(self.model, torch.tensor([self.prompts[lane]]),
                    {'max_new_tokens':4, 'do_sample':False, 'eos_token_id':39}, True)
            self.compare_traces(result.recorders[lane], single.recorder)
        order = [3,0,2,1]
        with forced_answers(self.model, [lengths[i] for i in order]):
            permuted = capture_equal_length_generation(self.model, [self.prompts[i] for i in order], 4, 39)
        for lane, original in enumerate(order):
            self.assertEqual(permuted.token_ids[lane], result.token_ids[original])
            self.compare_traces(permuted.recorders[lane], result.recorders[original])

    def test_fresh_calls_and_invalid_inputs(self):
        first = capture_equal_length_generation(self.model, self.prompts, 2, eos_token_id=[])
        capture_equal_length_generation(self.model, [[12]*7]*4, 3, eos_token_id=[])
        second = capture_equal_length_generation(self.model, self.prompts, 2, eos_token_id=[])
        self.assertEqual(first.token_ids, second.token_ids)
        for a,b in zip(first.recorders, second.recorders):
            self.compare_traces(a,b)
        for prompts in ([], [[]], [[1], [1,2]]):
            with self.assertRaises(ValueError):
                capture_equal_length_generation(self.model, prompts)
