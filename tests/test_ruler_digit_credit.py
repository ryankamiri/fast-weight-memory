"""CPU probability identities and real copied-Adam/source-preservation checks."""
import copy
import unittest

from jaxtyping import Float, Int
import torch

from scripts.ruler_digit_credit import token_statistics, inspect_model, grouped_norms
from test_ruler_gradient_distance import fixture


class DigitCreditTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_ce_logit_gradient_does_not_vanish_for_unlikely_gold(self):
        logits: Float[torch.Tensor, "9 14"] = torch.zeros(9, 14, requires_grad=True)
        with torch.no_grad():
            logits[:, 1] = -15
        targets: Int[torch.Tensor, "9"] = torch.ones(9, dtype=torch.long)
        stats = token_statistics(logits, targets, list(range(10)))
        loss = torch.nn.functional.cross_entropy(logits, targets, reduction='sum')
        actual = torch.autograd.grad(loss, logits)[0]
        self.assertLess(stats[1]['gold_logit_ce_gradient'], -.999)
        self.assertAlmostEqual(float(actual[1, 1]), stats[1]['gold_logit_ce_gradient'], places=6)
        self.assertAlmostEqual(stats[1]['gold_probability'] / stats[1]['digit_probability_mass'], stats[1]['gold_given_digit_probability'], places=7)
        self.assertEqual(stats[1]['gold_rank'], 14)

    def test_actual_tiny_qwen_gradient_and_saved_adam_are_read_only(self):
        model, tokenizer, config, state, rows, _ = fixture()
        selected = []
        for index in range(2):
            row = copy.deepcopy(rows[index]);row['answer'] = '1234567'
            prompt = row['prompt_input_ids'][-16:]
            answer = tokenizer.encode(' ' + row['answer'], add_special_tokens=False) + [tokenizer.eos_token_id]
            self.assertEqual(len(answer), 9)
            row.update(prompt_input_ids=prompt, input_ids=prompt + answer)
            selected.append({'split': 'train', 'visibility': 'evicted', 'row': row})
        report = inspect_model(model, tokenizer, selected, config, state)
        self.assertTrue(report['complete'])
        self.assertTrue(report['model_preserved'])
        self.assertTrue(report['optimizer_preserved'])
        for row in report['examples']:
            self.assertEqual(len(row['tokens']), 9)
            grad = row['digit_gradient']
            self.assertGreater(grad['preclip']['norm'], 0)
            self.assertLessEqual(grad['postclip']['norm'], 1.00001)
            self.assertGreater(grad['saved_adam_copy_delta']['norm'], 0)
            self.assertAlmostEqual(sum(x['squared_norm_share'] for x in grad['preclip']['groups'].values()), 1.)

    def test_groups_distinguish_query_write_and_read_paths(self):
        report = grouped_norms({'model.layers.0.taal.neural_memory.query_projection.weight': torch.tensor([3.]),
                                'model.layers.0.taal.residual_gate': torch.tensor([4.])})
        self.assertEqual(report['norm'], 5.)
        self.assertAlmostEqual(report['groups']['query']['squared_norm_share'], .36)
        self.assertAlmostEqual(report['groups']['residual_read_gate']['squared_norm_share'], .64)
