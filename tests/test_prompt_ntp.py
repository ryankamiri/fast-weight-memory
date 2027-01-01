"""Regional prompt NTP must preserve answer weighting, padding, and gradients."""

import copy
from tempfile import TemporaryDirectory
import unittest

from jaxtyping import Int
import torch
import torch.nn.functional as F

from data.dataloader import CausalLMCollator
from training.config import CausalLMLossConfig, load_config
from training.engine import Accumulation, forward_batch, train
from test_acquisition_training import RECIPE, reset_rng
from test_retrieval_minibatching import training_fixture


class PromptNTPTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        reset_rng()
        self.config = load_config(RECIPE)
        self.config.data.batch_size = 2
        self.config.loss.reduction = "example_mean"
        self.model, _, _, _ = training_fixture(self.config)
        self.rows = [
            {"input_ids": [1, 2, 3, 7, 39], "labels": [-100, -100, -100, 7, 39]},
            {"input_ids": [4, 5, 8, 9, 10, 39], "labels": [-100, -100, 8, 9, 10, 39]},
        ]
        self.batch = CausalLMCollator(39)(self.rows)

    def test_explicit_regional_ce_and_gradients_with_eos_and_padding(self):
        for eos_weight in (0.0, 0.1, 1.0):
            with self.subTest(eos_weight=eos_weight):
                loss_config = CausalLMLossConfig(reduction="example_mean", eos_weight=eos_weight, prompt_weight=0.1)
                batch = self.batch | {"logits_to_keep": self.batch["input_ids"].shape[1]}
                output = forward_batch(self.model, batch, loss_config)
                answer_terms, prompt_terms = [], []
                for lane, row in enumerate(self.rows):
                    labels: Int[torch.Tensor, "S-1"] = torch.tensor(row["labels"])[1:]
                    ids: Int[torch.Tensor, "S-1"] = torch.tensor(row["input_ids"])[1:]
                    token_loss = F.cross_entropy(output.logits[lane, :len(ids)].float(), ids, reduction="none")
                    answer_mask = labels != -100
                    weights = torch.where(ids == self.model.config.eos_token_id, eos_weight, 1.0)
                    answer_terms.append((token_loss * weights)[answer_mask].sum() / answer_mask.sum())
                    prompt_terms.append(token_loss[~answer_mask].mean())
                answer = torch.stack(answer_terms).mean()
                prompt = torch.stack(prompt_terms).mean()
                expected = answer + 0.1 * prompt
                torch.testing.assert_close(output.answer_eos_loss, answer)
                torch.testing.assert_close(output.prompt_loss, prompt)
                torch.testing.assert_close(output.loss, expected)
                parameters = [p for p in self.model.parameters() if p.requires_grad]
                actual_grad = torch.autograd.grad(output.loss, parameters, retain_graph=True)
                expected_grad = torch.autograd.grad(expected, parameters)
                for actual, reference in zip(actual_grad, expected_grad):
                    torch.testing.assert_close(actual, reference, atol=2e-6, rtol=2e-5)
                stats = Accumulation()
                stats.add(output, self.batch, sum(len(row["input_ids"]) for row in self.rows))
                metrics = stats.metrics("train", loss_config)
                self.assertAlmostEqual(metrics["train/loss"], expected.item(), places=6)
                self.assertAlmostEqual(metrics["train/answer_eos_loss"], answer.item(), places=6)
                self.assertAlmostEqual(metrics["train/prompt_loss"], prompt.item(), places=6)
                self.assertNotIn("train/perplexity", metrics)
                self.assertEqual(metrics["train/prompt_prediction_count"], 3)
                self.assertEqual(metrics["train/answer_eos_prediction_count"], 6)

    def test_padding_and_batching_match_independent_episode_objectives(self):
        config = CausalLMLossConfig(reduction="example_mean", prompt_weight=0.1)
        batched = forward_batch(self.model, self.batch, config)
        individual = [forward_batch(self.model, CausalLMCollator()([row]), config) for row in self.rows]
        torch.testing.assert_close(batched.loss, torch.stack([out.loss for out in individual]).mean(), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(batched.prompt_loss, torch.stack([out.prompt_loss for out in individual]).mean(), atol=1e-6, rtol=1e-6)

    def test_zero_weight_preserves_existing_forward_exactly(self):
        actual = forward_batch(self.model, self.batch, CausalLMLossConfig(reduction="example_mean"))
        expected = self.model(**{k: v for k, v in self.batch.items() if k != "sequence_lengths"}, loss_reduction="example_mean")
        torch.testing.assert_close(actual.loss, expected.loss, atol=0, rtol=0)
        self.assertIsNone(actual.answer_eos_loss)
        self.assertIsNone(actual.prompt_loss)
        self.assertNotIn("prompt_weight", self.config.to_dict()["loss"])

    def test_config_rejects_invalid_weight_and_reduction(self):
        self.config.loss.prompt_weight = 0.1
        self.config.validate()
        self.assertEqual(self.config.to_dict()["loss"]["prompt_weight"], 0.1)
        for weight in (-1, float("nan"), float("inf")):
            self.config.loss.prompt_weight = weight
            with self.assertRaisesRegex(ValueError, "prompt_weight"):
                self.config.validate()
        self.config.loss.prompt_weight = 0.1
        self.config.loss.reduction = "token_mean"
        with self.assertRaisesRegex(ValueError, "Prompt NTP"):
            self.config.validate()
        with self.assertRaisesRegex(ValueError, "answer labels"):
            self.model(self.batch["input_ids"], prompt_loss_weight=0.1, loss_reduction="example_mean")

    def test_real_training_loop_updates_and_logs_regional_means(self):
        with TemporaryDirectory() as directory:
            config = copy.deepcopy(self.config)
            config.loss.prompt_weight = 0.1
            config.training.max_steps = 2
            config.training.eval_every_steps = 100
            config.training.eval_at_end = False
            config.checkpoints.save_steps = []
            config.checkpoints.output_dir = directory
            model, loader, optimizer, scheduler = training_fixture(config)
            before = [p.detach().clone() for p in model.parameters() if p.requires_grad]
            logs = []
            progress = train(model, loader, [], optimizer, scheduler, config, torch.device("cpu"), logs.append, lambda: False)
            self.assertEqual(progress.step, 2)
            self.assertEqual(progress.skipped_updates, 0)
            self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, [p for p in model.parameters() if p.requires_grad])))
            for entry in logs:
                if "train/prompt_loss" in entry:
                    self.assertAlmostEqual(entry["train/loss"], entry["train/answer_eos_loss"] + 0.1 * entry["train/prompt_loss"], places=6)
            self.assertEqual(sum("train/prompt_loss" in entry for entry in logs), 2)
