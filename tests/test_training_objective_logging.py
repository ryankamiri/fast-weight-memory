"""Unequal answer lengths must not obscure the objective used by backward."""

from contextlib import redirect_stdout
import io
import math
import unittest

import torch
from torch.utils.data import DataLoader

from data.dataloader import CausalLMCollator
from data.retrieval import RetrievalDataset
from training.config import TrainingConfig
from training.engine import train
from test_training import TinyModel


class ObjectiveLoggingTests(unittest.TestCase):
    def run_pair(self, lengths, weight=1.0):
        rows = [
            {"input_ids": [value] * length, "labels": [-100] + [value] * (length - 1)}
            for value, length in zip((1, 3), lengths)
        ]
        dataset = RetrievalDataset(rows, 42, False, {"fixture": "unequal-answer-lengths"})
        loader = DataLoader(dataset, batch_size=1, collate_fn=CausalLMCollator(),
                            generator=torch.Generator().manual_seed(42))
        config = TrainingConfig()
        config.loss.all_tokens_weight = weight
        config.training.max_steps = 1
        config.training.gradient_accumulation_steps = 2
        config.training.max_grad_norm = 100
        config.training.log_every_steps = 1
        config.training.eval_every_steps = 100
        config.training.eval_at_end = False
        config.checkpoints.save_steps = []
        model = TinyModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1)
        logs = []
        with redirect_stdout(io.StringIO()):
            train(model, loader, None, optimizer, scheduler, config, torch.device("cpu"),
                  logs.append, lambda: False)
        return model, logs[0]

    def test_unequal_target_counts_log_both_means_without_changing_gradient(self):
        model, metrics = self.run_pair((10, 6))
        first, second = (0.5 - 1) ** 2, (0.5 - 3) ** 2
        microbatch_mean = (first + second) / 2
        token_mean = (first * 9 + second * 5) / 14
        self.assertAlmostEqual(metrics["train/backward_objective_mean"], microbatch_mean)
        self.assertAlmostEqual(metrics["train/token_weighted_objective_nll"], token_mean)
        self.assertNotAlmostEqual(microbatch_mean, token_mean)
        self.assertEqual(metrics["train/objective_nll"], metrics["train/token_weighted_objective_nll"])
        self.assertAlmostEqual(metrics["train/token_weighted_objective_exp_loss"], math.exp(token_mean))
        self.assertNotIn("train/perplexity", metrics)
        self.assertNotIn("train/all_token_perplexity", metrics)
        self.assertNotIn("train/answer_perplexity", metrics)
        # d((.5-1)^2 + (.5-3)^2)/2 = -3; SGD must still use that gradient.
        self.assertAlmostEqual(metrics["optimizer/grad_norm"], 3)
        self.assertAlmostEqual(model.weight.item(), 0.53, places=6)

    def test_equal_target_counts_coincide(self):
        _, metrics = self.run_pair((6, 6))
        self.assertEqual(metrics["train/backward_objective_mean"], metrics["train/token_weighted_objective_nll"])

    def test_backward_metric_includes_configured_objective_weight(self):
        model, metrics = self.run_pair((10, 6), weight=0.5)
        self.assertAlmostEqual(metrics["train/backward_objective_mean"], 1.625)
        self.assertAlmostEqual(metrics["optimizer/grad_norm"], 1.5)
        self.assertAlmostEqual(model.weight.item(), 0.515, places=6)


if __name__ == "__main__":
    unittest.main()
