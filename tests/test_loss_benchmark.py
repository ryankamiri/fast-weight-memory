"""EOS-loss replay: preserve objective denominator and isolate zero gradients."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from jaxtyping import Float, Int
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from scripts.modal_loss_benchmark import supervised_row_loss
from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from data.dataloader import CausalLMCollator
from data.retrieval import RetrievalDataset
from scripts.modal_loss_benchmark import PATHS, capture_fixture, compare_tensors, label_cases, measure_loss, replay_benchmark, replay_loss, run_model_loss_comparison
from scripts.modal_qwen_compile_benchmark import measure_qwen_update, snapshot_trainable
from training.checkpoints import ModelCheckpoints
from training.config import load_config
from training.engine import Progress, build_scheduler
from training.optimization import build_optimizer
from training.resume import TrainingState
from training.train import configure_trainable_parameters, initialize_taal_gates
import test_taal_qwen_causal_lm


class LossBenchmarkTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(19)
        self.head = torch.nn.Linear(5, 13, bias=False)
        self.hidden: Float[torch.Tensor, "10 5"] = torch.randn(10, 5)
        self.labels: Int[torch.Tensor, "2 6"] = torch.tensor(
            [[-100, -100, 4, 5, 12, 3], [-100, 8, 12, -100, 6, 12]]
        )

    def test_all_paths_match_weighted_token_oracle_and_gradients(self):
        for trainable in (False, True):
            self.head.weight.requires_grad_(trainable)
            for case, labels in label_cases(self.labels, 12).items():
                for weight in (0.0, 0.1, 1.0):
                    hidden = self.hidden.detach().clone().requires_grad_(True)
                    targets = labels[:, 1:].reshape(-1)
                    losses = F.cross_entropy(self.head(hidden), targets, reduction="none")
                    expected = (losses * torch.where(targets == 12, weight, 1.0)).sum() / (targets != -100).sum()
                    parameters = (hidden, self.head.weight) if trainable else (hidden,)
                    reference_grad = torch.autograd.grad(expected, parameters)
                    for path in PATHS:
                        with self.subTest(trainable=trainable, case=case, weight=weight, path=path):
                            _, values = measure_loss(path, self.head, self.hidden, labels, 12, weight)
                            torch.testing.assert_close(values["loss"], expected.detach())
                            torch.testing.assert_close(values["hidden_gradient"], reference_grad[0])
                            if trainable:
                                torch.testing.assert_close(values["head_gradient"], reference_grad[1])

    def test_masked_eos_has_exact_zero_gradient_and_original_denominator(self):
        labels: Int[torch.Tensor, "1 4"] = torch.tensor([[-100, -100, 4, 12]])
        hidden = self.hidden[:3].clone().requires_grad_(True)
        answer_ce: Float[torch.Tensor, ""] = F.cross_entropy(self.head(hidden[1:2]), torch.tensor([4]))
        for path in ("single_fused", "supervised_fused"):
            result = replay_loss(path, self.head, hidden, labels, 12, 0.0)
            torch.testing.assert_close(result, answer_ce / 2)
            record, values = measure_loss(path, self.head, hidden, labels, 12, 0.0)
            self.assertEqual(record["eos_gradient_nonzero_elements"], 0)
            self.assertEqual(record["ignored_gradient_nonzero_elements"], 0)
            self.assertGreater(int(values["hidden_gradient"][1].count_nonzero()), 0)

    def test_all_eos_zero_is_connected_exact_zero_for_head_and_hidden(self):
        labels = label_cases(self.labels, 12)["all_eos"]
        for path in ("dense_supervised", "single_fused", "supervised_fused"):
            record, values = measure_loss(path, self.head, self.hidden, labels, 12, 0.0)
            self.assertEqual(record["loss"], 0.0)
            self.assertEqual(int(values["hidden_gradient"].count_nonzero()), 0)
            self.assertEqual(int(values["head_gradient"].count_nonzero()), 0)

    def test_candidate_loss_matches_oracle_including_frozen_head_and_zero_eos(self):
        for trainable in (False, True):
            self.head.weight.requires_grad_(trainable)
            for labels in label_cases(self.labels, 12).values():
                for weight in (0.0, 0.1, 1.0):
                    hidden = self.hidden.clone().requires_grad_(True)
                    expected = replay_loss("dense_supervised", self.head, hidden, labels, 12, weight)
                    actual = supervised_row_loss(self.head, hidden, labels, 12, weight)
                    torch.testing.assert_close(actual, expected)
                    parameters = (hidden, self.head.weight) if trainable else (hidden,)
                    expected_grad = torch.autograd.grad(expected, parameters)
                    actual_grad = torch.autograd.grad(actual, parameters)
                    for actual_value, expected_value in zip(actual_grad, expected_grad):
                        torch.testing.assert_close(actual_value, expected_value)
                    targets = labels[:, 1:].reshape(-1)
                    self.assertEqual(int(actual_grad[0][targets == -100].count_nonzero()), 0)
                    if weight == 0:
                        self.assertEqual(int(actual_grad[0][targets == 12].count_nonzero()), 0)
                    if weight == 0 and bool((targets[targets != -100] == 12).all()):
                        self.assertEqual(float(actual.detach()), 0.0)
                        self.assertTrue(all(int(value.count_nonzero()) == 0 for value in actual_grad))

    def test_candidate_loss_handles_dense_supervision_and_rejects_empty_supervision(self):
        labels = self.labels.masked_fill(self.labels == -100, 3)
        hidden = self.hidden.clone().requires_grad_(True)
        expected: Float[torch.Tensor, ""] = F.cross_entropy(self.head(hidden), labels[:, 1:].reshape(-1))
        torch.testing.assert_close(supervised_row_loss(self.head, hidden, labels), expected)
        with self.assertRaisesRegex(ValueError, "supervised target"):
            supervised_row_loss(self.head, hidden, self.labels * 0 - 100)
        with self.assertRaisesRegex(ValueError, "EOS token ID"):
            supervised_row_loss(self.head, hidden, labels, eos_weight=0)

    def test_subtraction_can_erase_a_small_answer_loss(self):
        head = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            head.weight.copy_(torch.tensor([[10.0, 0.0], [0.0, 0.0]]))
        hidden: Float[torch.Tensor, "2 2"] = torch.tensor([[1.0, 0.0], [100000.0, 0.0]], requires_grad=True)
        labels: Int[torch.Tensor, "1 3"] = torch.tensor([[-100, 0, 1]])
        expected = replay_loss("dense_supervised", head, hidden, labels, 1, 0.0)
        current = replay_loss("current_subtractive", head, hidden, labels, 1, 0.0)
        self.assertGreater(float(expected.detach()), 1e-5)
        self.assertEqual(float(current.detach()), 0.0)
        for path in ("single_fused", "supervised_fused"):
            torch.testing.assert_close(replay_loss(path, head, hidden, labels, 1, 0.0), expected, atol=0, rtol=0)
        torch.testing.assert_close(supervised_row_loss(head, hidden, labels, 1, 0.0), expected, atol=0, rtol=0)

    def test_invalid_inputs_fail_before_measurement(self):
        for weight in (-1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                replay_loss("single_fused", self.head, self.hidden, self.labels, 12, weight)
        with self.assertRaisesRegex(ValueError, "supervised target"):
            replay_loss("single_fused", self.head, self.hidden, self.labels * 0 - 100, 12, 0)
        with self.assertRaisesRegex(ValueError, "shifted labels"):
            replay_loss("single_fused", self.head, self.hidden[:2], self.labels, 12, 0)
        with self.assertRaisesRegex(ValueError, "Unknown"):
            replay_loss("invalid", self.head, self.hidden, self.labels, 12, 0)

    def test_capture_replays_actual_tiny_qwen_hidden_states_without_updates(self):
        config = test_taal_qwen_causal_lm.TaalQwen3CausalLMTests().config(execution_precision="fp32")
        model = TaalQwen3ForCausalLM(config).train()
        row = {"example_id": "fixture", "input_ids": [1, 3, 8, 9, 39], "labels": [-100, -100, -100, 9, 39]}
        original = {name: value.detach().clone() for name, value in model.named_parameters()}
        expected = model(input_ids=torch.tensor([row["input_ids"]]), labels=torch.tensor([row["labels"]])).loss
        with TemporaryDirectory() as directory:
            head, hidden, labels, metadata = capture_fixture(model, row, Path(directory))
            actual = replay_loss("current_subtractive", head, hidden, labels, 39, 1.0)
            torch.testing.assert_close(actual, expected)
            fixture = torch.load(Path(directory) / "hidden-replay.pt", weights_only=True)
            torch.testing.assert_close(fixture["hidden"], hidden, atol=0, rtol=0)
            self.assertEqual(metadata["hidden_shape"], [4, 16])
            self.assertEqual(len(metadata["head_sha256"]), 64)
        for name, value in model.named_parameters():
            torch.testing.assert_close(value, original[name], atol=0, rtol=0)

    def test_full_model_replay_restores_learned_optimizer_rng_and_cursor(self):
        tiny = test_taal_qwen_causal_lm.TaalQwen3CausalLMTests().config(
            memory_max_write_grad_norm=1.0, execution_precision="fp32", working_memory_size=128,
        )
        model = TaalQwen3ForCausalLM(tiny)
        initialize_taal_gates(model, 0.05)
        configure_trainable_parameters(model, "taal_only")
        config = load_config("training/configs/taal/varied_retrieval_answer_only.yaml")
        rows = [{"example_id": f"row-{index}", "input_ids": [2] * length + [5, 39],
                 "labels": [-100] * length + [5, 39]} for index, length in enumerate((4, 6, 5))]
        dataset = RetrievalDataset(rows, 42, False, {"fixture": "loss-replay"})
        loader = DataLoader(dataset, batch_size=1, num_workers=0, collate_fn=CausalLMCollator(),
                            generator=torch.Generator().manual_seed(42))
        optimizer = build_optimizer(model, config)
        scheduler = build_scheduler(optimizer, config)
        measure_qwen_update(model, rows[0], config, snapshot_trainable(model), optimizer, scheduler)
        dataset.cursor = 1
        progress = Progress(step=1, examples_seen=1, tokens_seen=6, supervised_tokens_seen=2)
        state = TrainingState(optimizer, scheduler, loader)
        before = snapshot_trainable(model)
        with TemporaryDirectory() as directory, patch("builtins.print"):
            config.checkpoints.output_dir = directory
            checkpoints = ModelCheckpoints(config, "source", state)
            checkpoints.save(model, progress, "diagnostic-source-step-1")
            checkpoint = Path(directory) / "source/diagnostic-source-step-1"
            summary = run_model_loss_comparison(model, config, loader, checkpoint, Path(directory) / "report")
            self.assertTrue(summary["complete"])
            self.assertTrue(summary["all_parity_passed"])
            self.assertEqual(len(summary["measurements"]), 12)
            self.assertTrue(all(row["example_id"] == "row-1" for row in summary["measurements"]))
            self.assertTrue(all(row["optimizer_step"] == 2 for row in summary["measurements"]))
            self.assertTrue(all(abs(row["learning_rates"][0] - 0.00006) < 1e-10 for row in summary["measurements"]))
            self.assertEqual(summary["initial_state"]["data"]["cursor"], 1)
        self.assertEqual(loader.dataset.cursor, 1)
        for name, value in snapshot_trainable(model).items():
            torch.testing.assert_close(value, before[name], atol=0, rtol=0)

    def test_report_rejects_nan_and_persists_every_condition_without_parameter_updates(self):
        report = compare_tensors({"loss": torch.tensor(float("nan"))}, {"loss": torch.tensor(1.0)})
        self.assertFalse(report["passed"])
        self.assertIsNone(report["tensors"]["loss"]["maximum_absolute_error"])
        original = self.head.weight.detach().clone()
        original_flag = self.head.weight.requires_grad
        with TemporaryDirectory() as directory, patch("builtins.print"):
            summary = replay_benchmark(self.head, self.hidden, self.labels, 12, Path(directory), repeats=1, warmup=0)
            self.assertTrue(summary["complete"])
            self.assertEqual(len(summary["parity"]), 2 * 3 * 3 * 4)
            self.assertEqual(len(summary["performance"]), 2 * 3 * 3 * 4)
            self.assertTrue((Path(directory) / "timings.jsonl").is_file())
            self.assertTrue((Path(directory) / "parity.jsonl").is_file())
            self.assertTrue((Path(directory) / "summary.json").is_file())
            self.assertTrue(all(row["comparison"]["passed"] for row in summary["parity"]))
            self.assertTrue(all(row["passed"] for row in summary["parity"] if row["path"] != "current_subtractive"))
        self.assertEqual(self.head.weight.requires_grad, original_flag)
        torch.testing.assert_close(self.head.weight, original, atol=0, rtol=0)
