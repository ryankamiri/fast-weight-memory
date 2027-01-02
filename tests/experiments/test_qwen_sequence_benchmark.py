"""Resume learned Qwen/Adam state across matched variable-length diagnostic branches."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

import architectures.taal.qwen.retrieval_loss as loss_module
from scripts.modal_qwen_isolated_compile_benchmark import run_isolated_comparison
from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from data.dataloader import CausalLMCollator
from data.retrieval import RetrievalDataset
from scripts.modal_qwen_compile_benchmark import measure_qwen_update, snapshot_trainable
from scripts.modal_qwen_sequence_benchmark import run_sequence_comparison, update_error_summary
from training.checkpoints import ModelCheckpoints
from training.config import load_config
from training.engine import Progress, build_scheduler
from training.optimization import build_optimizer
from training.resume import TrainingState
from training.train import configure_trainable_parameters, initialize_taal_gates
from tests.taal_fixtures import tiny_config


class QwenSequenceBenchmarkTests(unittest.TestCase):
    def resumed_sequence(self, name):
        # Both trials compile the same chunk function with different shapes.
        # Give each a fresh graph cache, independent of test order.
        torch.compiler.reset()
        self.addCleanup(torch.compiler.reset)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        torch.set_num_threads(1)
        torch.manual_seed(42)
        tiny = tiny_config(
            memory_dim=16, memory_max_write_grad_norm=1.0, execution_precision="fp32",
            working_memory_size=128, max_persistent_kv_tokens=0, num_hidden_layers=2,
        )
        model = TaalQwen3ForCausalLM(tiny)
        initialize_taal_gates(model, 0.05)
        configure_trainable_parameters(model, "taal_only")
        config = load_config("training/configs/taal/varied_retrieval_answer_only.yaml")
        rows = [{"example_id": f"ordered-{index}", "input_ids": [2] * (length - 2) + [5 + index, 39],
                 "labels": [-100] * (length - 2) + [5 + index, 39]}
                for index, length in enumerate((5, 7, 6, 8, 5, 9, 6, 7))]
        dataset = RetrievalDataset(rows, 42, False, {"fixture": name})
        loader = DataLoader(dataset, batch_size=1, num_workers=0, collate_fn=CausalLMCollator(),
                            generator=torch.Generator().manual_seed(42))
        optimizer = build_optimizer(model, config)
        scheduler = build_scheduler(optimizer, config)
        measure_qwen_update(model, rows[0], config, snapshot_trainable(model), optimizer, scheduler)
        dataset.cursor = 1
        progress = Progress(step=1, tokens_seen=5, examples_seen=1, supervised_tokens_seen=2)
        state = TrainingState(optimizer, scheduler, loader)
        config.checkpoints.output_dir = str(self.directory)
        checkpoints = ModelCheckpoints(config, "source", state)
        checkpoints.save(model, progress, "diagnostic-source-step-1")
        checkpoint = self.directory / "source/diagnostic-source-step-1"
        before = snapshot_trainable(model)
        return model, config, loader, checkpoint, before

    def test_six_resumed_updates_keep_real_order_scheduler_and_model_restore(self):
        model, config, loader, checkpoint, before = self.resumed_sequence("variable-length")
        output = self.directory / "diagnostic"
        summary = run_sequence_comparison(model, config, loader, checkpoint, output, backend="aot_eager")
        self.assertTrue(summary["complete"])
        self.assertEqual(summary["initial_states"]["eager"], summary["initial_states"]["compiled"])
        self.assertEqual(len(summary["measurements"]), 12)
        for mode in ("eager", "compiled"):
            measured = [row for row in summary["measurements"] if row["mode"] == mode]
            self.assertEqual([row["example_id"] for row in measured], [f"ordered-{i}" for i in range(1, 7)])
            self.assertEqual([row["input_tokens"] for row in measured], [7, 6, 8, 5, 9, 6])
            self.assertEqual([row["step"] for row in measured], list(range(2, 8)))
            self.assertAlmostEqual(measured[0]["learning_rates"][0], config.optimizer.lr * 0.2)
            self.assertAlmostEqual(measured[-1]["learning_rates"][0], config.optimizer.lr * 0.7)
            final = torch.load(output / f"final-{mode}-trainer-state.pt", weights_only=False)
            self.assertEqual(final["progress"]["step"], 7)
            self.assertEqual(final["data"]["cursor"], 7)
            self.assertTrue(all(float(value["step"]) == 7 for value in final["optimizer"]["state"].values()))
        self.assertEqual(loader.dataset.cursor, 1)
        for name, value in snapshot_trainable(model).items():
            torch.testing.assert_close(value, before[name], atol=0, rtol=0)
        self.assertTrue(all("whole_trainable_update" in row for row in summary["comparisons"]))

    def test_selected_steps_restore_prestate_and_advance_only_eager_with_historical_loss(self):
        model, config, loader, source, before = self.resumed_sequence("isolated-prestate")
        outputs = []
        with patch.object(loss_module, "weighted_token_loss", side_effect=AssertionError("Production loss must not run")) as production:
            for backend, selected in (("eager", (0,)), ("aot_eager", (3, 4, 5))):
                output = self.directory / backend
                summary = run_isolated_comparison(model, config, loader, source, output,
                                                  selected_offsets=selected, backend=backend)
                self.assertTrue(summary["complete"])
                self.assertEqual([r["step"] for r in summary["canonical"]], list(range(2, 8)))
                self.assertEqual([r["input_tokens"] for r in summary["canonical"]], [7, 6, 8, 5, 9, 6])
                self.assertEqual([r["offset"] for r in summary["comparisons"]], list(selected))
                for comparison in summary["comparisons"]:
                    self.assertEqual(comparison["eager"]["initial_state"], comparison["compiled"]["initial_state"])
                    self.assertIn("whole_trainable_update", comparison)
                outputs.append(output)
                self.assertIs(loss_module.weighted_token_loss, production)
                self.assertEqual(loader.dataset.cursor, 1)
                for name, value in snapshot_trainable(model).items():
                    torch.testing.assert_close(value, before[name], atol=0, rtol=0)
            production.assert_not_called()
        final = [torch.load(path / "final-eager-replay-state/model_state.pt", weights_only=True) for path in outputs]
        for name, value in final[0]["trainable"].items():
            torch.testing.assert_close(final[1]["trainable"][name], value, atol=0, rtol=0)
        trainer = [torch.load(path / "final-eager-replay-state/trainer_state.pt", weights_only=False) for path in outputs]
        self.assertEqual(trainer[0]["progress"], trainer[1]["progress"])
        self.assertEqual(trainer[0]["scheduler"], trainer[1]["scheduler"])
        for parameter_id, fields in trainer[0]["optimizer"]["state"].items():
            for name, value in fields.items():
                torch.testing.assert_close(trainer[1]["optimizer"]["state"][parameter_id][name], value, atol=0, rtol=0)

    def test_whole_update_error_weights_coordinates_instead_of_tensor_ratios(self):
        reference = {"parameter_update/large": torch.tensor([3.0, 4.0]),
                     "parameter_update/tiny": torch.tensor([1e-9]),
                     "unrelated": torch.tensor([100.0])}
        candidate = {"parameter_update/large": torch.tensor([3.0, 5.0]),
                     "parameter_update/tiny": torch.tensor([2e-9]),
                     "unrelated": torch.tensor([900.0])}
        result = update_error_summary(reference, candidate)
        self.assertAlmostEqual(result["absolute_l2_error"], 1.0)
        self.assertAlmostEqual(result["reference_l2_norm"], 5.0)
        self.assertAlmostEqual(result["relative_l2_error"], 0.2)
