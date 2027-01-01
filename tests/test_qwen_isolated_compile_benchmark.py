"""Compiled trials must not alter the eager canonical training trajectory."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

import architectures.taal.qwen.retrieval_loss as loss_module
from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from data.dataloader import CausalLMCollator
from data.retrieval import RetrievalDataset
from scripts.modal_qwen_compile_benchmark import measure_qwen_update, snapshot_trainable
from scripts.modal_qwen_isolated_compile_benchmark import run_isolated_comparison
from training.checkpoints import ModelCheckpoints
from training.config import load_config
from training.engine import Progress, build_scheduler
from training.optimization import build_optimizer
from training.resume import TrainingState
from training.train import configure_trainable_parameters, initialize_taal_gates
import test_taal_qwen_causal_lm


class IsolatedCompileTests(unittest.TestCase):
    def test_selected_steps_restore_prestate_and_advance_only_eager_with_historical_loss(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        tiny = test_taal_qwen_causal_lm.TaalQwen3CausalLMTests().config(
            memory_dim=16, memory_max_write_grad_norm=1.0, execution_precision="fp32",
            working_memory_size=128, max_persistent_kv_tokens=0, num_hidden_layers=2,
        )
        model = TaalQwen3ForCausalLM(tiny)
        initialize_taal_gates(model, 0.05)
        configure_trainable_parameters(model, "taal_only")
        config = load_config("training/configs/taal/varied_retrieval_answer_only.yaml")
        rows = [{"example_id": f"ordered-{index}", "input_ids": [2] * (size - 2) + [5 + index, 39],
                 "labels": [-100] * (size - 2) + [5 + index, 39]}
                for index, size in enumerate((5, 7, 6, 8, 5, 9, 6, 7))]
        dataset = RetrievalDataset(rows, 42, False, {"fixture": "isolated-prestate"})
        loader = DataLoader(dataset, batch_size=1, num_workers=0, collate_fn=CausalLMCollator(),
                            generator=torch.Generator().manual_seed(42))
        optimizer = build_optimizer(model, config)
        scheduler = build_scheduler(optimizer, config)
        measure_qwen_update(model, rows[0], config, snapshot_trainable(model), optimizer, scheduler)
        dataset.cursor = 1
        progress = Progress(step=1, examples_seen=1, tokens_seen=5, supervised_tokens_seen=2)
        state = TrainingState(optimizer, scheduler, loader)
        with TemporaryDirectory() as directory:
            config.checkpoints.output_dir = directory
            checkpoints = ModelCheckpoints(config, "source", state)
            checkpoints.save(model, progress, "diagnostic-source-step-1")
            source = Path(directory) / "source/diagnostic-source-step-1"
            before = snapshot_trainable(model)
            outputs = []
            with patch.object(loss_module, "weighted_token_loss", side_effect=AssertionError("Production loss must not run")) as production:
                for backend, selected in (("eager", (0,)), ("aot_eager", (3, 4, 5))):
                    output = Path(directory) / backend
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
