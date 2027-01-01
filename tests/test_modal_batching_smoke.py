"""Actual tiny-Qwen minibatch backward, retained Adam and diagnostic boundaries."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import torch

from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from scripts.modal_batching_smoke import (
    HARD_SECONDS, main, measure_update, memory_fraction, run_smoke, set_checkpointing, smoke_rows,
)
from scripts.modal_qwen_compile_benchmark import snapshot_trainable
from training.config import load_config
from training.optimization import build_optimizer
from training.train import configure_trainable_parameters, initialize_taal_gates
import test_taal_qwen_causal_lm


class BatchingSmokeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        settings = test_taal_qwen_causal_lm.TaalQwen3CausalLMTests().config(
            num_hidden_layers=2, memory_dim=8, memory_conv_kernel_size=4,
            memory_max_write_grad_norm=1.0, memory_pre_rmsnorm=False,
            execution_precision="fp32", max_persistent_kv_tokens=0,
        )
        self.model = TaalQwen3ForCausalLM(settings)
        initialize_taal_gates(self.model, 0.05)
        configure_trainable_parameters(self.model, "taal_only")
        self.model.train()
        self.config = load_config("training/configs/taal/varied_retrieval_answer_only.yaml")
        self.config.training.gradient_checkpointing = True
        self.config.loss.reduction = "example_mean"
        self.rows = []
        for length in (5, 7, 9, 11):
            ids = [2 + index % 7 for index in range(length - 2)] + [11, 39]
            self.rows.append({"example_id": f"tiny-length-{length}", "input_ids": ids,
                              "labels": [-100] * (length - 2) + [11, 39]})

    def test_fit_cap_does_not_accept_free_80gb_upgrade_as_40gb_evidence(self):
        self.assertAlmostEqual(memory_fraction(80 * 2**30), 38 / 80)
        self.assertAlmostEqual(memory_fraction(40 * 2**30), 38 / 40)
        self.assertEqual(memory_fraction(24 * 2**30), 1.0)
        with self.assertRaises(ValueError):
            memory_fraction(0)

    def test_plan_is_bounded_and_does_not_launch(self):
        stream = io.StringIO()
        with redirect_stdout(stream), patch("scripts.modal_batching_smoke.smoke.spawn") as spawn:
            main(2, launch=False)
        plan = json.loads(stream.getvalue())
        self.assertEqual(plan["maximum_campaign_calls"], 2)
        self.assertEqual(plan["maximum_gpu_hours"], HARD_SECONDS / 3600)
        self.assertEqual(plan["B"], [1, 2, 4])
        spawn.assert_not_called()
        with self.assertRaises(ValueError):
            main(3)

    def test_rows_cover_padding_and_maximum_length(self):
        selected = smoke_rows(self.rows)
        self.assertEqual([len(row["input_ids"]) for row in selected["parity"]], [5, 11])
        self.assertEqual(max(len(row["input_ids"]) for row in selected["longest_four"]), 11)
        self.assertEqual(len(selected["mixed_four"]), 4)

    def test_real_B2_loss_gradients_optimizer_and_state_parity(self):
        before = snapshot_trainable(self.model)
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            summary = run_smoke(self.model, self.rows, self.config, 39, Path(directory), time.monotonic() + 60)
            saved = json.loads((Path(directory) / "summary.json").read_text())
            self.assertTrue(saved["complete"])
            self.assertTrue((Path(directory) / "parity-tensors.pt").is_file())
        self.assertTrue(summary["comparison"]["passed"], summary["comparison"]["failed_tensors"])
        self.assertEqual(summary["accepted_batch_sizes"], [1, 2, 4])
        self.assertLess(summary["comparison"]["whole_trainable_update"]["relative_l2_error"], 0.002)
        self.assertEqual(len(summary["measurements"]), 6)
        names = {row["tensor"] for row in summary["comparison"]["tensors"]}
        self.assertIn("real_hidden/0", names)
        self.assertIn("answer_logits/1", names)
        self.assertTrue(any(name.startswith("memory/1/") for name in names))
        self.assertFalse(any(name.startswith("memory/0/") for name in names))
        self.assertTrue(any(name.startswith("parameter_gradients/") for name in names))
        self.assertTrue(any(name.startswith("optimizer/") for name in names))
        for name, value in snapshot_trainable(self.model).items():
            torch.testing.assert_close(value, before[name], atol=0, rtol=0)

    def test_real_B4_keeps_Adam_state_across_two_updates(self):
        set_checkpointing(self.model, True)
        optimizer = build_optimizer(self.model, self.config)
        first = measure_update(self.model, self.rows, self.config, 39, optimizer)
        second = measure_update(self.model, list(reversed(self.rows)), self.config, 39, optimizer)
        self.assertEqual(first["B"], 4)
        self.assertEqual(second["B"], 4)
        self.assertGreater(second["nonzero_gradient_tensors"], 0)
        self.assertTrue(all(float(state["step"]) == 2 for state in optimizer.state.values()))
        self.assertGreater(second["processed_tokens"], second["useful_tokens"])
        self.assertTrue(torch.isfinite(second["tensors"]["loss"]))

    def test_deadline_writes_honest_partial_receipt_and_restores_model(self):
        before = snapshot_trainable(self.model)
        with tempfile.TemporaryDirectory() as directory:
            summary = run_smoke(self.model, self.rows, self.config, 39, Path(directory), time.monotonic() - 1)
            self.assertEqual(summary["status"], "deadline")
            self.assertFalse(summary["complete"])
            self.assertEqual(summary["measurements"], [])
            self.assertTrue((Path(directory) / "summary.json").is_file())
        for name, value in snapshot_trainable(self.model).items():
            torch.testing.assert_close(value, before[name], atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
