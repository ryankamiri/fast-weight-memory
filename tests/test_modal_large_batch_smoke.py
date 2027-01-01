"""Large physical batches, retained Adam state and bounded smoke receipts."""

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
from scripts.modal_large_batch_smoke import (
    BATCH_SIZES, HARD_SECONDS, START_WORK_SECONDS, large_batch_rows, main, run_large_batch_smoke,
)
from training.config import load_config
from training.optimization import build_optimizer
from training.train import configure_trainable_parameters, initialize_taal_gates
import test_taal_qwen_causal_lm


class LargeBatchSmokeTests(unittest.TestCase):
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
        for index in range(40):
            length = 5 + index % 8
            ids = [2 + (index + offset) % 7 for offset in range(length - 2)] + [11, 39]
            self.rows.append({"example_id": f"tiny-{index:03d}", "input_ids": ids,
                              "labels": [-100] * (length - 2) + [11, 39]})

    def test_real_large_batches_retain_Adam_and_do_not_claim_parity(self):
        for B in BATCH_SIZES:
            with self.subTest(B=B), tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
                self.config.data.batch_size = B
                optimizers = []

                def record_optimizer(model, config):
                    optimizer = build_optimizer(model, config)
                    optimizers.append(optimizer)
                    return optimizer

                with patch("scripts.modal_large_batch_smoke.build_optimizer", side_effect=record_optimizer):
                    result = run_large_batch_smoke(self.model, self.rows, self.config, 39, B,
                                                  Path(directory), time.monotonic() + 60,
                                                  source_sha256="a" * 64)
                self.assertTrue(result["complete"])
                self.assertTrue(result["fit_passed"])
                self.assertFalse(result["strict_parity_tested"])
                self.assertNotIn("parity_passed", result)
                self.assertEqual(result["accepted_batch_sizes"], [B])
                self.assertEqual(result["completed_required_updates"], 2)
                self.assertEqual(result["mixed_length_status"], "passed")
                self.assertEqual(len(optimizers), 1)
                self.assertTrue(all(float(state["step"]) == 3 for state in optimizers[0].state.values()))
                self.assertEqual(len(result["measurements"]), 3)
                for measurement in result["measurements"]:
                    self.assertEqual(measurement["B"], B)
                    self.assertEqual(len(set(measurement["example_ids"])), B)
                    self.assertGreater(measurement["nonzero_gradient_tensors"], 0)
                    self.assertGreater(measurement["timing"]["training_seconds"], 0)
                mixed = result["measurements"][-1]
                self.assertGreater(mixed["processed_tokens"], mixed["useful_tokens"])
                self.assertEqual(json.loads((Path(directory) / "summary.json").read_text()), result)

    def test_rows_are_distinct_and_cover_full_length_range(self):
        for B in BATCH_SIZES:
            selected = large_batch_rows(self.rows, B)
            self.assertEqual(len(selected["longest"]), B)
            self.assertEqual(len({row["example_id"] for row in selected["mixed"]}), B)
            self.assertEqual(len(selected["mixed"][0]["input_ids"]), 5)
            self.assertEqual(len(selected["mixed"][-1]["input_ids"]), 12)
        for B in (2, 64, True):
            with self.assertRaises(ValueError):
                large_batch_rows(self.rows, B)
        with self.assertRaises(ValueError):
            large_batch_rows(self.rows[:7], 8)
        with self.assertRaises(ValueError):
            large_batch_rows(self.rows + [self.rows[0]], 8)

    def test_expired_budget_writes_partial_receipt_without_training(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("scripts.modal_large_batch_smoke.measure_update") as measure:
                result = run_large_batch_smoke(self.model, self.rows, self.config, 39, 8,
                                              Path(directory), time.monotonic() - 1)
            measure.assert_not_called()
            self.assertEqual(result["status"], "deadline")
            self.assertFalse(result["complete"])
            self.assertFalse(result["fit_passed"])
            self.assertEqual(result["accepted_batch_sizes"], [])
            self.assertTrue((Path(directory) / "summary.json").is_file())

    def test_optional_case_can_be_skipped_after_two_completed_updates(self):
        clock = [0.0]

        def completed_update(*args, **kwargs):
            clock[0] += 6
            return {"tensors": {}, "B": 8}

        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            with patch("scripts.modal_large_batch_smoke.time.monotonic", side_effect=lambda: clock[0]):
                with patch("scripts.modal_large_batch_smoke.measure_update", side_effect=completed_update) as measure:
                    result = run_large_batch_smoke(self.model, self.rows, self.config, 39, 8,
                                                  Path(directory), 10)
            self.assertEqual(measure.call_count, 2)
            self.assertTrue(result["complete"])
            self.assertTrue(result["fit_passed"])
            self.assertEqual(result["mixed_length_status"], "skipped_start_work_deadline")

    def test_oom_keeps_completed_measurements_but_rejects_fit(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            responses = [{"tensors": {}, "B": 8}, torch.cuda.OutOfMemoryError("bounded smoke OOM")]
            with patch("scripts.modal_large_batch_smoke.measure_update", side_effect=responses):
                result = run_large_batch_smoke(self.model, self.rows, self.config, 39, 8,
                                              Path(directory), time.monotonic() + 60)
            self.assertEqual(result["status"], "oom")
            self.assertFalse(result["fit_passed"])
            self.assertEqual(result["completed_required_updates"], 1)
            self.assertEqual(len(result["measurements"]), 1)
            self.assertEqual(result["accepted_batch_sizes"], [])

    def test_dry_plan_does_not_launch_and_has_fixed_bounds(self):
        stream = io.StringIO()
        with redirect_stdout(stream), patch("scripts.modal_large_batch_smoke.smoke.spawn") as spawn:
            main(16)
        plan = json.loads(stream.getvalue())
        self.assertEqual(plan["physical_B"], 16)
        self.assertEqual(plan["maximum_gpu_hours"], HARD_SECONDS / 3600)
        self.assertEqual(HARD_SECONDS, 900)
        self.assertEqual(START_WORK_SECONDS, 720)
        self.assertFalse(plan["strict_parity_tested"])
        spawn.assert_not_called()


if __name__ == "__main__":
    unittest.main()
