"""Real tiny-model acceptance backward and provider continuation boundaries."""

from contextlib import ExitStack, redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from scripts.modal_acceptance import ACCEPTANCE_GPU, accept, acceptance_rows, main, measure_backward
from scripts.retrieval_training_segment import finish_segment
from training.config import load_config
from training.execution import Execution
from training.train import configure_trainable_parameters, initialize_taal_gates
from test_retrieval_segments import save_checkpoint
import test_taal_qwen_causal_lm


class ModalAcceptanceTests(unittest.TestCase):
    def test_gpu_selection_is_validated_before_deployment(self):
        for requested, expected in ((None, "A100-40GB"), ("L4", "L4"), ("H200", None)):
            with self.subTest(requested=requested):
                environment = os.environ.copy()
                environment.pop("FWM_ACCEPTANCE_GPU", None)
                if requested is not None:
                    environment["FWM_ACCEPTANCE_GPU"] = requested
                result = subprocess.run(
                    [sys.executable, "-c", "from scripts.modal_acceptance import ACCEPTANCE_GPU; print(ACCEPTANCE_GPU)"],
                    env=environment, capture_output=True, text=True, timeout=60,
                )
                if expected is None:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("FWM_ACCEPTANCE_GPU must be A100-40GB or L4", result.stderr)
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stdout.strip(), expected)

    def test_request_gpu_cannot_disagree_with_deployment(self):
        other_gpu = "L4" if ACCEPTANCE_GPU == "A100-40GB" else "A100-40GB"
        with self.assertRaisesRegex(ValueError, "request GPU differs"):
            accept.local({}, other_gpu)

    def test_plan_describes_acceptance_instead_of_training(self):
        output = io.StringIO()
        with redirect_stdout(output), patch("scripts.modal_acceptance.accept.spawn") as spawn:
            main(launch=False)
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["requested_gpu"], ACCEPTANCE_GPU)
        self.assertIn(ACCEPTANCE_GPU.lower(), plan["name"])
        self.assertEqual(plan["maximum_gpu_hours"], 0.5)
        self.assertEqual(plan["optimizer_updates"], 0)
        self.assertEqual(plan["samples"], ["longest", "median", "median"])
        self.assertNotIn("epoch_steps", plan)
        spawn.assert_not_called()

    def test_longest_then_repeated_median_backward_preserves_weights(self):
        config = load_config("training/configs/taal/varied_retrieval_answer_only.yaml")
        model = TaalQwen3ForCausalLM(test_taal_qwen_causal_lm.TaalQwen3CausalLMTests().config(execution_precision="fp32"))
        initialize_taal_gates(model, 0.05)
        configure_trainable_parameters(model, "taal_only")
        before = {name: value.detach().clone() for name, value in model.named_parameters()}
        rows = [{"example_id": str(size), "input_ids": [2] * size,
                 "labels": [-100] * (size - 2) + [3, 39]} for size in (5, 8, 11)]
        selected = acceptance_rows(rows)
        self.assertEqual([len(row["input_ids"]) for row in selected], [11, 8, 8])
        with ExitStack() as stack:
            for name in ("synchronize", "reset_peak_memory_stats", "max_memory_allocated", "max_memory_reserved"):
                stack.enter_context(patch(f"torch.cuda.{name}", return_value=0))
            measurements = [measure_backward(model, row, config, torch.device("cpu")) for row in selected]
        self.assertTrue(all(record["nonzero_gradient_tensors"] > 0 for record in measurements))
        self.assertAlmostEqual(measurements[1]["objective_loss"], measurements[2]["objective_loss"], places=6)
        for name, value in model.named_parameters():
            torch.testing.assert_close(value, before[name], atol=0, rtol=0)

    def test_uncapped_planned_allocations_only_for_modal_and_only_with_progress(self):
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory)
            save_checkpoint(checkpoint, 100)
            with patch.dict(os.environ, {"FWM_EXECUTION_PROVIDER": "modal"}):
                self.assertEqual(finish_segment(checkpoint, 90, 400, True, 100, 0), "requeue")
                with self.assertRaises(ValueError):
                    finish_segment(checkpoint, 100, 400, True, 100, 0)
                with self.assertRaises(SystemExit) as stopped:
                    Execution("modal", "campaign", 100, 2).resume_later(0)
                self.assertEqual(stopped.exception.code, 75)
            with patch.dict(os.environ, {"FWM_EXECUTION_PROVIDER": "slurm"}):
                with self.assertRaises(ValueError):
                    finish_segment(checkpoint, 90, 400, True, 100, 0)
                with self.assertRaises(ValueError):
                    Execution("slurm", "123", 100, 2).resume_later(0)
