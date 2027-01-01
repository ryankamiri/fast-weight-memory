"""Finite learned-model chunk/batch measurements and bounded probe behavior."""

import ast
import json
import os
import subprocess
import sys
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import torch

from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from scripts.modal_retrieval_efficiency import CONDITIONS, check_cached_chunk_execution, efficiency_recipe, efficiency_rows, run_efficiency
from training.config import load_config
from training.train import configure_trainable_parameters, initialize_taal_gates
import test_taal_qwen_causal_lm


class RetrievalEfficiencyTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.rows = []
        for index in range(40):
            length = 8 + index % 5
            self.rows.append({"example_id": f"row-{index}", "input_ids": [2] * (length - 2) + [11, 39],
                              "labels": [-100] * (length - 2) + [11, 39]})
        self.config = load_config("training/configs/taal/varied_retrieval_input_rmsnorm.yaml")
        self.config.loss.reduction = "example_mean"
        self.config.loss.eos_weight = 1.0

    def test_supported_conditions_do_three_finite_updates(self):
        for B, C, prompt_weight in [(B, C, 0.0) for B, C in CONDITIONS] + [(16, 1, 0.1)]:
            with self.subTest(B=B, C=C, prompt_weight=prompt_weight), tempfile.TemporaryDirectory() as directory:
                settings = test_taal_qwen_causal_lm.TaalQwen3CausalLMTests().config(
                    num_hidden_layers=2, memory_dim=8, memory_conv_kernel_size=4,
                    memory_chunk_size=C, memory_max_write_grad_norm=1.0, memory_pre_rmsnorm=True,
                    execution_precision="fp32", max_persistent_kv_tokens=0)
                model = TaalQwen3ForCausalLM(settings)
                initialize_taal_gates(model, 0.05)
                configure_trainable_parameters(model, "taal_only")
                model.train()
                parity = check_cached_chunk_execution(model, {"input_ids": [2, 3, 4] * 8})
                self.assertEqual(parity["top1_disagreements"], 0)
                self.config.data.batch_size = B
                self.config.loss.prompt_weight = prompt_weight
                self.config.model.memory_chunk_size = C
                result = run_efficiency(model, self.rows, self.config, 39, Path(directory), time.monotonic() + 90)
                self.assertTrue(result["complete"])
                self.assertEqual(len(result["measurements"]), 3)
                self.assertEqual([m["warmup"] for m in result["measurements"]], [True, False, False])
                self.assertGreater(result["examples_per_training_second"], 0)
                self.assertGreater(result["padding_fraction"], 0)
                self.assertFalse(result["profile_complete"])

    def test_gpu_environment_is_on_function_not_local_source_image(self):
        source = Path("scripts/modal_retrieval_efficiency.py").read_text()
        module = ast.parse(source)
        probe = next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "probe")
        options = {item.arg: item.value for item in probe.decorator_list[0].keywords}
        self.assertEqual(ast.unparse(options["image"]), "image")
        self.assertEqual(ast.unparse(options["env"]), "{'TAAL_EFFICIENCY_GPU': GPU}")
        self.assertNotIn("image.env(", source)

    def test_gpu_deployment_selection_is_bounded(self):
        code = ("import json; from scripts import modal_retrieval_efficiency as m; "
                "print(json.dumps([m.GPU, m.HARD_SECONDS, m.app.name]))")
        for gpu, seconds, name in [("A100-40GB", 600, "taal-learned-retrieval-efficiency"),
                                    ("L4", 480, "taal-c8-l4-efficiency")]:
            env = dict(os.environ, TAAL_EFFICIENCY_GPU=gpu)
            env.pop("TAAL_EFFICIENCY_APP_NAME", None)
            result = subprocess.run([sys.executable, "-c", code], env=env,
                                    capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(result.stdout), [gpu, seconds, name])
        result = subprocess.run([sys.executable, "-c", code],
                                env=dict(os.environ, TAAL_EFFICIENCY_GPU="H200"),
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("supports only A100-40GB or L4", result.stderr)

    def test_short_rows_and_unique_ids(self):
        selected = efficiency_rows(self.rows + [{"example_id": "long", "input_ids": [1] * 321}], 32)
        self.assertEqual(len(selected), 32)
        self.assertNotIn("long", [r["example_id"] for r in selected])
        with self.assertRaises(ValueError):
            efficiency_rows(self.rows[:3], 16)

    def test_expired_deadline_does_not_call_update(self):
        self.config.data.batch_size = 16
        with tempfile.TemporaryDirectory() as directory, patch("scripts.modal_retrieval_efficiency.measure_update") as measure:
            result = run_efficiency(torch.nn.Linear(1, 1), self.rows, self.config, 39,
                                    Path(directory), time.monotonic() - 1)
            self.assertFalse(result["complete"])
            self.assertEqual(result["status"], "deadline")
            measure.assert_not_called()

    def test_recipe_registers_explicit_cadence_change_and_sqrt_lr(self):
        metadata = {"training_config": self.config.to_dict()}
        for B, C in CONDITIONS:
            with tempfile.TemporaryDirectory() as directory:
                result = efficiency_recipe(metadata, Path("checkpoints/parent/snapshot"), B, C, Path(directory))
                self.assertEqual(result.model.memory_chunk_size, C)
                self.assertAlmostEqual(result.optimizer.lr, 0.0012 * (B / 16) ** 0.5)
                self.assertEqual(result.loss.eos_weight, 1)
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            efficiency_recipe(metadata, Path("parent"), 64, 1, Path(directory))

    def test_chunking_cannot_silently_disable_write_clipping(self):
        for chunk_size in (4, 8):
            with tempfile.TemporaryDirectory() as directory:
                config = efficiency_recipe({"training_config": self.config.to_dict()}, Path("parent"), 16, chunk_size, Path(directory))
                self.assertEqual(config.model.memory_max_write_grad_norm, 1.0)
                self.assertEqual(config.model.memory_chunk_size, chunk_size)

    def test_prompt_ntp_recipe_is_bounded_to_B16(self):
        with tempfile.TemporaryDirectory() as directory:
            metadata = {"training_config": self.config.to_dict()}
            config = efficiency_recipe(metadata, Path("parent"), 16, 1, Path(directory), 0.1)
            self.assertEqual(config.loss.prompt_weight, 0.1)
            with self.assertRaises(ValueError):
                efficiency_recipe(metadata, Path("parent"), 32, 1, Path(directory), 0.1)
