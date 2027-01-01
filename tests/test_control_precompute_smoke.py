"""Local actual-model parity and early-deadline coverage for the bounded probe."""
from pathlib import Path
import tempfile
import time
import unittest

import torch

from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from scripts.modal_control_precompute_smoke import run_comparison
from training.config import load_config
from training.train import configure_trainable_parameters, initialize_taal_gates
import test_taal_qwen_causal_lm


class ControlPrecomputeSmokeTests(unittest.TestCase):
    def test_actual_tiny_model_comparison_and_deadline_restore(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        settings = test_taal_qwen_causal_lm.TaalQwen3CausalLMTests().config(
            num_hidden_layers=2, memory_max_write_grad_norm=1.0, memory_pre_rmsnorm=True,
            execution_precision="fp32", max_persistent_kv_tokens=0)
        model = TaalQwen3ForCausalLM(settings).train()
        initialize_taal_gates(model, 0.05)
        configure_trainable_parameters(model, "taal_only")
        config = load_config("training/configs/taal/varied_retrieval_input_rmsnorm.yaml")
        config.data.batch_size = 16
        config.model.memory_chunk_size = 1
        config.loss.reduction = "example_mean"
        config.loss.eos_weight = 1.0
        rows = [{"example_id": f"sample-{i}", "input_ids": [2] * (8+i%3) + [11,39],
                 "labels": [-100] * (8+i%3) + [11,39]} for i in range(32)]
        initial = {name: p.detach().clone() for name,p in model.named_parameters()}
        with tempfile.TemporaryDirectory() as directory:
            result = run_comparison(model, rows, config, 39, Path(directory), time.monotonic()+90)
            self.assertTrue(result["complete"])
            self.assertTrue(result["parity_passed"], result["comparison"]["failed_tensors"])
            self.assertEqual(len(result["measurements"]), 4)
            self.assertGreater(result["training_speedup"], 0)
            result = run_comparison(model, rows, config, 39, Path(directory), time.monotonic()-1)
            self.assertEqual(result["status"], "deadline")
            self.assertEqual(result["measurements"], [])
        self.assertTrue(all(not layer.taal.neural_memory.precompute_controls for layer in model.model.layers))
        for name,p in model.named_parameters():
            torch.testing.assert_close(p, initial[name], atol=0, rtol=0)
