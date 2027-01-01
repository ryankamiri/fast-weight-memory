"""Full-host one-update replay and diagnostic-only compilation boundaries."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

import architectures.titans.neural_memory as memory_module
from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from scripts.modal_qwen_compile_benchmark import compiled_memory_steps, run_qwen_comparison, snapshot_trainable
from training.config import load_config
from training.train import configure_trainable_parameters, initialize_taal_gates
import test_taal_qwen_causal_lm


class QwenCompileBenchmarkTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        tiny = test_taal_qwen_causal_lm.TaalQwen3CausalLMTests().config(
            memory_dim=128, memory_max_write_grad_norm=1.0, execution_precision="fp32",
            working_memory_size=128, max_persistent_kv_tokens=0, num_hidden_layers=2,
        )
        self.model = TaalQwen3ForCausalLM(tiny)
        initialize_taal_gates(self.model, 0.05)
        configure_trainable_parameters(self.model, "taal_only")
        self.config = load_config("training/configs/taal/varied_retrieval_answer_only.yaml")
        self.row = {"example_id": "tiny-host-parity", "input_ids": [2, 7, 3, 8, 5, 39],
                    "labels": [-100, -100, -100, -100, 5, 39]}

    def test_real_backward_optimizer_state_and_restoration_for_both_clip_policies(self):
        for policy in ("compiled", "eager"):
            with self.subTest(clip_policy=policy), TemporaryDirectory() as directory:
                before = snapshot_trainable(self.model)
                original = memory_module.clip_write_gradient
                summary = run_qwen_comparison(self.model, self.row, self.config, Path(directory),
                                              backend="aot_eager", clip_policy=policy)
                self.assertTrue(summary["complete"])
                self.assertEqual(len(summary["measurements"]), 4)
                self.assertEqual(summary["all_parity_passed"], all(row["passed"] for row in summary["comparisons"]))
                self.assertTrue(summary["comparisons"][1]["passed"])
                keys = {row["tensor"] for row in summary["comparisons"][-1]["tensors"]}
                self.assertIn("answer_logits", keys)
                self.assertTrue(any(key.startswith("memory/1/weights/") for key in keys))
                self.assertTrue(any(key.startswith("optimizer/") for key in keys))
                self.assertIs(memory_module.clip_write_gradient, original)
                for name, value in snapshot_trainable(self.model).items():
                    torch.testing.assert_close(value, before[name], atol=0, rtol=0)

    def test_compilation_context_restores_hooks_even_on_failure(self):
        memories = [layer.taal.neural_memory for layer in self.model.model.layers]
        original_steps = [memory._process_chunk for memory in memories]
        original_clip = memory_module.clip_write_gradient
        with self.assertRaisesRegex(RuntimeError, "fixture"):
            with compiled_memory_steps(self.model, "aot_eager", "eager"):
                raise RuntimeError("fixture")
        self.assertIs(memory_module.clip_write_gradient, original_clip)
        for memory, step in zip(memories, original_steps):
            self.assertEqual(memory._process_chunk, step)


if __name__ == "__main__":
    unittest.main()
