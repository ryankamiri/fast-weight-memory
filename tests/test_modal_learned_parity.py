"""Learned weights, fixed-token paths, compact outputs and bounded execution."""

from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from jaxtyping import Float
import torch

from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from evaluation.storage import file_sha256
from scripts.modal_learned_parity import checkpoint_receipt, logit_details, run_replay, run_full_prompt_followup, select_rows, main, followup_main, PATHS
from training.train import configure_trainable_parameters, initialize_taal_gates
from tests.test_retrieval_exposure import TinyTokenizer
from tests import test_taal_qwen_causal_lm


class LearnedParityTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        config = test_taal_qwen_causal_lm.TaalQwen3CausalLMTests().config(
            num_hidden_layers=2, memory_dim=8, memory_conv_kernel_size=4,
            memory_max_write_grad_norm=1.0, execution_precision="fp32",
            max_persistent_kv_tokens=0,
        )
        self.model = TaalQwen3ForCausalLM(config)
        initialize_taal_gates(self.model, 0.05)
        configure_trainable_parameters(self.model, "taal_only")
        self.rows = []
        for length in (9, 17):
            ids = [2 + index % 7 for index in range(length - 3)] + [10, 11, 39]
            self.rows.append({"example_id": f"case-{length}", "input_ids": ids,
                              "prompt_input_ids": ids[:-3], "labels": [-100] * (length - 3) + ids[-3:]})
        optimizer = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=1e-4)
        row = self.rows[0]
        result = self.model(torch.tensor([row["input_ids"]]), labels=torch.tensor([row["labels"]]), eos_loss_weight=0.0)
        result.loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def test_learned_four_path_replay_preserves_weights_and_separates_losses(self):
        before = copy.deepcopy(self.model.state_dict())
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            output = Path(folder)
            result = run_replay(self.model, TinyTokenizer(), self.rows, output, time.monotonic() + 60)
            self.assertTrue(result["complete"])
            self.assertTrue(result["all_logit_comparisons_passed"])
            self.assertEqual(result["optimizer_updates"], 0)
            self.assertFalse(result["free_generation"])
            for case in result["cases"]:
                self.assertEqual(tuple(case["paths"]), PATHS)
                for name, report in case["paths"].items():
                    self.assertEqual(len(report["gold_token_ranks"]), 3)
                    self.assertAlmostEqual(report["training_eos_zero_objective"], report["answer_only_nll"] * 2 / 3, places=5)
                    if name == "full_train":
                        self.assertAlmostEqual(report["fused_answer_and_eos_loss"], report["loss"]["combined_nll"], places=5)
                self.assertIn("kv_vs_full_cache", case["paths"]["blocked"])
            self.assertEqual(len(list(output.rglob('*-logits.pt'))), 8)
            self.assertFalse(list(output.rglob('*stages*')))
        for name, value in self.model.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]), name)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        self.assertTrue(self.model.training)

    def test_followup_plan_constructs_real_cloud_request_with_valid_allowance(self):
        output = io.StringIO()
        with patch("scripts.modal_learned_parity.file_sha256", return_value="a" * 64), patch(
            "scripts.modal_learned_parity.source_fingerprint", return_value="b" * 64
        ), patch("scripts.modal_learned_parity.followup.spawn") as spawn, redirect_stdout(output):
            # Do not mock CloudRun: its minimum allowance caught the original launch error.
            followup_main("output/original", "learned-full-prompt-test", False)
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["run"]["hours"], 0.25)
        self.assertEqual(plan["cloud_request_allowance_hours"], 0.25)
        self.assertEqual(plan["actual_hard_seconds"], 600)
        self.assertEqual(plan["maximum_gpu_hours"], 1 / 6)
        spawn.assert_not_called()

    def test_followup_cli_preserves_default_entrypoint(self):
        with patch("scripts.modal_learned_parity.followup_main") as followup:
            main(run_name="test-followup", followup_reference="output/original")
            followup.assert_called_once_with("output/original", "test-followup", False)
        with self.assertRaisesRegex(ValueError, "inherits"):
            main(checkpoint="checkpoints/other", run_name="test-followup", followup_reference="output/original")
        with self.assertRaisesRegex(ValueError, "requires checkpoint"):
            main(run_name="incomplete")

    def test_full_prompt_followup_reuses_verified_logits_and_only_long_row(self):
        before = copy.deepcopy(self.model.state_dict())
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            reference = Path(folder) / "reference"
            run_replay(self.model, TinyTokenizer(), self.rows, reference, time.monotonic() + 60)
            output = Path(folder) / "followup"
            report = run_full_prompt_followup(self.model, TinyTokenizer(), reference, output, time.monotonic() + 60)
            self.assertEqual(report["example_id"], "case-17")
            self.assertEqual(report["attention_window"], self.model.config.working_memory_size)
            self.assertEqual(report["tokens_seen"], 17)
            self.assertEqual(len(list(output.glob("*-logits.pt"))), 1)
            for comparison in report["comparisons"].values():
                self.assertTrue(comparison["passed"])
                self.assertTrue(comparison["first_answer"]["same_argmax"])
            self.assertTrue(report["observer_hooks"])
            (reference / "case-17/full_eval-logits.pt").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "reference logits changed"):
                run_full_prompt_followup(self.model, TinyTokenizer(), reference, Path(folder) / "bad", time.monotonic() + 60)
        for name, value in self.model.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]), name)

    def test_expired_deadline_saves_partial_without_forward(self):
        with tempfile.TemporaryDirectory() as folder, patch('scripts.modal_learned_parity.execute_path') as execute:
            result = run_replay(self.model, TinyTokenizer(), self.rows, Path(folder), time.monotonic() - 1)
            self.assertFalse(result['complete'])
            self.assertEqual(result['stop_reason'], 'no_new_path_deadline')
            execute.assert_not_called()
            self.assertTrue((Path(folder)/'summary.json').is_file())

    def test_row_selection_deterministic_and_unique(self):
        self.assertEqual(select_rows(list(reversed(self.rows))), self.rows)
        with self.assertRaises(ValueError):
            select_rows([self.rows[0], self.rows[0]])

    def test_rank_ties_and_eos_zero_denominator(self):
        logits: Float[torch.Tensor, "2 3"] = torch.tensor([[1., 2., 2.], [4., 0., 1.]])
        result = logit_details(logits, torch.tensor([1, 2]), TinyTokenizer())
        self.assertEqual(result['gold_token_ranks'], [1, 2])
        self.assertAlmostEqual(result['training_eos_zero_objective'], result['answer_only_nll']/2)

    def test_checkpoint_requires_learned_matching_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path/'model.safetensors').write_bytes(b'fixture')
            (path/'config.json').write_text('{}')
            sha = file_sha256(path/'model.safetensors')
            metadata = {'progress': {'step': 1}, 'files': {'model.safetensors': sha}}
            (path/'training_metadata.json').write_text(json.dumps(metadata))
            self.assertEqual(checkpoint_receipt(path, sha)['progress']['step'], 1)
            with self.assertRaises(ValueError):
                checkpoint_receipt(path, '0'*64)
            metadata['progress']['step'] = 0
            (path/'training_metadata.json').write_text(json.dumps(metadata))
            with self.assertRaises(ValueError):
                checkpoint_receipt(path, sha)


if __name__ == '__main__':
    unittest.main()
