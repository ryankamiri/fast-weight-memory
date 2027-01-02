"""Tokenizer-verified matched transfer, frozen evidence and real resumed traces."""

import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
from transformers import AutoTokenizer

from architectures.taal.qwen.configuration import TaalQwen3Config
from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from evaluation.storage import read_results
from scripts.modal_binding_learnability import binding_rows
from scripts.modal_generalization_audit import (
    CONDITIONS, audit_settings, generalization_rows, likelihood_rows, validate_cohorts, write_cohorts,
)
from scripts.varied_retrieval import generation


class GeneralizationAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base",
            revision="da87bfb608c14b7cf20ba1ce41287e8de496c0cd", local_files_only=True)
        cls.training_path = Path("data/varied_retrieval/train.jsonl")
        cls.training_rows = [json.loads(line) for line in cls.training_path.read_text().splitlines()]
        cls.cohorts = generalization_rows(cls.tokenizer, cls.training_rows)

    def test_actual_tokenizer_counts_and_uniqueness(self):
        self.assertEqual(tuple(self.cohorts), CONDITIONS)
        self.assertEqual([len(rows) for rows in self.cohorts.values()], [4, 32, 32, 32, 32])
        all_rows = [row for rows in self.cohorts.values() for row in rows]
        self.assertEqual(len({row["example_id"] for row in all_rows}), 132)
        self.assertEqual(len({row["answer"] for row in self.cohorts["new_keys"]}), 4)
        self.assertEqual(len({row["answer"] for row in self.cohorts["unseen_values"]}), 32)

    def test_regression_rows_preserve_exact_trained_input(self):
        originals = binding_rows(self.tokenizer, "train")
        for original, regression in zip(originals, self.cohorts["trained_regression"]):
            for field in ("prompt", "answer", "input_ids", "labels", "example_id"):
                self.assertEqual(original[field], regression[field])
        for row in self.cohorts["new_keys"]:
            original = next(r for r in originals if r["answer"] == row["answer"])
            self.assertEqual(original["metadata"]["filler_text"], row["metadata"]["filler_text"])
            expected = original["prompt"].replace(original["metadata"]["query_key"], row["metadata"]["query_key"])
            self.assertEqual(expected, row["prompt"])

    def test_pairs_change_only_equal_token_fact(self):
        for rows in self.cohorts.values():
            for left, right in zip(rows[::2], rows[1::2]):
                a, b = left["metadata"]["fact_token_spans"][0]
                self.assertEqual(left["metadata"]["fact_token_spans"], right["metadata"]["fact_token_spans"])
                self.assertEqual(left["prompt_input_ids"][:a], right["prompt_input_ids"][:a])
                self.assertEqual(left["prompt_input_ids"][b:], right["prompt_input_ids"][b:])
                self.assertEqual(left["metadata"]["answer_token_count"], right["metadata"]["answer_token_count"])
                self.assertGreater(left["metadata"]["verified_gap_tokens"], 128)

    def test_filler_value_distance_comparisons_preserve_other_factors(self):
        validate_cohorts(self.cohorts)
        for key, filler, value, longer in zip(*(self.cohorts[name] for name in CONDITIONS[1:])):
            self.assertEqual(filler["metadata"]["verified_gap_tokens"], 192)
            self.assertEqual(longer["metadata"]["verified_gap_tokens"], 384)
            expected = filler["prompt"].replace(filler["answer"], value["answer"])
            self.assertEqual(expected, value["prompt"])
            self.assertEqual(filler["metadata"]["query_key"], key["metadata"]["query_key"])
            self.assertEqual(filler["answer"], longer["answer"])
        corrupted = copy.deepcopy(self.cohorts)
        corrupted["unseen_values"][0]["metadata"]["filler_text"] += " changed"
        with self.assertRaisesRegex(ValueError, "unintended factor"):
            validate_cohorts(corrupted)

    def test_novel_values_absent_all_original_prompts_and_answers(self):
        corpus = "\n".join(row["prompt"] + "\n" + row["answer"] for row in self.training_rows)
        for row in self.cohorts["unseen_values"]:
            self.assertNotIn(row["answer"], corpus)

    def test_balanced_complete_pair_likelihood_sample(self):
        rows = likelihood_rows(self.cohorts["new_filler"], 4)
        self.assertEqual({row["metadata"]["answer_kind"] for row in rows}, {"words", "digits"})
        self.assertEqual(len({row["group_id"] for row in rows}), 2)
        self.assertEqual(len(likelihood_rows(self.cohorts["trained_regression"], 8)), 4)

    def test_saved_dataset_is_deterministic_and_immutable(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first = write_cohorts(self.tokenizer, self.training_path, root, 1)
            second = write_cohorts(self.tokenizer, self.training_path, root, 1)
            self.assertEqual(first, second)
            self.assertEqual(first["total_questions"], 20)
            with self.assertRaisesRegex(ValueError, "settings changed"):
                write_cohorts(self.tokenizer, self.training_path, root, 2)

    def test_budget_and_mode_validation(self):
        audit_settings(("reads-on", "full-attention"), 60, 0, 4)
        for args in ((("reads-on", "reads-on"), 60, 0, 4), (("bad",), 60, 0, 4),
                     (("reads-on",), 121, 0, 4), (("reads-on",), 60, 9, 4), (("reads-on",), 60, 0, 3)):
            with self.assertRaises(ValueError):
                audit_settings(*args)

    def test_remote_entrypoint_schema_modes_and_explicit_resume(self):
        from contextlib import ExitStack
        from dataclasses import asdict
        import os
        from unittest.mock import MagicMock, patch
        import scripts.modal_generalization_audit as module
        from scripts.cloud_training import CloudRun
        from evaluation.storage import append_result, atomic_json
        from training.config import load_config

        settings = load_config("training/configs/taal/varied_retrieval_input_rmsnorm.yaml").to_dict()
        settings["loss"]["eos_weight"] = 1.0
        settings["loss"]["objective"] = "causal_lm"
        executed = []
        owners = set()

        def put(key, value, skip_if_exists):
            if key in owners:
                return False
            owners.add(key)
            return True

        def fake_generation(model, tokenizer, provenance, rows, output, allocation, scale, manifest, limit):
            self.assertEqual(limit, 32)
            self.assertEqual(scale, 1.0)
            output.mkdir(parents=True, exist_ok=True)
            previous = read_results(output / "predictions.jsonl", "example_id")
            for row in rows:
                if row["example_id"] not in previous:
                    executed.append(row["example_id"])
                    append_result(output / "predictions.jsonl", {"example_id": row["example_id"], "hypothesis": row["answer"]})
            atomic_json(output / "accuracy.json", {"exact_correct": len(rows)})
            return True

        with TemporaryDirectory() as directory, ExitStack() as patches:
            root = Path(directory)
            corpus_manifest = write_cohorts(self.tokenizer, self.training_path, root / "data", 1)
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()
            (checkpoint / "training_metadata.json").write_text(json.dumps({"training_config": settings}))
            fake = MagicMock()
            fake.to.return_value = fake
            fake.eval.return_value = fake
            patches.enter_context(patch.object(module, "prepare_workspace"))
            patches.enter_context(patch.object(module, "artifacts", MagicMock()))
            patches.enter_context(patch.object(module, "cache", MagicMock()))
            patches.enter_context(patch.object(module, "executions", SimpleNamespace(put=put)))
            patches.enter_context(patch.object(module.modal, "current_function_call_id", return_value="test-call"))
            patches.enter_context(patch.object(module, "checkpoint_receipt", return_value={"weights_sha256": "a" * 64}))
            patches.enter_context(patch.object(module.AutoTokenizer, "from_pretrained", return_value=self.tokenizer))
            patches.enter_context(patch.object(module.TaalQwen3Config, "from_pretrained", return_value=SimpleNamespace()))
            patches.enter_context(patch.object(module, "load_model", return_value=fake))
            patches.enter_context(patch.object(module, "generation", side_effect=fake_generation))
            original_directory = Path.cwd()
            try:
                os.chdir(root)
                request = asdict(CloudRun("test-generalization-resume", "b" * 64, "c" * 64, "varied-answer-eos", 1, 1))
                args = (request, str(checkpoint), "a" * 64, str(root / "data/cohorts.json"), corpus_manifest["cohorts_sha256"], ("reads-on",), 5)
                first = module.evaluate.local(*args, 0, 0)
                second = module.evaluate.local(*args, 1, 0)
                self.assertTrue(first["complete"] and second["complete"])
                self.assertEqual(first["planned_generations"], 20)
                self.assertEqual(len(executed), 20)
                with self.assertRaisesRegex(ValueError, "already exists"):
                    module.evaluate.local(*args, 1, 0)
            finally:
                os.chdir(original_directory)


    def test_real_generation_export_resumes_without_repredicting(self):
        torch.set_num_threads(1)
        tok = self.tokenizer
        config = TaalQwen3Config(vocab_size=len(tok), hidden_size=8, intermediate_size=12,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=4,
            working_memory_size=128, max_persistent_kv_tokens=0, memory_dim=4, memory_depth=2,
            memory_chunk_size=1, memory_conv_kernel_size=4, num_persistent_tokens=8,
            memory_pre_rmsnorm=True, memory_max_write_grad_norm=1.0, execution_precision="fp32",
            eos_token_id=tok.eos_token_id)
        config._attn_implementation = "sdpa"
        model = TaalQwen3ForCausalLM(config).eval()
        rows = self.cohorts["unseen_values"][:2]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            manifest.write_text("{}")
            destination = root / "audit"
            stopped = SimpleNamespace(stopped=lambda: False)
            provenance = {"checkpoint": "tiny-cpu-generalization", "tokenizer": "qwen"}
            self.assertTrue(generation(model, tok, provenance, rows, destination, stopped, 1.0, manifest, 2))
            predictions = read_results(destination / "predictions.jsonl", "example_id")
            self.assertEqual(len(predictions), 2)
            self.assertTrue((destination / "memory_traces/manifest.json").is_file())
            original = (destination / "predictions.jsonl").read_bytes()
            self.assertTrue(generation(model, tok, provenance, rows, destination, stopped, 1.0, manifest, 2))
            self.assertEqual(original, (destination / "predictions.jsonl").read_bytes())


if __name__ == "__main__":
    unittest.main()
