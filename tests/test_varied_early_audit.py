"""Fixed-exposure diagnostic identity, honest denominators, traces and resume."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tokenizers.decoders import ByteLevel
import torch

from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from evaluation.storage import file_sha256
from scripts.retrieval_exposure_audit import Allocation
from scripts.varied_retrieval_early_audit import check_checkpoint, counterfactual_pairs, early_cohorts, evaluate_cohorts, likelihood_summary
from training.config import load_config
from test_balanced_retrieval import tiny_tokenizer
import test_taal_qwen_causal_lm


class EarlyAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = tiny_tokenizer()
        cls.tokenizer.backend_tokenizer.decoder = ByteLevel()

    def rows(self, split, families):
        rows = []
        for family in range(families):
            for variant in range(2 if split == "train" else 1):
                key = f"{split}{family}"
                answer = "12" if variant == 0 else "3456"
                prompt = f"{key}: {answer}. Answer:"
                prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
                answer_ids = self.tokenizer.encode(" " + answer, add_special_tokens=False)
                ids = prompt_ids + answer_ids + [self.tokenizer.eos_token_id]
                rows.append({
                    "example_id": f"{key}-v{variant}", "group_id": key,
                    "answer": answer, "prompt": prompt, "input_ids": ids,
                    "prompt_input_ids": prompt_ids,
                    "labels": [-100] * len(prompt_ids) + ids[len(prompt_ids):],
                    "metadata": {
                        "family_id": key, "query_key": key, "split": split,
                        "bindings": {key: answer}, "variant": f"assignment{variant}",
                        "answer_kind": "number", "answerable": True,
                        "abstention_response": "no answer", "value_exposure": "familiar",
                        "template_exposure": "familiar", "requested_gap_tokens": 192,
                        "requested_prefix_tokens": 0, "filler_source": "fixture",
                        "answer_token_count": len(answer_ids),
                    },
                })
        return rows

    def test_fixed_probe_selection_never_opens_locked_test(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = load_config("training/configs/taal/varied_retrieval_answer_only.yaml")
            files = {}
            for split, count in (("train", 32), ("val", 10)):
                rows = self.rows(split, count)
                path = root / f"{split}.jsonl"
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                files[split] = {"rows": len(rows), "sha256": file_sha256(path)}
            # No test file exists. Even hashing test would fail this fixture.
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"generator_version": "varied-single-fact-v1", "files": files}))
            config.data.manifest_path = str(manifest)
            config.data.split_files = {split: str(root / f"{split}.jsonl") for split in files}
            cohorts, _, exposure = early_cohorts(config)
            self.assertEqual(cohorts["seen16"], self.rows("train", 32)[:16])
            self.assertEqual(cohorts["val8"], self.rows("val", 10)[:8])
            self.assertEqual(exposure["examples_seen"], 64)
            self.assertEqual(exposure["tokens_seen"], sum(len(row["input_ids"]) for row in self.rows("train", 32)))
            config.data.preserve_order = False
            with self.assertRaisesRegex(ValueError, "fixed eight"):
                early_cohorts(config)

    def test_ga1_and_ga2_require_matched_exposure_and_immutable_checkpoints(self):
        exposure = {"examples_seen": 64, "tokens_seen": 1000, "supervised_tokens_seen": 200}
        for arm, step in (("answer_only", 64), ("paired_ga2", 32)):
            config = load_config(f"training/configs/taal/varied_retrieval_{arm}.yaml")
            metadata = {"progress": {"step": step, "skipped_updates": 0, **exposure},
                        "files": {"trainer_state.pt": "fixture"}}
            with patch("scripts.varied_retrieval_early_audit.validate_checkpoint", return_value=metadata) as validate:
                self.assertEqual(check_checkpoint(Path("recipe"), Path(f"/immutable/step-{step}"), config, exposure), metadata)
                self.assertEqual(validate.call_args.kwargs["expected_step"], step)
                metadata["progress"]["examples_seen"] = 66
                with self.assertRaisesRegex(ValueError, "exactly 64"):
                    check_checkpoint(Path("recipe"), Path(f"/immutable/step-{step}"), config, exposure)
                metadata["progress"]["examples_seen"] = 64
                metadata["progress"]["skipped_updates"] = 1
                with self.assertRaisesRegex(ValueError, "no skipped"):
                    check_checkpoint(Path("recipe"), Path(f"/immutable/step-{step}"), config, exposure)
                for name in ("recovery", "final", "best"):
                    with self.assertRaisesRegex(ValueError, "immutable"):
                        check_checkpoint(Path("recipe"), Path(name), config, exposure)

    def test_pair_metrics_distinguish_formatting_from_association_and_constant_answers(self):
        rows = self.rows("train", 3)
        hypotheses = ["12", "3456", "12 extra", "3456 extra", "12", "12"]
        predictions = {row["example_id"]: {"hypothesis": hypothesis} for row, hypothesis in zip(rows, hypotheses)}
        result = counterfactual_pairs(rows, predictions)
        self.assertEqual((result["families"], result["questions"]), (3, 6))
        self.assertEqual(result["both_exact"], 1)
        self.assertEqual(result["both_leading_value"], 2)
        self.assertEqual(result["same_prediction"], 1)
        self.assertIn("different filler", result["scope"])
        with self.assertRaisesRegex(ValueError, "every planned"):
            counterfactual_pairs(rows, dict(list(predictions.items())[:-1]))

    def test_likelihood_uses_answer_token_denominator_and_keeps_eos_separate(self):
        rows = self.rows("train", 1)
        records = {}
        total, count = 0, 0
        for index, row in enumerate(rows):
            n = row["metadata"]["answer_token_count"]
            nll = 2.0 + index
            total += n * nll
            count += n
            records[row["example_id"]] = {
                "token_nll": [nll] * n + [10.0], "label_tokens": n,
                "first_label_token_correct": True, "all_label_tokens_correct": index == 0,
            }
        result = likelihood_summary(rows, records)
        self.assertEqual(result["answer_tokens"], count)
        self.assertEqual(result["answer_token_nll"], total / count)
        self.assertEqual(result["eos_nll"], 10.0)
        self.assertEqual(result["answer_and_eos_token_nll"], (total + 20) / (count + 2))
        self.assertEqual(result["all_answer_tokens_correct"], 1)
        records[rows[0]["example_id"]]["token_nll"][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            likelihood_summary(rows, records)

    def test_real_tiny_model_exports_all_40_traces_and_resumes_without_regeneration(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        config = test_taal_qwen_causal_lm.TaalQwen3CausalLMTests().config(
            vocab_size=len(self.tokenizer), eos_token_id=self.tokenizer.eos_token_id,
            execution_precision="fp32", memory_max_write_grad_norm=1.0,
            max_persistent_kv_tokens=0, working_memory_size=8,
        )
        model = TaalQwen3ForCausalLM(config)
        before = {name: value.detach().clone() for name, value in model.named_parameters()}
        cohorts = {"seen16": self.rows("train", 8), "val8": self.rows("val", 8)}
        provenance = {"checkpoint": "tiny-early", "tokenizer": "fixture", "precision": "fp32"}
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            output = Path(directory)
            with patch("scripts.varied_retrieval.file_sha256", return_value="fixture"):
                result = evaluate_cohorts(model, self.tokenizer, provenance, cohorts, output, Allocation())
                self.assertEqual(result["seen16"]["generation"]["total"], 16)
                self.assertEqual(result["val8"]["generation"]["total"], 8)
                self.assertEqual(result["counterfactual_pairs"]["reads_on"]["families"], 8)
                self.assertEqual(result["reads_on_vs_off"]["questions"], 16)
                self.assertEqual(len(list(output.glob("*/memory_traces/episodes/*.json.gz"))), 40)
                self.assertEqual(len(list(output.glob("*/token_traces/*.json"))), 40)
                saved = {path: path.read_bytes() for path in output.glob("*/predictions.jsonl")}
                with patch("evaluation.shared.backends.capture_generation", side_effect=AssertionError("should resume")), \
                     patch("scripts.retrieval_exposure_audit.score_answer", side_effect=AssertionError("should resume")):
                    repeated = evaluate_cohorts(model, self.tokenizer, provenance, cohorts, output, Allocation())
                self.assertEqual(result, repeated)
                for path, contents in saved.items():
                    self.assertEqual(path.read_bytes(), contents)
                trace = next(output.glob("seen16/token_traces/*.json"))
                trace.unlink()
                with self.assertRaises(ValueError):
                    evaluate_cohorts(model, self.tokenizer, provenance, cohorts, output, Allocation())
        for name, value in model.named_parameters():
            torch.testing.assert_close(value, before[name], atol=0, rtol=0)

    def test_interrupted_diagnostic_has_no_success_summary(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            with patch("scripts.varied_retrieval_early_audit.generation", return_value=False):
                result = evaluate_cohorts(None, None, {}, {"seen16": self.rows("train", 8)}, output, Allocation())
            self.assertIsNone(result)
            self.assertFalse((output / "summary.json").exists())
            self.assertFalse((output / "complete.json").exists())


if __name__ == "__main__":
    unittest.main()
