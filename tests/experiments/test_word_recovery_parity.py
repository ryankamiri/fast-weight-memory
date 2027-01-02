"""Actual tokenizer panel and real tiny-model full/cached parity checks."""

import json
from pathlib import Path
import tempfile
import time
import unittest
import torch
from transformers import AutoTokenizer
from scripts.external_retrieval_panel_data import MODEL_REVISION
from scripts.modal_word_recovery_parity import panel, diagnose
from test_ruler_gradient_distance import fixture

P = (
    Path(__file__).resolve().parents[2]
    / "experiment_results/taal/64_multiepoch_retrieval_2026-12-01"
)


class RecoveryParityTests(unittest.TestCase):
    def test_actual_tokenizer_panel(self):
        tokenizer = AutoTokenizer.from_pretrained(
            "Qwen/Qwen3-0.6B-Base", revision=MODEL_REVISION, local_files_only=True
        )
        source = P / "word-recovery/prepared-eval-contract/val.jsonl"
        rows = [json.loads(l) for l in source.read_text().splitlines()]
        selected = panel(rows, tokenizer)
        self.assertEqual(len(selected), 8)
        for far, near in zip(selected[::2], selected[1::2]):
            self.assertEqual(far["answer"], near["answer"])
            self.assertEqual(
                far["metadata"]["query_key"], near["metadata"]["query_key"]
            )
            self.assertGreater(far["metadata"]["gap_to_prompt_end"], 128)
            self.assertLess(near["metadata"]["gap_to_prompt_end"], 128)
            self.assertEqual(len(far["input_ids"]) - len(far["prompt_input_ids"]), 2)
            self.assertEqual(far["input_ids"][-2:], near["input_ids"][-2:])

    def test_complete_worker_real_checkpoint_and_manifest(self):
        from contextlib import chdir
        from unittest.mock import MagicMock, patch
        from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
        from evaluation.storage import atomic_json, file_sha256
        import scripts.modal_word_recovery_parity as worker

        torch.set_num_threads(1)
        tiny, _, _, _, _, _ = fixture()
        tokenizer = AutoTokenizer.from_pretrained(
            "Qwen/Qwen3-0.6B-Base", revision=MODEL_REVISION, local_files_only=True
        )
        tiny.config.vocab_size = len(tokenizer)
        tiny.config.eos_token_id = tokenizer.eos_token_id
        model = TaalQwen3ForCausalLM(tiny.config)
        dataset = P / "word-recovery/prepared-eval-contract"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "word-parent-step1920-immutable"
            model.save_pretrained(source)
            tokenizer.save_pretrained(source)
            torch.save({"diagnostic_fixture": True}, source / "trainer_state.pt")
            metadata = {
                "progress": {
                    "step": 1920,
                    **{
                        k: 0
                        for k in (
                            "skipped_updates",
                            "nan_losses",
                            "nan_gradients",
                            "infinite_losses",
                            "infinite_gradients",
                        )
                    },
                },
                "files": {
                    p.name: file_sha256(p) for p in source.iterdir() if p.is_file()
                },
            }
            atomic_json(source / "training_metadata.json", metadata)
            before = {p.name: file_sha256(p) for p in source.iterdir() if p.is_file()}
            request = dict(
                name="cpu-recovery-parity",
                dataset_sha256="a" * 64,
                source_sha256="b" * 64,
                suite="varied-answer-eos",
                hours=0.25,
                attempts=1,
            )
            with (
                chdir(root),
                patch.object(worker, "prepare_workspace"),
                patch.object(worker, "initial_checkpoint_source", return_value=source),
                patch.object(worker, "artifacts", MagicMock()),
                patch.object(worker, "executions", MagicMock()),
                patch.object(
                    worker.modal, "current_function_call_id", return_value="cpu"
                ),
            ):
                result = worker.evaluate.local(
                    request,
                    str(source),
                    file_sha256(source / "training_metadata.json"),
                    str(dataset),
                    file_sha256(dataset / "manifest.json"),
                    "cpu",
                )
                self.assertTrue(result["complete"], result)
                self.assertEqual(result["completed"], 8)
                self.assertTrue(result["source_preserved"])
                bad = dict(request, hours=1 / 6)
                with self.assertRaisesRegex(ValueError, "between"):
                    worker.evaluate.local(
                        bad, str(source), "x", str(dataset), "x", "cpu"
                    )
                with self.assertRaisesRegex(ValueError, "Wrong recovery manifest"):
                    worker.evaluate.local(
                        request,
                        str(source),
                        file_sha256(source / "training_metadata.json"),
                        str(dataset),
                        "0" * 64,
                        "cpu",
                    )
            self.assertEqual(
                before,
                {p.name: file_sha256(p) for p in source.iterdir() if p.is_file()},
            )

    def test_real_model_no_mutation_and_deadline(self):
        torch.set_num_threads(1)
        model, tokenizer, _, _, rows, _ = fixture()
        state = {k: v.clone() for k, v in model.state_dict().items()}
        for row in rows:
            row["parity_condition"] = "evicted"
            row["metadata"]["gap_to_prompt_end"] = 160
        with tempfile.TemporaryDirectory() as d:
            counts = []
            result = diagnose(
                model,
                tokenizer,
                rows,
                Path(d),
                time.time() + 30,
                lambda: counts.append(1),
            )
            self.assertTrue(result["complete"])
            self.assertEqual(len(counts), 4)
            records = json.loads((Path(d) / "records.json").read_text())
            self.assertEqual(len(records), 4)
            for record in records:
                self.assertEqual(
                    record["full"]["expected_token_ids"],
                    record["cached_gold"]["expected_token_ids"],
                )
                self.assertEqual(
                    len(record["full"]["token_nll"]),
                    len(rows[0]["input_ids"]) - len(rows[0]["prompt_input_ids"]),
                )
                self.assertLess(record["first_answer_max_abs"], 1e-4)
            for k, v in model.state_dict().items():
                self.assertTrue(torch.equal(v, state[k]))
            limited = diagnose(
                model, tokenizer, rows, Path(d) / "stopped", time.time() - 1
            )
            self.assertFalse(limited["complete"])
            self.assertEqual(limited["completed"], 0)


if __name__ == "__main__":
    unittest.main()
