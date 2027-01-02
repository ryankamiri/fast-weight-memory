"""Actual-tokenizer data contracts and tiny-model end-to-end recovery workers."""

from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import torch
from transformers import AutoTokenizer
from evaluation.storage import file_sha256
from scripts.external_retrieval_panel_data import MODEL_REVISION
from scripts.ruler_word_recovery_data import VALUES
import scripts.modal_word_recovery as worker
from tests.experiments.recovery import recovery_data, recovery_training

P = (
    Path(__file__).resolve().parents[2]
    / "experiment_results/taal/64_multiepoch_retrieval_2026-12-01"
)


class RecoveryTests(unittest.TestCase):
    def test_actual_qwen_dataset_contract(self):
        tokenizer = AutoTokenizer.from_pretrained(
            "Qwen/Qwen3-0.6B-Base", revision=MODEL_REVISION, local_files_only=True
        )
        src = P / "word-recovery/prepared-final"
        with TemporaryDirectory() as tmp:
            rows, manifest = worker.prepare_data(
                src, file_sha256(src / "manifest.json"), Path(tmp) / "data", tokenizer
            )
            self.assertEqual(
                [len(rows[x]) for x in ("train", "val", "regression")], [32, 128, 8]
            )
            self.assertFalse((Path(tmp) / "data/test.jsonl").exists())
            self.assertEqual(
                {
                    r["metadata"]["query_start_token"]
                    - r["metadata"]["value_token_span"][1]
                    for r in rows["val"]
                },
                {160},
            )
            self.assertEqual(
                {
                    len(r["input_ids"]) - len(r["prompt_input_ids"])
                    for r in rows["train"]
                },
                {2},
            )
            self.assertEqual(set(r["answer"] for r in rows["train"]), set(VALUES))
            self.assertFalse(
                {r["metadata"]["query_key"] for r in rows["train"]}
                & {r["metadata"]["query_key"] for r in rows["val"]}
            )

    def test_actual_cpu_workers_both_parent_conditions(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            tokenizer, parents, dataset = recovery_data(root, P)
            cpu_train = recovery_training(tokenizer)


            for condition, parent in parents.items():
                request = dict(
                    name="cpu-" + condition,
                    dataset_sha256="a" * 64,
                    source_sha256="b" * 64,
                    suite="varied-answer-eos",
                    hours=2,
                    attempts=1,
                )
                with (
                    chdir(root),
                    patch.object(worker, "prepare_workspace"),
                    patch.object(
                        worker, "initial_checkpoint_source", return_value=parent
                    ),
                    patch.object(worker, "artifacts", MagicMock()),
                    patch.object(worker, "cache", MagicMock()),
                    patch.object(worker, "executions", MagicMock()),
                    patch.object(
                        worker.modal, "current_function_call_id", return_value="cpu"
                    ),
                    patch.object(worker, "train_until_deadline", side_effect=cpu_train),
                    patch("scripts.modal_ruler_numeric.artifacts", MagicMock()),
                ):
                    result = worker.learn.local(
                        request,
                        str(parent),
                        file_sha256(parent / "training_metadata.json"),
                        str(dataset),
                        file_sha256(dataset / "manifest.json"),
                        condition,
                        "cpu",
                    )
                self.assertTrue(result["complete"], result)
                self.assertEqual(result["progress"]["examples_seen"], 512)
                self.assertEqual(
                    sum(c["completed"] for c in result["audit"]["conditions"].values()),
                    200,
                )
                self.assertEqual(
                    len(
                        list(
                            (root / "output" / request["name"] / "audit-step128").glob(
                                "*/*/memory_traces/episodes/*.gz"
                            )
                        )
                    ),
                    200,
                )
