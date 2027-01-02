"""Actual-tokenizer coverage, counterfactual, eviction and split-safety checks."""

import copy
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from transformers import AutoTokenizer

from data.dataloader import create_dataloader
from data.retrieval import load_retrieval_splits
from scripts.external_retrieval_panel_data import MODEL_REVISION
from scripts.ruler_late_fact_data import insert_prefix
from scripts.ruler_presentation_confirmation_data import build, validate
from scripts.ruler_word_recovery_data import render
from training.config import RecordRange, load_config
from training.legacy.retrieval_validation import RetrievalValidation


class PresentationConfirmationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained(
            "Qwen/Qwen3-0.6B-Base", revision=MODEL_REVISION, local_files_only=True
        )

    def test_complete_real_tokenizer_panel_and_negative_guards(self):
        with TemporaryDirectory() as temporary:
            destination = Path(temporary) / "prepared"
            manifest = build(self.tokenizer, destination, "fixture-confirmation")
            rows = {
                split: [
                    json.loads(line)
                    for line in (destination / f"{split}.jsonl")
                    .read_text()
                    .splitlines()
                ]
                for split in ("train", "val", "test")
            }
            self.assertEqual(
                {name: len(values) for name, values in rows.items()},
                {"train": 128, "val": 32, "test": 512},
            )
            self.assertEqual(len({row["group_id"] for row in rows["test"]}), 128)
            for values in rows.values():
                for row in values:
                    ids = self.tokenizer.encode(row["prompt"], add_special_tokens=False)
                    self.assertEqual(ids, row["prompt_input_ids"])
                    m = row["metadata"]
                    start, end = m["value_token_span"]
                    self.assertEqual(end - start, 1)
                    self.assertEqual(
                        m["query_start_token"] - end, m["verified_gap_tokens"]
                    )
                    self.assertLess(end, m["query_start_token"] - 128)
                    self.assertEqual(
                        row["labels"], [-100] * len(ids) + row["input_ids"][len(ids) :]
                    )
                    self.assertEqual(row["input_ids"][-1], self.tokenizer.eos_token_id)
                    self.assertLessEqual(len(row["input_ids"]), 1152)
            cohorts = json.loads((destination / "cohorts.json").read_text())
            self.assertEqual([len(cohorts[f"test_{i}"]) for i in range(4)], [128] * 4)
            self.assertEqual(len(cohorts["train_probe"]), 32)
            self.assertEqual(manifest["design"]["training"]["presentations"], 512)
            with self.assertRaises(FileExistsError):
                build(self.tokenizer, destination)
            bad = copy.deepcopy(rows)
            bad["test"][0]["metadata"]["query_key"] = bad["train"][0]["metadata"][
                "query_key"
            ]
            with self.assertRaisesRegex(ValueError, "Split leakage"):
                validate(bad)
            bad = copy.deepcopy(rows)
            bad["test"][0]["prompt_input_ids"][0] += 1
            with self.assertRaisesRegex(ValueError, "contexts differ"):
                validate(bad)
            bad = copy.deepcopy(rows)
            bad["test"][0]["answer"] = "bronze"
            if rows["test"][0]["answer"] == "bronze":
                bad["test"][0]["answer"] = "candle"
            with self.assertRaisesRegex(ValueError, "balance"):
                validate(bad)

    def test_optional_prefix_filler_preserves_default(self):
        row = render(
            self.tokenizer,
            "FIXTURE",
            "bronze",
            "A quiet room has a desk.",
            "f",
            0,
            "val",
        )
        default = insert_prefix(row, self.tokenizer)
        custom = insert_prefix(row, self.tokenizer, 384, "A room contains a desk.\n")
        self.assertIn("green", default["prompt"])
        self.assertNotIn("green", custom["prompt"])
        self.assertEqual(
            len(default["prompt_input_ids"]), len(custom["prompt_input_ids"])
        )
        self.assertEqual(
            default["metadata"]["value_token_span"],
            custom["metadata"]["value_token_span"],
        )

    def test_actual_prepared_training_loader_and_validation_contract(self):
        root = Path(__file__).resolve().parents[2]
        prepared = (
            root
            / "experiment_results/taal/65_matched_memory_confirmation_2026-12-03/prepared"
        )
        config = load_config(
            root / "training/configs/taal/varied_retrieval_input_rmsnorm.yaml"
        )
        config.data.manifest_path = str(prepared / "manifest.json")
        config.data.split_files = {
            split: str(prepared / f"{split}.jsonl") for split in ("train", "val")
        }
        config.data.seq_len = 1152
        config.data.batch_size = 4
        config.data.num_workers = 0
        config.data.variable_length = True
        config.data.preserve_order = True
        config.data.train = RecordRange(split="train")
        config.data.val = RecordRange(split="val")
        config.model.working_memory_size = 128
        config.model.max_persistent_kv_tokens = 0
        config.validation.context_access = "evicted"
        config.validation.probe_families = 8
        config.validation.probe_max_new_tokens = 16
        original_read = Path.read_text

        def guarded_read(path, *args, **kwargs):
            if path.name in ("test.jsonl", "cohorts.json"):
                raise AssertionError(
                    "Training must not read test or mixed-split cohorts"
                )
            return original_read(path, *args, **kwargs)

        with (
            TemporaryDirectory() as temporary,
            patch.object(Path, "read_text", guarded_read),
        ):
            splits, manifest = load_retrieval_splits(config.data)
            self.assertEqual(
                {split: len(rows) for split, rows in splits.items()},
                {"train": 128, "val": 32},
            )
            self.assertEqual(manifest["files"]["test"]["rows"], 512)
            for split, expected_batches in (("train", 32), ("val", 8)):
                loader = create_dataloader(
                    config.data,
                    getattr(config.data, split),
                    config.loss,
                    split == "train",
                    42,
                )
                self.assertFalse(loader.dataset.shuffle)
                batches = list(loader)
                self.assertEqual(len(batches), expected_batches)
                for batch, offset in zip(batches, range(0, len(splits[split]), 4)):
                    self.assertEqual(batch["input_ids"].shape[0], 4)
                    self.assertEqual((batch["labels"] != -100).sum().item(), 8)
                    self.assertEqual(
                        batch["input_ids"].tolist(),
                        [
                            row["input_ids"]
                            for row in splits[split][offset : offset + 4]
                        ],
                    )
            validation = RetrievalValidation(
                config, self.tokenizer, Path(temporary) / "probes"
            )
            self.assertEqual(
                {split: len(rows) for split, rows in validation.rows.items()},
                {"train": 32, "val": 32},
            )
            self.assertEqual(
                {split: len(rows) for split, rows in validation.examples.items()},
                {"train": 32, "val": 32},
            )
            self.assertEqual(
                len({row["group_id"] for row in validation.rows["val"]}), 8
            )
            wrong_tokenizer = copy.copy(self.tokenizer)
            wrong_tokenizer.pad_token = "<|im_end|>"
            with self.assertRaisesRegex(ValueError, "special tokens"):
                RetrievalValidation(
                    config, wrong_tokenizer, Path(temporary) / "wrong-tokenizer"
                )
            config.data.split_files["test"] = str(prepared / "test.jsonl")
            with self.assertRaisesRegex(ValueError, "test stays locked"):
                load_retrieval_splits(config.data)


if __name__ == "__main__":
    unittest.main()
