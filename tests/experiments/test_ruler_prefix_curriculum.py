"""Real-tokenizer prefix treatment/control preservation and frozen-data guards."""

import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from transformers import AutoTokenizer

from evaluation.storage import file_sha256
from scripts.external_retrieval_panel_data import MODEL_REVISION
from scripts.ruler_prefix_curriculum_data import build

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "experiment_results/taal/64_multiepoch_retrieval_2026-12-01/word-recovery"


class PrefixCurriculumTests(unittest.TestCase):
    def test_actual_tokenizer_treatment_control_and_immutability(self):
        tokenizer = AutoTokenizer.from_pretrained(
            "Qwen/Qwen3-0.6B-Base", revision=MODEL_REVISION, local_files_only=True
        )
        source = P / "curriculum/prepared-noise-mixture"
        late = P / "late-fact/prepared"
        receipt = P / "curriculum/noise-mixture/immutable-snapshot.json"
        before = {
            p: file_sha256(p)
            for d in (source, late)
            for p in d.iterdir()
            if p.is_file()
        }
        original = [
            json.loads(s) for s in (source / "train.jsonl").read_text().splitlines()
        ]
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for condition in (
                "prefix-diversity",
                "continuation-control",
                "small-prefix-mixture",
            ):
                destination = root / condition
                manifest = build(
                    tokenizer,
                    source,
                    late,
                    receipt,
                    destination,
                    condition,
                    prefixes=(0, 32, 64, 96)
                    if condition == "small-prefix-mixture"
                    else (0, 128, 256, 384),
                )
                rows = [
                    json.loads(s)
                    for s in (destination / "train.jsonl").read_text().splitlines()
                ]
                val = [
                    json.loads(s)
                    for s in (destination / "val.jsonl").read_text().splitlines()
                ]
                self.assertEqual(len(rows), 128)
                self.assertEqual(len(val), 32)
                self.assertEqual(
                    sorted(Counter(r["metadata"]["family_id"] for r in val).values()),
                    [4] * 8,
                )
                self.assertEqual(len({r["example_id"] for r in val}), 32)
                self.assertEqual(len({r["metadata"]["query_key"] for r in val}), 2)
                self.assertEqual(manifest["files"]["val"]["rows"], 32)
                if condition == "small-prefix-mixture":
                    self.assertTrue(manifest["pretraining_parent_probe"])
                    self.assertEqual(manifest["prefixes"], [0, 32, 64, 96])
                    self.assertEqual(
                        {r["metadata"]["verified_gap_tokens"] for r in val}, {160}
                    )
                    self.assertEqual(
                        {r["metadata"].get("prefix_added_tokens", 0) for r in val},
                        {0, 32, 64, 96},
                    )
                if condition == "continuation-control":
                    self.assertEqual(rows, original)
                    continue
                counts = Counter(
                    (
                        r["metadata"]["verified_gap_tokens"],
                        r["metadata"]["filler_kind"],
                        r["metadata"]["prefix_added_tokens"],
                    )
                    for r in rows
                )
                self.assertEqual(len(counts), 32)
                self.assertEqual(set(counts.values()), {4})
                for old, new in zip(original, rows):
                    old_end = old["metadata"]["value_token_span"][1]
                    new_end = new["metadata"]["value_token_span"][1]
                    self.assertEqual(
                        old["prompt_input_ids"][old_end:],
                        new["prompt_input_ids"][new_end:],
                    )
                    self.assertEqual(
                        new["input_ids"][len(new["prompt_input_ids"]) :],
                        old["input_ids"][len(old["prompt_input_ids"]) :],
                    )
                    self.assertEqual(
                        new["labels"],
                        [-100] * len(new["prompt_input_ids"])
                        + new["input_ids"][len(new["prompt_input_ids"]) :],
                    )
                    self.assertEqual(
                        new["prompt_input_ids"],
                        tokenizer.encode(new["prompt"], add_special_tokens=False),
                    )
                    self.assertLessEqual(len(new["input_ids"]), 1024)
                with self.assertRaises(FileExistsError):
                    build(
                        tokenizer,
                        source,
                        late,
                        receipt,
                        destination,
                        condition,
                        prefixes=(0, 32, 64, 96)
                        if condition == "small-prefix-mixture"
                        else (0, 128, 256, 384),
                    )
            self.assertEqual(
                (root / "prefix-diversity/val.jsonl").read_bytes(),
                (root / "continuation-control/val.jsonl").read_bytes(),
            )
            bad = root / "bad.json"
            parent = json.loads(receipt.read_text())
            parent["progress"]["step"] = 0
            bad.write_text(json.dumps(parent))
            with self.assertRaisesRegex(ValueError, "Parent"):
                build(tokenizer, source, late, bad, root / "bad")
        self.assertEqual(before, {p: file_sha256(p) for p in before})

    def test_medium_stage_distinguishes_parent_training_from_raw_source(self):
        tokenizer = AutoTokenizer.from_pretrained(
            "Qwen/Qwen3-0.6B-Base", revision=MODEL_REVISION, local_files_only=True
        )
        source = P / "curriculum/prepared-noise-mixture"
        late = P / "late-fact/prepared"
        original_receipt = P / "curriculum/noise-mixture/immutable-snapshot.json"
        with TemporaryDirectory() as directory:
            root = Path(directory)
            small = root / "small"
            build(
                tokenizer,
                source,
                late,
                original_receipt,
                small,
                "small-prefix-mixture",
                prefixes=(0, 32, 64, 96),
            )
            receipt = json.loads(original_receipt.read_text())
            receipt["metadata_sha256"] = "e" * 64
            receipt["checkpoint"] = "checkpoints/small/step-128-immutable"
            receipt["data_state"]["identity"]["manifest_sha256"] = file_sha256(
                small / "manifest.json"
            )
            path = root / "small-receipt.json"
            path.write_text(json.dumps(receipt))
            frozen = {
                p: file_sha256(p)
                for d in (source, late, small)
                for p in d.iterdir()
                if p.is_file()
            }
            result = build(
                tokenizer,
                source,
                late,
                path,
                root / "medium",
                "small-prefix-mixture",
                prefixes=(0, 64, 128, 192),
                parent_training_manifest=small / "manifest.json",
            )
            self.assertEqual(
                result["source_manifest_sha256"], file_sha256(source / "manifest.json")
            )
            self.assertEqual(
                result["parent_training_manifest_sha256"],
                file_sha256(small / "manifest.json"),
            )
            self.assertNotEqual(
                result["source_manifest_sha256"],
                result["parent_training_manifest_sha256"],
            )
            self.assertEqual(result["parent_metadata_sha256"], "e" * 64)
            self.assertEqual(result["stage_purpose"], "medium-after-small")
            train = [
                json.loads(x)
                for x in (root / "medium/train.jsonl").read_text().splitlines()
            ]
            val = [
                json.loads(x)
                for x in (root / "medium/val.jsonl").read_text().splitlines()
            ]
            self.assertEqual(len(train), 128)
            self.assertEqual(len(val), 32)
            self.assertEqual(
                {r["metadata"].get("prefix_added_tokens", 0) for r in val},
                {0, 64, 128, 192},
            )
            self.assertEqual(
                sorted(Counter(r["answer"] for r in val).values()), [4] * 8
            )
            self.assertEqual(len({r["metadata"]["query_key"] for r in val}), 2)
            for row in train + val:
                self.assertEqual(
                    row["prompt_input_ids"],
                    tokenizer.encode(row["prompt"], add_special_tokens=False),
                )
                self.assertEqual(
                    row["labels"],
                    [-100] * len(row["prompt_input_ids"])
                    + row["input_ids"][len(row["prompt_input_ids"]) :],
                )
                self.assertLessEqual(len(row["input_ids"]), 1024)
            medium_receipt = json.loads(path.read_text())
            medium_receipt["metadata_sha256"] = "f" * 64
            medium_receipt["checkpoint"] = "checkpoints/medium/step-128-immutable"
            medium_receipt["data_state"]["identity"]["manifest_sha256"] = file_sha256(
                root / "medium/manifest.json"
            )
            medium_path = root / "medium-receipt.json"
            medium_path.write_text(json.dumps(medium_receipt))
            large = build(
                tokenizer,
                source,
                late,
                medium_path,
                root / "large",
                "large-prefix-mixture",
                prefixes=(0, 128, 256, 384),
                parent_training_manifest=root / "medium/manifest.json",
            )
            self.assertEqual(large["condition"], "large-prefix-mixture")
            self.assertEqual(large["stage_purpose"], "large-after-medium")
            self.assertEqual(
                large["parent_training_manifest_sha256"],
                file_sha256(root / "medium/manifest.json"),
            )
            self.assertEqual(large["parent_metadata_sha256"], "f" * 64)
            self.assertEqual(
                large["source_manifest_sha256"], file_sha256(source / "manifest.json")
            )
            large_val = [
                json.loads(x)
                for x in (root / "large/val.jsonl").read_text().splitlines()
            ]
            self.assertEqual(
                {r["metadata"].get("prefix_added_tokens", 0) for r in large_val},
                {0, 128, 256, 384},
            )
            self.assertEqual(
                sorted(Counter(r["answer"] for r in large_val).values()), [4] * 8
            )
            self.assertEqual(len(large_val), 32)
            with self.assertRaisesRegex(ValueError, "Parent training"):
                build(
                    tokenizer,
                    source,
                    late,
                    path,
                    root / "wrong-large",
                    "large-prefix-mixture",
                    parent_training_manifest=small / "manifest.json",
                )
            with self.assertRaisesRegex(ValueError, "requires frozen"):
                build(
                    tokenizer,
                    source,
                    late,
                    path,
                    root / "missing",
                    "small-prefix-mixture",
                    prefixes=(0, 64, 128, 192),
                )
            with self.assertRaisesRegex(ValueError, "matched completed"):
                build(
                    tokenizer,
                    source,
                    late,
                    original_receipt,
                    root / "wrong",
                    "small-prefix-mixture",
                    prefixes=(0, 64, 128, 192),
                    parent_training_manifest=small / "manifest.json",
                )
            self.assertEqual(frozen, {p: file_sha256(p) for p in frozen})
