"""Synthetic fixtures only: never open the actual sealed recovery test split."""

import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from transformers import AutoTokenizer
from evaluation.storage import atomic_json, file_sha256
from scripts.external_retrieval_panel_data import MODEL_REVISION
from scripts.ruler_word_recovery_data import render, DESIGN
from scripts.ruler_recovery_confirmation import (
    freeze_protocol,
    unseal_panels,
    select_families,
)


class ConfirmationTests(unittest.TestCase):
    def test_freeze_gate_and_actual_tokenizer_synthetic_panel(self):
        tokenizer = AutoTokenizer.from_pretrained(
            "Qwen/Qwen3-0.6B-Base", revision=MODEL_REVISION, local_files_only=True
        )
        rows = []
        for key in range(8):
            for filler in range(4):
                for variant, value in enumerate(("bronze", "candle", "coral", "star")):
                    rows.append(
                        render(
                            tokenizer,
                            f"FIXTURE{key}",
                            value,
                            f"A synthetic fixture room {filler} has a table.",
                            f"fixture-key{key}-filler{filler}",
                            variant,
                            "test",
                            160,
                        )
                    )
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            test = source / "test.jsonl"
            test.write_text("".join(json.dumps(r) + "\n" for r in rows))
            atomic_json(
                source / "manifest.json",
                {
                    "design_version": DESIGN,
                    "files": {"test": {"rows": 128, "sha256": file_sha256(test)}},
                },
            )
            original = Path.read_bytes

            def guarded(path):
                if path == test:
                    raise AssertionError("Premature test payload access")
                return original(path)

            protocol = root / "protocol.json"
            with patch.object(Path, "read_bytes", guarded):
                digest = freeze_protocol(
                    "checkpoints/fixed-step128-immutable",
                    "a" * 64,
                    "b" * 64,
                    source,
                    protocol,
                )
                with self.assertRaisesRegex(ValueError, "reviewed"):
                    unseal_panels(
                        tokenizer, source, protocol, "0" * 64, root / "rejected"
                    )
            cohorts = unseal_panels(
                tokenizer, source, protocol, digest, root / "panels"
            )
            self.assertEqual(
                {k: len(v) for k, v in cohorts.items()},
                dict(base160=128, controlled512=32, ruler_noise160=32),
            )
            chosen = cohorts["controlled512"]
            self.assertEqual(len({r["metadata"]["query_key"] for r in chosen}), 8)
            for k in range(8):
                self.assertTrue(
                    all(
                        f"key{k}-filler{k % 4}" in r["group_id"]
                        for r in chosen[k * 4 : k * 4 + 4]
                    )
                )
            self.assertEqual(
                [r["example_id"] for r in chosen],
                [r["example_id"] for r in cohorts["ruler_noise160"]],
            )
            with self.assertRaises(FileExistsError):
                freeze_protocol("fixed", "a" * 64, "b" * 64, source, protocol)
            with self.assertRaises(FileExistsError):
                unseal_panels(tokenizer, source, protocol, digest, root / "panels")
            with self.assertRaisesRegex(ValueError, "immutable"):
                freeze_protocol("final", "a" * 64, "b" * 64, source, root / "bad.json")
            with self.assertRaises(ValueError):
                select_families(rows[:-1])


if __name__ == "__main__":
    unittest.main()
