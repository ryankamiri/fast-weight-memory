"""Native prompt fields remain intact except the explicit fact value."""

import json
import unittest
from pathlib import Path

from transformers import AutoTokenizer

from scripts.ruler_native_familiar_data import VALUES, transform


class NativeFamiliarTests(unittest.TestCase):
    def test_all_actual_validation_prompts(self):
        tokenizer = AutoTokenizer.from_pretrained(
            "Qwen/Qwen3-0.6B-Base",
            revision="da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
            local_files_only=True,
        )
        path = (
            Path(__file__).resolve().parents[2]
            / "experiment_results/taal/64_multiepoch_retrieval_2026-12-01/ruler-words-native/prepared/val.jsonl"
        )
        original = [json.loads(x) for x in path.read_text().splitlines()]
        rows = []
        for i, old in enumerate(original):
            row = transform(old, tokenizer, VALUES[i % 8])
            rows.append(row)
            self.assertEqual(
                row["prompt"], old["prompt"].replace(old["answer"], row["answer"])
            )
            self.assertEqual(
                row["input"], old["input"].replace(old["answer"], row["answer"])
            )
            self.assertEqual(row["index"], old["index"])
            self.assertEqual(row["metadata"]["query_key"], old["metadata"]["query_key"])
            self.assertEqual(row["outputs"], [row["answer"]])
            self.assertEqual(sum(x != -100 for x in row["labels"]), 2)
        self.assertEqual(sum(r["metadata"]["beyond_kv128"] for r in rows), 108)
        self.assertEqual(
            sum(r["metadata"]["beyond_kv128"] and r["answer"] != "green" for r in rows),
            92,
        )
        self.assertEqual(sum(r["metadata"]["answer_visible"] for r in rows), 20)
        with self.assertRaisesRegex(ValueError, "one matching token"):
            transform(original[0], tokenizer, "rustic-policy")
