"""Actual tokenizer invariants for the key-only development intervention."""

import json
import unittest
from pathlib import Path

from transformers import AutoTokenizer

from scripts.ruler_key_syntax_data import KEYS, transform


class KeySyntaxTests(unittest.TestCase):
    def test_actual_token_positions_and_non_key_tokens(self):
        tokenizer = AutoTokenizer.from_pretrained(
            "Qwen/Qwen3-0.6B-Base",
            revision="da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
            local_files_only=True,
        )
        path = (
            Path(__file__).resolve().parents[2]
            / "experiment_results/taal/64_multiepoch_retrieval_2026-12-01/word-recovery/curriculum/prepared-noise-mixture/val.jsonl"
        )
        rows = [json.loads(line) for line in path.read_text().splitlines()][:32]
        for original in rows:
            row = transform(
                original, tokenizer, KEYS[original["metadata"]["query_key"]]
            )
            self.assertEqual(row["answer"], original["answer"])
            self.assertEqual(row["labels"], original["labels"])
            self.assertEqual(len(row["prompt_input_ids"]), 234)
            self.assertEqual(row["metadata"]["value_token_span"], [40, 41])
            self.assertEqual(row["metadata"]["query_start_token"], 201)
            self.assertEqual(len(row["metadata"]["key_spans"]), 3)
            self.assertTrue(row["metadata"]["non_key_tokens_identical"])
        with self.assertRaisesRegex(ValueError, "Key token spans changed"):
            transform(rows[0], tokenizer, "a")
