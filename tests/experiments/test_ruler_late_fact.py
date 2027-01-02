"""Actual Qwen token test for matched384-token prefact insertion."""

import json
import unittest
from pathlib import Path

from transformers import AutoTokenizer

from scripts.ruler_late_fact_data import insert_prefix
from scripts.ruler_recovery_transfer_data import RULER_NOISE, transform


class LateFactTests(unittest.TestCase):
    def test_all64_actual_prompts(self):
        tokenizer = AutoTokenizer.from_pretrained(
            "Qwen/Qwen3-0.6B-Base",
            revision="da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
            local_files_only=True,
        )
        path = (
            Path(__file__).resolve().parents[2]
            / "experiment_results/taal/64_multiepoch_retrieval_2026-12-01/word-recovery/curriculum/prepared-noise-mixture/val.jsonl"
        )
        rows = [json.loads(x) for x in path.read_text().splitlines()][:32]
        for gap in (160, 512):
            for original in rows:
                early = transform(original, tokenizer, RULER_NOISE, gap)
                late = insert_prefix(early, tokenizer)
                self.assertEqual(
                    late["prompt_input_ids"][424:], early["prompt_input_ids"][40:]
                )
                self.assertEqual(
                    len(late["prompt_input_ids"]) - len(early["prompt_input_ids"]), 384
                )
                self.assertEqual(late["metadata"]["value_token_span"], [424, 425])
                self.assertEqual(late["metadata"]["gap_to_query_start"], gap)
                self.assertEqual(
                    late["metadata"]["gap_to_prompt_end"],
                    early["metadata"]["gap_to_prompt_end"],
                )
                self.assertEqual(
                    late["metadata"]["query_start_token"] % 8,
                    early["metadata"]["query_start_token"] % 8,
                )
                self.assertEqual(late["answer"], early["answer"])
