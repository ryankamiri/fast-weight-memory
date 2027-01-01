import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from transformers import AutoTokenizer
from scripts.external_retrieval_panel_data import MODEL_REVISION
from scripts.ruler_recovery_transfer_data import build

P = (
    Path(__file__).resolve().parents[1]
    / "experiment_results/taal/64_multiepoch_retrieval_2026-12-01"
)


class TransferDataTests(unittest.TestCase):
    def test_actual_tokenizer_axes_and_source_preservation(self):
        tokenizer = AutoTokenizer.from_pretrained(
            "Qwen/Qwen3-0.6B-Base", revision=MODEL_REVISION, local_files_only=True
        )
        source = P / "word-recovery/prepared-final"
        upstream = P / "ruler-words-native/prepared"
        before = {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                source / "manifest.json",
                source / "val.jsonl",
                upstream / "val.jsonl",
            )
        }
        with TemporaryDirectory() as d:
            dest = Path(d) / "prepared"
            result = build(tokenizer, source, upstream, dest)
            cohorts = json.loads((dest / "cohorts.json").read_text())
            self.assertEqual(
                result["counts"], dict(base160=32, controlled512=32, ruler_noise160=32)
            )
            original = [
                json.loads(l) for l in (source / "val.jsonl").read_text().splitlines()
            ][:32]
            for i, row in enumerate(cohorts["base160"]):
                self.assertEqual(row["prompt"], original[i]["prompt"])
            for name, rows in cohorts.items():
                gap = 512 if name == "controlled512" else 160
                for i, row in enumerate(rows):
                    self.assertEqual(row["example_id"], original[i]["example_id"])
                    self.assertEqual(row["answer"], original[i]["answer"])
                    m = row["metadata"]
                    self.assertEqual(
                        m["query_start_token"] - m["value_token_span"][1], gap
                    )
                    self.assertGreater(m["gap_to_prompt_end"], 128)
                    self.assertEqual(row["labels"][-2:], original[i]["labels"][-2:])
                    self.assertEqual(
                        row["prompt"].split("\nWhat is")[1],
                        original[i]["prompt"].split("\nWhat is")[1],
                    )
            with self.assertRaises(FileExistsError):
                build(tokenizer, source, upstream, dest)
        self.assertEqual(
            before,
            {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in before},
        )


if __name__ == "__main__":
    unittest.main()
