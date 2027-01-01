"""Real shared benchmark adapters and actual CPU generation through panel worker."""

from contextlib import chdir
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import torch
from architectures.taal.qwen.configuration import TaalQwen3Config
from architectures.ttcd.qwen.causal_lm import TTCDQwen3ForCausalLM
from evaluation.shared.benchmarks import RulerBenchmark, BabilongBenchmark
from evaluation.storage import atomic_json, file_sha256
from scripts.external_retrieval_panel_data import evidence_distance
from scripts.retrieval_parallel_audit import baseline_config
import scripts.modal_external_retrieval_panel as worker
from test_acquisition32 import fixture


class ExternalPanelTests(unittest.TestCase):
    def test_real_worker96_predictions_and_official_scores(self):
        self.run_panel(False)

    def test_short_worker48_predictions_and_receipt_contract(self):
        self.run_panel(True)

    def run_panel(self, short):
        torch.set_num_threads(1)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            parent, _, _, tokenizer = fixture(root)
            config = json.loads((parent / "config.json").read_text())
            config["working_memory_size"] = 128
            atomic_json(parent / "config.json", config)
            metadata = json.loads((parent / "training_metadata.json").read_text())
            metadata["files"]["config.json"] = file_sha256(parent / "config.json")
            if short:
                metadata["progress"]["step"] = 1920
            atomic_json(parent / "training_metadata.json", metadata)
            source = root / "panel"
            source.mkdir()
            ruler = [
                {
                    "index": i,
                    "input": "Magic number for KEY is 123. Question: KEY?",
                    "answer_prefix": " Answer:",
                    "outputs": ["123"],
                    "length": 128,
                    "token_position_answer": 24,
                }
                for i in range(16)
            ]
            babi = [
                {
                    "example_id": str(i),
                    "input": "Mary went to the kitchen. John moved to the garden.",
                    "question": "Where is Mary?",
                    "target": "kitchen",
                }
                for i in range(16)
            ]
            manifest = {
                "schema": "external-retrieval-panel-v1",
                "files": {},
                "panels": {},
            }
            for name, rows, task, budget in [
                ("ruler", ruler, "niah_single_1", 128),
                ("babilong", babi, "qa1", 64),
            ]:
                path = source / f"{name}.jsonl"
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                manifest["files"][name] = {"rows": 16, "sha256": file_sha256(path)}
                manifest["panels"][name] = {
                    "task": task,
                    "max_new_tokens": budget,
                    "revision": "fixture",
                }
            if short:
                manifest["files"].pop("babilong")
                manifest["panels"].pop("babilong")
                manifest.update(ruler_max_seq_length=1024, ruler_seed=43)
                manifest["panels"]["ruler"]["evidence"] = [evidence_distance(row, tokenizer, "ruler") for row in ruler]
            atomic_json(source / "manifest.json", manifest)
            if short:
                bad_manifest = dict(manifest, ruler_seed=42)
                atomic_json(source / "manifest.json", bad_manifest)
                with self.assertRaisesRegex(ValueError, "independent-seed"):
                    worker.stage_panel(source, root / "rejected", file_sha256(source / "manifest.json"), True)
                atomic_json(source / "manifest.json", manifest)
                with self.assertRaisesRegex(ValueError, "manifest hash"):
                    worker.stage_panel(source, root / "rejected", "0" * 64, True)
            baseline_calls = []

            def baseline(name, device, output, parity_row, precision):
                baseline_calls.append(name)
                c = baseline_config(
                    TaalQwen3Config.from_pretrained(parent),
                    4096 if name == "u_full" else 128,
                )
                c.execution_precision = "fp32"
                c._attn_implementation = "sdpa"
                return (
                    TTCDQwen3ForCausalLM(c).to(device).eval(),
                    tokenizer,
                    {
                        "checkpoint": "tiny-untouched",
                        "tokenizer": "tiny",
                        "revision": "fixture",
                        "precision": precision,
                    },
                )

            request = {
                "name": "cpu-external-panel",
                "dataset_sha256": "a" * 64,
                "source_sha256": "b" * 64,
                "suite": "varied-answer-eos",
                "hours": 1 / 3 if short else 0.75,
                "attempts": 1,
            }
            with (
                chdir(root),
                patch.object(worker, "prepare_workspace"),
                patch.object(worker, "initial_checkpoint_source", return_value=parent),
                patch.object(worker, "executions", MagicMock()),
                patch.object(worker, "artifacts", MagicMock()),
                patch.object(worker, "cache", MagicMock()),
                patch.object(
                    worker.modal, "current_function_call_id", return_value="cpu"
                ),
                patch.object(worker, "load_baseline", side_effect=baseline),
            ):
                result = (worker.evaluate_ruler_short if short else worker.evaluate).local(
                    request,
                    str(parent),
                    file_sha256(parent / "training_metadata.json"),
                    str(source),
                    file_sha256(source / "manifest.json"),
                    "cpu",
                )
            self.assertTrue(result["complete"], result)
            self.assertEqual(baseline_calls, ["u_full", "u_sw128"])
            self.assertEqual(
                sum(x["completed"] for x in result["conditions"].values()), 48 if short else 96
            )
            output = root / "output" / request["name"]
            self.assertEqual(len(list(output.glob("*/*/token_traces/*.json"))), 48 if short else 96)
            self.assertEqual(
                len(list(output.glob("trained/*/memory_traces/episodes/*.gz"))), 16 if short else 32
            )
            self.assertFalse(list(output.glob("full-attention/*/memory_traces")))
            for mode in ("trained", "sliding-window", "full-attention"):
                r = (
                    json.loads((output / mode / "ruler" / "scores.json").read_text())
                    if (output / mode / "ruler" / "scores.json").exists()
                    else result["conditions"][mode + "/ruler"]["scores"]
                )
                self.assertIn("official_match", str(r))
                if not short:
                    self.assertIn("official_accuracy", str(result["conditions"][mode + "/babilong"]["scores"]))
            benchmark = RulerBenchmark("niah_single_1")
            e = benchmark.prepare(ruler[0], tokenizer)
            self.assertEqual(
                benchmark.score(e, "The number is 123")["official_match"], 1
            )
            self.assertEqual(benchmark.score(e, "The number is 123")["exact_match"], 0)
            b = BabilongBenchmark("qa1")
            e = b.prepare(babi[0], tokenizer)
            self.assertEqual(
                b.score(e, "The most recent location of Mary is kitchen.")[
                    "official_accuracy"
                ],
                1,
            )
            self.assertTrue(
                evidence_distance(babi[0], tokenizer, "babilong")[
                    "evidence_end_to_query_tokens"
                ]
                is not None
            )
            missing = dict(babi[0], input="No explicit matching sentence.")
            self.assertIsNone(
                evidence_distance(missing, tokenizer, "babilong")["beyond_kv128"]
            )
