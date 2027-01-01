"""Actual CPU control entrypoint: immutable trained model and real bare-host generation."""

from contextlib import chdir
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import torch

from architectures.taal.qwen.configuration import TaalQwen3Config
from architectures.ttcd.qwen.causal_lm import TTCDQwen3ForCausalLM
from evaluation.storage import atomic_json, file_sha256
from scripts.retrieval_parallel_audit import baseline_config
import scripts.modal_word_transfer_controls as worker
from test_acquisition32 import fixture
from test_word_counterbalanced_runner import crossed_fixture


class TransferControlsTests(unittest.TestCase):
    def test_real_worker_all192_answers_and_honest_traces(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            parent, data, _, tokenizer = fixture(root)
            metadata = json.loads((parent / "training_metadata.json").read_text())
            metadata["progress"]["step"] = 896
            atomic_json(parent / "training_metadata.json", metadata)
            source = root / "crossed"
            crossed_fixture(
                tokenizer,
                json.loads((data / "manifest.json").read_text()),
                source,
                "counterbalanced",
            )
            calls = []

            def baseline(name, device, output, parity_row, precision):
                calls.append(name)
                config = baseline_config(
                    TaalQwen3Config.from_pretrained(parent),
                    4096 if name == "u_full" else 128,
                )
                config.execution_precision = "fp32"
                config._attn_implementation = "sdpa"
                model = TTCDQwen3ForCausalLM(config).to(device).eval()
                return (
                    model,
                    tokenizer,
                    {
                        "checkpoint": "tiny-untouched",
                        "tokenizer": "tiny",
                        "revision": "fixture",
                        "precision": precision,
                    },
                )

            request = {
                "name": "cpu-transfer-controls",
                "dataset_sha256": "a" * 64,
                "source_sha256": "b" * 64,
                "suite": "varied-answer-eos",
                "hours": 0.25,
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
                result = worker.evaluate.local(
                    request,
                    str(parent),
                    file_sha256(parent / "training_metadata.json"),
                    str(source),
                    file_sha256(source / "manifest.json"),
                    "cpu",
                )
            self.assertTrue(result["complete"], result)
            self.assertEqual(calls, ["u_sw128", "u_full"])
            self.assertEqual(
                sum(v["completed"] for v in result["conditions"].values()), 192
            )
            output = root / "output" / request["name"]
            self.assertEqual(
                len(list(output.glob("reads-off/*/memory_traces/episodes/*.gz"))), 64
            )
            self.assertEqual(len(list(output.glob("*/*/token_traces/*.json"))), 192)
            self.assertFalse(list(output.glob("sliding-window/*/memory_traces")))
            self.assertFalse(list(output.glob("full-attention/*/memory_traces")))
            manifest = json.loads(
                (output / "reads-off" / "val" / "manifest.json").read_text()
            )
            self.assertEqual(manifest["backend"]["memory_read_scale"], 0.0)
            self.assertEqual(manifest["batching"]["max_batch_size"], 4)
            for condition in result["conditions"].values():
                self.assertEqual(condition["scores"]["fact_change_ordered_edges"], 96)

    def test_containment_is_separate_from_exact(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _, data, _, tokenizer = fixture(root)
            rows = crossed_fixture(
                tokenizer,
                json.loads((data / "manifest.json").read_text()),
                root / "crossed",
                "counterbalanced",
            )["val"]
            predictions = {
                r["example_id"]: {"hypothesis": "Answer: " + r["answer"] + "."}
                for r in rows
            }
            result = worker.control_scores(rows, predictions)
            self.assertEqual(result["boundary_contained"], 32)
            self.assertEqual(result["exact_correct"], 0)
            predictions = {
                r["example_id"]: {"hypothesis": "x" + r["answer"] + "x"} for r in rows
            }
            self.assertEqual(
                worker.control_scores(rows, predictions)["boundary_contained"], 0
            )
