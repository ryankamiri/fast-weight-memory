"""Actual CPU worker: both reset controls, trace coverage and immutable source."""

import json
import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import torch
from test_ruler_gradient_distance import fixture

import scripts.modal_prefact_reset as worker
from evaluation.storage import atomic_json, file_sha256
from scripts.prefact_reset_data import DESIGN


class PrefactWorkerTests(unittest.TestCase):
    def test_actual_three_shards_and_guards(self):
        torch.set_num_threads(1)
        model, tok, _, _, _, _ = fixture()
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "mixed-step128-immutable"
            data = root / "data"
            model.save_pretrained(source)
            tok.save_pretrained(source)
            torch.save(
                {"data": {"identity": {"manifest_sha256": "a" * 64}}},
                source / "trainer_state.pt",
            )
            metadata = {
                "progress": {
                    "step": 128,
                    **{
                        k: 0
                        for k in [
                            "skipped_updates",
                            "nan_losses",
                            "nan_gradients",
                            "infinite_losses",
                            "infinite_gradients",
                        ]
                    },
                },
                "files": {
                    p.name: file_sha256(p) for p in source.iterdir() if p.is_file()
                },
            }
            atomic_json(source / "training_metadata.json", metadata)
            metadata_sha = file_sha256(source / "training_metadata.json")
            before = {p.name: file_sha256(p) for p in source.iterdir() if p.is_file()}
            cohorts = {}
            expected = {}
            for name, n in [("late", 32), ("early", 8)]:
                text = (
                    "The room is quiet. " * (45 if name == "late" else 8)
                    + " What is the word?"
                )
                ids = tok.encode(text, add_special_tokens=False)
                self.assertGreater(len(ids), 408 if name == "late" else 24)
                cohorts[name] = [
                    {
                        "example_id": f"{name}-{i}",
                        "index": f"{name}-{i}",
                        "input": text,
                        "prompt": text,
                        "prompt_input_ids": ids,
                        "outputs": ["green"],
                        "answer": "green",
                        "metadata": {},
                    }
                    for i in range(n)
                ]
                expected[name] = {
                    r["example_id"]: {
                        "generated_token_ids": [tok.eos_token_id],
                        "stop_reason": "eos",
                    }
                    for r in cohorts[name]
                }
            atomic_json(data / "cohorts.json", cohorts)
            atomic_json(data / "expected.json", expected)
            manifest = {
                "design_version": DESIGN,
                "source_manifest_sha256": "a" * 64,
                "parent_metadata_sha256": metadata_sha,
                "cohorts_sha256": file_sha256(data / "cohorts.json"),
                "expected_sha256": file_sha256(data / "expected.json"),
                "boundaries": {"late": 408, "early": 24},
                "tokenizer_backend": json.loads(tok.backend_tokenizer.to_str()),
            }
            atomic_json(data / "manifest.json", manifest)
            request = {
                "name": "cpu-prefact",
                "dataset_sha256": "a" * 64,
                "source_sha256": "b" * 64,
                "suite": "varied-answer-eos",
                "hours": 0.25,
                "attempts": 1,
            }

            def workspace(_):
                if not (root / "output").exists():
                    (root / "artifacts").mkdir()
                    (root / "output").symlink_to(
                        root / "artifacts", target_is_directory=True
                    )

            with (
                chdir(root),
                patch.object(worker, "prepare_workspace", side_effect=workspace),
                patch.object(worker, "initial_checkpoint_source", return_value=source),
                patch.object(worker, "artifacts", MagicMock()),
                patch.object(worker, "executions", MagicMock()),
                patch.object(
                    worker.modal, "current_function_call_id", return_value="cpu"
                ),
            ):
                for shard in [
                    "late-normal",
                    "late-reset",
                    "early",
                    "late-clear",
                    "early-clear",
                    "late-kv-only",
                    "early-kv-only",
                ]:
                    result = worker.evaluate.local(
                        dict(request, name="cpu-" + shard),
                        str(source),
                        metadata_sha,
                        str(data),
                        file_sha256(data / "manifest.json"),
                        shard,
                        "cpu",
                    )
                    self.assertTrue(result["complete"])
                    self.assertEqual(
                        sum(x["completed"] for x in result["conditions"].values()),
                        16
                        if shard == "early"
                        else 8
                        if shard in ("early-clear", "early-kv-only")
                        else 32,
                    )
                    for label, part in result["conditions"].items():
                        if label.endswith("normal"):
                            self.assertTrue(part["normal_parity"])
                        events = json.loads(
                            (
                                root
                                / "output"
                                / ("cpu-" + shard)
                                / (label + "-events.json")
                            ).read_text()
                        )
                        self.assertEqual(
                            sum(e["batch_size"] for e in events), part["completed"]
                        )
                        self.assertTrue(
                            all(
                                e["qwen_kv_preserved"]
                                == (
                                    not (
                                        shard.endswith(("clear", "kv-only"))
                                    )
                                )
                                for e in events
                            )
                        )
                with self.assertRaisesRegex(ValueError, "manifest"):
                    worker.evaluate.local(
                        request,
                        str(source),
                        metadata_sha,
                        str(data),
                        "0" * 64,
                        "early",
                        "cpu",
                    )
                expected["early"]["early-0"]["generated_token_ids"] = [99]
                atomic_json(data / "expected.json", expected)
                manifest["expected_sha256"] = file_sha256(data / "expected.json")
                atomic_json(data / "manifest.json", manifest)
                with self.assertRaisesRegex(ValueError, "parity"):
                    worker.evaluate.local(
                        dict(request, name="cpu-bad-parity"),
                        str(source),
                        metadata_sha,
                        str(data),
                        file_sha256(data / "manifest.json"),
                        "early",
                        "cpu",
                    )
            self.assertEqual(
                before,
                {p.name: file_sha256(p) for p in source.iterdir() if p.is_file()},
            )
