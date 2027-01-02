"""Actual CPU timed forward/cache state and bounded worker startup contracts."""

import json
import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from jaxtyping import Float
import torch
from test_ruler_gradient_distance import fixture

import scripts.modal_retrieval_inference_benchmark as worker
from architectures.ttcd.qwen.causal_lm import TTCDQwen3ForCausalLM
from evaluation.storage import atomic_json, file_sha256
from scripts.retrieval_inference_benchmark import measure, tensor_storage
from scripts.retrieval_parallel_audit import baseline_config
from scripts.ruler_joint_noise_data import DESIGN as JOINT_DESIGN
from scripts.ruler_word_curriculum_data import DESIGN as CURRICULUM_DESIGN


class InferenceBenchmarkTests(unittest.TestCase):
    def test_unique_storage_and_fresh_state(self):
        torch.set_num_threads(1)
        tensor: Float[torch.Tensor, "16"] = torch.zeros(16)
        storage = tensor_storage(
            {"tensor": tensor, "view": tensor[:4], "alias": tensor}
        )
        self.assertEqual(storage["unique_storage_bytes"], 64)
        self.assertEqual(storage["logical_bytes"], 80)
        model, tokenizer, *_ = fixture()
        ids = tokenizer.encode("The grass is green.", add_special_tokens=False)
        with self.assertRaisesRegex(ValueError, "eval"):
            measure(model, ids, ids[:4])
        model.eval()
        rows = measure(model, ids, ids[:4], 2)
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertTrue(row["finite_endpoint_logits"])
            self.assertEqual(row["state_tokens_seen_after_decode"], len(ids) + 4)
            self.assertGreater(
                row["state_after_prefill"]["memory"]["unique_storage_bytes"], 0
            )

    def test_real_cpu_worker_all_models(self):
        torch.set_num_threads(1)
        model, tokenizer, *_ = fixture()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "checkpoint"
            model.save_pretrained(source)
            tokenizer.save_pretrained(source)
            data, joint = root / "dataset", root / "joint"
            data.mkdir()
            joint.mkdir()

            def row(index, length):
                prompt = "a" + "x" * length + "What is the word?"
                return {
                    "example_id": str(index),
                    "index": str(index),
                    "prompt": prompt,
                    "input": prompt,
                    "answer": "a",
                    "outputs": ["a"],
                    "prompt_input_ids": tokenizer.encode(
                        prompt, add_special_tokens=False
                    ),
                }

            short = [row(i, 24) for i in range(128)]
            long = [row(i, 40) for i in range(32)]
            (data / "val.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in short)
            )
            atomic_json(
                data / "manifest.json",
                {
                    "design_version": CURRICULUM_DESIGN,
                    "condition": "noise-mixture",
                    "files": {"val": {"sha256": file_sha256(data / "val.jsonl")}},
                    "tokenizer_backend": json.loads(
                        tokenizer.backend_tokenizer.to_str()
                    ),
                },
            )
            torch.save(
                {
                    "data": {
                        "identity": {
                            "manifest_sha256": file_sha256(data / "manifest.json")
                        }
                    }
                },
                source / "trainer_state.pt",
            )
            atomic_json(
                source / "training_metadata.json",
                {
                    "progress": {"step": 128},
                    "files": {
                        p.name: file_sha256(p) for p in source.iterdir() if p.is_file()
                    },
                },
            )
            metadata_sha = file_sha256(source / "training_metadata.json")
            atomic_json(joint / "cohorts.json", {"ruler_noise512": long})
            atomic_json(
                joint / "manifest.json",
                {
                    "design_version": JOINT_DESIGN,
                    "source_manifest_sha256": file_sha256(data / "manifest.json"),
                    "parent_metadata_sha256": metadata_sha,
                    "cohorts_sha256": file_sha256(joint / "cohorts.json"),
                },
            )
            (data / "test.jsonl").write_text("SEALED POISON")

            def baseline(mode, device, output, parity_row=None, precision="bf16"):
                self.assertEqual(precision, "fp32")
                bare = TTCDQwen3ForCausalLM(
                    baseline_config(model.config, 4096 if mode == "u_full" else 128)
                )
                with torch.no_grad():
                    for parameter in bare.parameters():
                        parameter.zero_()
                return bare.eval(), tokenizer, {"checkpoint": "cpu", "tokenizer": "cpu"}

            request = {
                "name": "cpu-inference-benchmark",
                "dataset_sha256": "a" * 64,
                "source_sha256": "b" * 64,
                "suite": "varied-answer-eos",
                "hours": 0.25,
                "attempts": 1,
            }

            def prepare_workspace(request):
                self.assertFalse(
                    (root / "output").exists(),
                    "Worker created output before workspace symlinks",
                )
                (root / "artifacts-output").mkdir()
                (root / "output").symlink_to(
                    root / "artifacts-output", target_is_directory=True
                )

            with (
                chdir(root),
                patch.object(
                    worker, "prepare_workspace", side_effect=prepare_workspace
                ),
                patch.object(worker, "initial_checkpoint_source", return_value=source),
                patch.object(worker, "executions", MagicMock()),
                patch.object(worker, "artifacts", MagicMock()),
                patch.object(
                    worker.modal, "current_function_call_id", return_value="cpu"
                ),
                patch.object(worker, "load_baseline", side_effect=baseline),
            ):
                result = worker.benchmark.local(
                    request,
                    str(source),
                    metadata_sha,
                    str(data),
                    file_sha256(data / "manifest.json"),
                    str(joint),
                    file_sha256(joint / "manifest.json"),
                    device="cpu",
                )
            self.assertTrue(result["complete"])
            self.assertTrue(result["source_preserved"])
            self.assertEqual(set(result["modes"]), {"trained", "u_full", "u_sw128"})
            for results in result["modes"].values():
                self.assertEqual(len(results["records"]), 8)
                self.assertTrue(
                    results["trace_overhead_sample"]["matched_untraced_ids"]
                )
                for record in results["records"]:
                    self.assertEqual(len(record["measurements"]), 3)
                    self.assertEqual(
                        record["measurements"][0]["forced_decode_tokens"], 16
                    )
                    self.assertTrue(
                        all(r["finite_endpoint_logits"] for r in record["measurements"])
                    )
