"""Complete real CPU runner/trace flow for all three read-only transfer shards."""

from contextlib import chdir
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch
import torch
from evaluation.storage import atomic_json, file_sha256
from tests.experiments.baselines import frozen_recovery, zero_baseline
from scripts.ruler_recovery_confirmation import PROTOCOL
import scripts.modal_recovery_confirmation as worker
from test_ruler_gradient_distance import fixture


class ConfirmationWorkerTests(unittest.TestCase):
    def test_actual_all_shards_and_integrity_guards(self):
        torch.set_num_threads(1)
        model, tokenizer, _, _, _, _ = fixture()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, before = frozen_recovery(root, model, tokenizer)
            dataset = root / "data"
            dataset.mkdir()
            cohorts = {}
            for name, gap in [
                ("base160", 160),
                ("controlled512", 512),
                ("ruler_noise160", 160),
            ]:
                prompt = "a" + "x" * gap + "What is the word?"
                ids = tokenizer.encode(prompt, add_special_tokens=False)
                cohorts[name] = [
                    dict(
                        example_id=str(i),
                        index=str(i),
                        prompt=prompt,
                        input=prompt,
                        answer="a",
                        outputs=["a"],
                        prompt_input_ids=ids,
                        metadata={
                            "split": "test",
                            "query_start_token": gap + 1,
                            "value_token_span": [0, 1],
                        },
                    )
                    for i in range(128 if name == "base160" else 32)
                ]
            atomic_json(dataset / "cohorts.json", cohorts)
            protocol = {
                "status": "frozen-before-unseal",
                "checkpoint": str(source),
                "checkpoint_metadata_sha256": file_sha256(
                    source / "training_metadata.json"
                ),
                "checkpoint_weights_sha256": before["model.safetensors"],
            }
            atomic_json(dataset / "protocol.json", protocol)
            atomic_json(
                dataset / "manifest.json",
                {
                    "design_version": PROTOCOL,
                    **protocol,
                    "protocol_sha256": file_sha256(dataset / "protocol.json"),
                    "selected_transfer_ids": [str(i) for i in range(32)],
                    "source_manifest_sha256": "a" * 64,
                    "cohorts_sha256": file_sha256(dataset / "cohorts.json"),
                    "tokenizer_backend": json.loads(
                        tokenizer.backend_tokenizer.to_str()
                    ),
                },
            )
            baseline_calls = []

            baseline = zero_baseline(model, tokenizer, baseline_calls)

            request = dict(
                name="cpu-recovery-transfer",
                dataset_sha256="a" * 64,
                source_sha256="b" * 64,
                suite="varied-answer-eos",
                hours=0.25,
                attempts=1,
            )
            with (
                chdir(root),
                patch.object(worker, "prepare_workspace"),
                patch.object(worker, "initial_checkpoint_source", return_value=source),
                patch.object(worker, "artifacts", MagicMock()),
                patch.object(worker, "executions", MagicMock()),
                patch.object(
                    worker.modal, "current_function_call_id", return_value="cpu"
                ),
                patch.object(worker, "load_baseline", side_effect=baseline),
            ):
                for shard in (
                    "base-on",
                    "transfer-on",
                    "transfer-off",
                    "transfer-bare",
                ):
                    req = dict(request, name="cpu-transfer-" + shard)
                    result = worker.evaluate.local(
                        req,
                        str(source),
                        file_sha256(source / "training_metadata.json"),
                        str(dataset),
                        file_sha256(dataset / "manifest.json"),
                        shard,
                        "cpu",
                    )
                    self.assertTrue(result["complete"], result)
                    self.assertTrue(result["source_preserved"])
                    self.assertTrue(
                        all(
                            c["completed"] == (128 if shard == "base-on" else 32)
                            for c in result["conditions"].values()
                        )
                    )
                with self.assertRaisesRegex(
                    ValueError, "Confirmation manifest changed"
                ):
                    worker.evaluate.local(
                        request,
                        str(source),
                        "x",
                        str(dataset),
                        "0" * 64,
                        "base-on",
                        "cpu",
                    )
            self.assertEqual(baseline_calls, ["u_full", "u_sw128"])
            self.assertEqual(
                before,
                {p.name: file_sha256(p) for p in source.iterdir() if p.is_file()},
            )
            self.assertEqual(len(list((root / "output").rglob("predictions.jsonl"))), 9)


if __name__ == "__main__":
    unittest.main()
