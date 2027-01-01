"""Complete real CPU runner/trace flow for all three read-only transfer shards."""

from contextlib import chdir
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch
import torch
from architectures.ttcd.qwen.causal_lm import TTCDQwen3ForCausalLM
from evaluation.storage import atomic_json, file_sha256
from scripts.retrieval_parallel_audit import baseline_config
from scripts.ruler_recovery_confirmation import PROTOCOL
import scripts.modal_recovery_confirmation as worker
from test_ruler_gradient_distance import fixture


class ConfirmationWorkerTests(unittest.TestCase):
    def test_actual_all_shards_and_integrity_guards(self):
        torch.set_num_threads(1)
        model, tokenizer, _, _, _, _ = fixture()
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "recovery-step128-immutable"
            model.save_pretrained(source)
            tokenizer.save_pretrained(source)
            torch.save(
                {"data": {"identity": {"manifest_sha256": "a" * 64}}},
                source / "trainer_state.pt",
            )
            metadata = {
                "progress": {
                    "step": 128,
                    **{
                        k: 0
                        for k in (
                            "skipped_updates",
                            "nan_losses",
                            "nan_gradients",
                            "infinite_losses",
                            "infinite_gradients",
                        )
                    },
                },
                "files": {
                    p.name: file_sha256(p) for p in source.iterdir() if p.is_file()
                },
            }
            atomic_json(source / "training_metadata.json", metadata)
            before = {p.name: file_sha256(p) for p in source.iterdir() if p.is_file()}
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
                "checkpoint_weights_sha256": metadata["files"]["model.safetensors"],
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

            def baseline(name, device, output, parity_row=None, precision="bf16"):
                baseline_calls.append(name)
                config = baseline_config(
                    model.config, 4096 if name == "u_full" else 128
                )
                m = TTCDQwen3ForCausalLM(config)
                with torch.no_grad():
                    for p in m.parameters():
                        p.zero_()
                return (
                    m.eval(),
                    tokenizer,
                    {"checkpoint": "cpu-bare", "tokenizer": "cpu-tokenizer"},
                )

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
