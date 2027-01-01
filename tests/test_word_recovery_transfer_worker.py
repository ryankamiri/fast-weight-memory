"""Complete real CPU runner/trace flow for all three read-only transfer shards."""

import json
import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import torch
from test_ruler_gradient_distance import fixture

import scripts.modal_word_recovery_transfer as worker
from architectures.ttcd.qwen.causal_lm import TTCDQwen3ForCausalLM
from evaluation.storage import atomic_json, file_sha256
from scripts.retrieval_parallel_audit import baseline_config
from scripts.ruler_joint_noise_data import DESIGN as JOINT_DESIGN
from scripts.ruler_recovery_transfer_data import TRANSFER_DESIGN


class TransferWorkerTests(unittest.TestCase):
    def test_actual_qwen_joint_panel(self):
        from transformers import AutoTokenizer

        from scripts.external_retrieval_panel_data import MODEL_REVISION
        from scripts.ruler_joint_noise_data import build

        base = (
            Path(__file__).resolve().parents[1]
            / "experiment_results/taal/64_multiepoch_retrieval_2026-12-01/word-recovery/curriculum"
        )
        tokenizer = AutoTokenizer.from_pretrained(
            "Qwen/Qwen3-0.6B-Base", revision=MODEL_REVISION, local_files_only=True
        )
        with TemporaryDirectory() as tmp:
            destination = Path(tmp) / "joint"
            build(tokenizer, base / "prepared-noise-mixture", "f" * 64, destination)
            rows = json.loads((destination / "cohorts.json").read_text())[
                "ruler_noise512"
            ]
            original = [
                json.loads(line)
                for line in (base / "prepared-noise-mixture/val.jsonl")
                .read_text()
                .splitlines()
            ][:32]
            self.assertEqual(len(rows), 32)
            self.assertEqual(sum(row["answer"] == "green" for row in rows), 4)
            for old, row in zip(original, rows):
                self.assertEqual(old["example_id"], row["example_id"])
                self.assertEqual(
                    row["metadata"]["query_start_token"]
                    - row["metadata"]["value_token_span"][1],
                    512,
                )
                self.assertEqual(len(row["prompt_input_ids"]), 586)
                self.assertEqual(
                    row["metadata"]["query_chunk_phase"],
                    row["metadata"]["parent_query_chunk_phase"],
                )
            self.assertFalse((destination / "test.jsonl").exists())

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
            for name, gap in [("controlled512", 512), ("ruler_noise160", 160)]:
                prompt = "a" + "x" * gap + "What is the word?"
                ids = tokenizer.encode(prompt, add_special_tokens=False)
                cohorts[name] = [
                    {
                        "example_id": str(i),
                        "index": str(i),
                        "prompt": prompt,
                        "input": prompt,
                        "answer": "a",
                        "outputs": ["a"],
                        "prompt_input_ids": ids,
                        "metadata": {
                            "query_start_token": gap + 1,
                            "value_token_span": [0, 1],
                        },
                    }
                    for i in range(32)
                ]
            atomic_json(dataset / "cohorts.json", cohorts)
            atomic_json(
                dataset / "manifest.json",
                {
                    "design_version": TRANSFER_DESIGN,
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

            request = {
                "name": "cpu-recovery-transfer",
                "dataset_sha256": "a" * 64,
                "source_sha256": "b" * 64,
                "suite": "varied-answer-eos",
                "hours": 0.25,
                "attempts": 1,
            }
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
                for shard in ("trained-on", "trained-off", "bare"):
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
                        all(c["completed"] == 32 for c in result["conditions"].values())
                    )
                joint = root / "joint-data"
                joint.mkdir()
                atomic_json(
                    joint / "cohorts.json", {"ruler_noise512": cohorts["controlled512"]}
                )
                atomic_json(
                    joint / "manifest.json",
                    {
                        "design_version": JOINT_DESIGN,
                        "source_manifest_sha256": "a" * 64,
                        "parent_metadata_sha256": file_sha256(
                            source / "training_metadata.json"
                        ),
                        "cohorts_sha256": file_sha256(joint / "cohorts.json"),
                        "tokenizer_backend": json.loads(
                            tokenizer.backend_tokenizer.to_str()
                        ),
                    },
                )
                (joint / "test.jsonl").write_text("SEALED POISON")
                for shard in ("trained", "bare"):
                    req = dict(request, name="cpu-joint-" + shard)
                    result = worker.evaluate.local(
                        req,
                        str(source),
                        file_sha256(source / "training_metadata.json"),
                        str(joint),
                        file_sha256(joint / "manifest.json"),
                        shard,
                        "cpu",
                    )
                    self.assertTrue(result["complete"], result)
                    self.assertEqual(
                        sum(
                            item["completed"] for item in result["conditions"].values()
                        ),
                        64,
                    )
                    self.assertEqual(
                        len(
                            list(
                                (root / "output" / req["name"]).rglob(
                                    "token_traces/*.json"
                                )
                            )
                        ),
                        64,
                    )
                key_manifest = json.loads((joint / "manifest.json").read_text())
                key_manifest["design_version"] = worker.KEY_DESIGN
                atomic_json(
                    joint / "cohorts.json", {"key_syntax160": cohorts["ruler_noise160"]}
                )
                key_manifest["cohorts_sha256"] = file_sha256(joint / "cohorts.json")
                atomic_json(joint / "manifest.json", key_manifest)
                for shard in ("trained", "bare"):
                    result = worker.evaluate.local(
                        dict(request, name="cpu-key-" + shard),
                        str(source),
                        file_sha256(source / "training_metadata.json"),
                        str(joint),
                        file_sha256(joint / "manifest.json"),
                        shard,
                        "cpu",
                    )
                    self.assertTrue(result["complete"], result)
                    self.assertEqual(
                        sum(x["completed"] for x in result["conditions"].values()), 64
                    )
                native = root / "native-data"
                native.mkdir()
                native_rows = json.loads(json.dumps(cohorts["ruler_noise160"]))
                for row in native_rows:
                    row["metadata"].update(
                        gap_to_query_start=160,
                        gap_to_prompt_end=len(row["prompt_input_ids"]) - 1,
                    )
                atomic_json(
                    native / "cohorts.json",
                    {f"native_familiar_{i}": native_rows for i in range(4)},
                )
                native_manifest = dict(
                    key_manifest,
                    design_version=worker.NATIVE_DESIGN,
                    cohorts_sha256=file_sha256(native / "cohorts.json"),
                )
                atomic_json(native / "manifest.json", native_manifest)
                for mode in ("trained-on", "u_full", "u_sw128"):
                    for index in range(4):
                        result = worker.evaluate.local(
                            dict(
                                request,
                                name=f"cpu-native-{mode}-{index}".replace("_", "-"),
                            ),
                            str(source),
                            file_sha256(source / "training_metadata.json"),
                            str(native),
                            file_sha256(native / "manifest.json"),
                            f"{mode}:{index}",
                            "cpu",
                        )
                        self.assertTrue(result["complete"], result)
                        self.assertEqual(
                            sum(x["completed"] for x in result["conditions"].values()),
                            32,
                        )
                atomic_json(
                    native / "cohorts.json",
                    {f"late_fact_{i}": native_rows for i in range(2)},
                )
                native_manifest.update(
                    design_version=worker.LATE_DESIGN,
                    cohorts_sha256=file_sha256(native / "cohorts.json"),
                )
                atomic_json(native / "manifest.json", native_manifest)
                for mode in ("trained-on", "u_full", "u_sw128"):
                    for index in range(2):
                        result = worker.evaluate.local(
                            dict(
                                request,
                                name=f"cpu-late-{mode}-{index}".replace("_", "-"),
                            ),
                            str(source),
                            file_sha256(source / "training_metadata.json"),
                            str(native),
                            file_sha256(native / "manifest.json"),
                            f"{mode}:{index}",
                            "cpu",
                        )
                        self.assertTrue(result["complete"], result)
                with self.assertRaisesRegex(ValueError, "frozen parent"):
                    worker.evaluate.local(
                        dict(request, name="wrong-parent"),
                        str(source),
                        "wrong",
                        str(joint),
                        file_sha256(joint / "manifest.json"),
                        "trained",
                        "cpu",
                    )
                with self.assertRaisesRegex(ValueError, "Wrong transfer manifest"):
                    worker.evaluate.local(
                        request,
                        str(source),
                        "x",
                        str(dataset),
                        "0" * 64,
                        "trained-on",
                        "cpu",
                    )
            self.assertEqual(
                baseline_calls,
                ["u_full", "u_sw128"] * 3
                + ["u_full"] * 4
                + ["u_sw128"] * 4
                + ["u_full"] * 2
                + ["u_sw128"] * 2,
            )
            self.assertEqual(
                before,
                {p.name: file_sha256(p) for p in source.iterdir() if p.is_file()},
            )
            self.assertEqual(
                len(list((root / "output").rglob("predictions.jsonl"))), 34
            )


if __name__ == "__main__":
    unittest.main()
