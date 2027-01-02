"""Actual CPU parent baseline, preserved-state128updates and256final traced answers."""

import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from evaluation.storage import atomic_json, file_sha256
import scripts.modal_crossed_component as worker
from test_acquisition32 import fixture
from tests.experiments.continuation import check_cohorts, run_stage


def dataset_fixture(tokenizer, manifest, output):
    from test_word_stage2_runner import dataset_fixture as stage2_fixture

    stage2_fixture(tokenizer, manifest, output)
    train = [
        json.loads(line) for line in (output / "train.jsonl").read_text().splitlines()
    ][:64]
    for i, row in enumerate(train):
        row["metadata"]["component_condition"] = "anchor" if i % 4 < 2 else "crossed"
    cohorts = json.loads((output / "cohorts.json").read_text())
    controls = copy.deepcopy(cohorts["acquisition"])
    held = copy.deepcopy(cohorts["held_combinations"])
    for row in held:
        row["answer"] = "zz"
        ids = tokenizer.encode(" zz", add_special_tokens=False)
        row["input_ids"] = row["prompt_input_ids"] + ids + [tokenizer.eos_token_id]
        row["labels"] = (
            [-100] * len(row["prompt_input_ids"]) + ids + [tokenizer.eos_token_id]
        )
        row["metadata"]["bindings"][row["metadata"]["query_key"]] = "zz"
        row["metadata"]["answer_token_count"] = len(ids)
    baseline = {"familiar_controls": controls, "recombined_values": held}
    cohorts.update(baseline)
    cohorts["crossed_acquisition"] = [
        row for row in train if row["metadata"]["component_condition"] == "crossed"
    ]
    manifest = json.loads((output / "manifest.json").read_text())
    manifest.update(design_version="crossed-components-v1", files={})
    for name, rows in [("train", train), ("val", cohorts["new_keys"])]:
        rows = copy.deepcopy(rows)
        for row in rows:
            row["metadata"]["split"] = name
        path = output / f"{name}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        manifest["files"][name] = {"rows": len(rows), "sha256": file_sha256(path)}
    for name, data in [
        ("cohorts", cohorts),
        ("baseline", baseline),
        ("ancestry", {"unique_task_answers": [r["answer"] for r in train]}),
    ]:
        path = output / f"{name}.json"
        atomic_json(path, data)
        manifest["files"][name] = {"sha256": file_sha256(path)}
    atomic_json(output / "manifest.json", manifest)


class ComponentWorkerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_actual_worker_preserves_adam_and_exports_five_cohorts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            parent, data, _, tokenizer = fixture(root)
            state = torch.load(parent / "trainer_state.pt", weights_only=False)
            state["progress"]["step"] = 1408
            torch.save(state, parent / "trainer_state.pt")
            metadata = json.loads((parent / "training_metadata.json").read_text())
            metadata["progress"] = state["progress"]
            metadata["files"]["trainer_state.pt"] = file_sha256(
                parent / "trainer_state.pt"
            )
            atomic_json(parent / "training_metadata.json", metadata)
            source = root / "stage2"
            dataset_fixture(
                tokenizer, json.loads((data / "manifest.json").read_text()), source
            )
            request = {
                "name": "cpu-crossed-component",
                "dataset_sha256": "a" * 64,
                "source_sha256": "b" * 64,
                "suite": "varied-answer-eos",
                "hours": 1,
                "attempts": 1,
            }
            result = run_stage(
                self, worker, root, parent, source, tokenizer, request, 1536, 64, baseline_step=1408
            )
            self.assertEqual(
                set(result["audit"]["cohorts"]),
                {
                    "acquisition",
                    "held_combinations",
                    "new_filler",
                    "new_keys",
                    "new_values",
                    "familiar_controls",
                    "recombined_values",
                    "crossed_acquisition",
                },
            )
            audit = root / "output" / request["name"] / "audit-step1536"
            check_cohorts(audit, dict.fromkeys(result["audit"]["cohorts"], 32))
            baseline = root / "output" / request["name"] / "baseline-step1408"
            self.assertEqual(
                len(list(baseline.glob("*/memory_traces/episodes/*.gz"))), 64
            )
            self.assertTrue(result["baseline_audit"]["complete"])
