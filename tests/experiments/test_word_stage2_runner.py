"""Actual CPU stage2 restoration,256updates and160 traced generations."""

import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from evaluation.storage import atomic_json, file_sha256
import scripts.modal_word_stage2 as worker
from scripts.modal_acquisition32 import fork_acquisition_state
from test_acquisition32 import fixture
from tests.experiments.continuation import check_cohorts, run_stage
from test_word_counterbalanced_runner import crossed_fixture


def dataset_fixture(tokenizer, manifest, output):
    base = output.parent / "base-data"
    rows = crossed_fixture(tokenizer, manifest, base, "counterbalanced")["train"]

    def family(group, count):
        result = []
        for i in range(count):
            row = copy.deepcopy(rows[0])
            value = chr(97 + i) * 2
            prompt = f"KEY{group}: {value}. filler{group} Answer:"
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            answer = tokenizer.encode(" " + value, add_special_tokens=False)
            row.update(
                example_id=f"{group}-v{i}",
                group_id=str(group),
                answer=value,
                prompt=prompt,
                prompt_input_ids=ids,
                input_ids=ids + answer + [tokenizer.eos_token_id],
                labels=[-100] * len(ids) + answer + [tokenizer.eos_token_id],
            )
            row["metadata"].update(
                family_id=str(group),
                query_key=f"KEY{group}",
                bindings={f"KEY{group}": value},
                answer_token_count=len(answer),
            )
            result.append(row)
        return result

    train_rows = [r for g in range(16) for r in family(g, 8)]
    cohorts = {
        name: [r for g in range(4) for r in family(f"{name}-{g}", 8)]
        for name in worker.COHORTS
    }
    output.mkdir()
    manifest = copy.deepcopy(manifest)
    manifest.update(design_version="word-stage2-v1", files={})
    for split, rows in [
        ("train", train_rows),
        ("val", cohorts["new_keys"]),
        ("held_combinations", [r for g in range(16) for r in family(f"held-{g}", 8)]),
    ]:
        rows = copy.deepcopy(rows)
        for row in rows:
            row["metadata"]["split"] = split
        path = output / f"{split}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        manifest["files"][split] = {"rows": len(rows), "sha256": file_sha256(path)}
    for name, data in [
        ("cohorts", cohorts),
        (
            "pretraining",
            {
                "new_filler": cohorts["new_filler"][:8],
                "gap384": cohorts["new_filler"][8:16],
            },
        ),
    ]:
        path = output / f"{name}.json"
        atomic_json(path, data)
        manifest["files"][name] = {
            "rows": sum(map(len, data.values())),
            "sha256": file_sha256(path),
        }
    atomic_json(output / "manifest.json", manifest)


class Stage2WorkerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_actual_worker_preserves_adam_and_exports_five_cohorts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            parent, data, _, tokenizer = fixture(root)
            state = torch.load(parent / "trainer_state.pt", weights_only=False)
            state["progress"]["step"] = 896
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
                "name": "cpu-word-stage2",
                "dataset_sha256": "a" * 64,
                "source_sha256": "b" * 64,
                "suite": "varied-answer-eos",
                "hours": 1.5,
                "attempts": 1,
            }
            result = run_stage(
                self, worker, root, parent, source, tokenizer, request, 1152, 128
            )
            self.assertEqual(set(result["audit"]["cohorts"]), set(worker.COHORTS))
            audit = root / "output" / request["name"] / "audit-step1152"
            check_cohorts(audit, dict.fromkeys(worker.COHORTS, 32))

    def test_default_fork_contract_is_unchanged(self):
        import inspect

        signature = inspect.signature(fork_acquisition_state)
        self.assertEqual(signature.parameters["parent_step"].default, 768)
        self.assertEqual(signature.parameters["additional_updates"].default, 128)
        self.assertFalse(signature.parameters["preserve_order"].default)
        from scripts.modal_chunk8_continuation import audit_stage

        self.assertEqual(
            inspect.signature(audit_stage).parameters["generation_batch_size"].default,
            1,
        )
