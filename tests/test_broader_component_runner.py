"""Actual CPU parent baseline, 512 preserved-state updates and 160 final traces."""

import copy
import json
import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import torch
from test_acquisition32 import fixture
from test_chunk8_lr_resume import assert_tree_equal

import scripts.modal_broader_component as worker
from data.dataloader import create_dataloader
from evaluation.storage import atomic_json, file_sha256
from scripts.modal_acquisition32 import fork_acquisition_state
from training.checkpoint_storage import copy_checkpoint
from training.checkpoints import ModelCheckpoints
from training.config import load_config
from training.engine import Progress, build_scheduler, train
from training.optimization import build_optimizer
from training.resume import TrainingState
from training.train import configure_trainable_parameters, load_initial_checkpoint


def dataset_fixture(tokenizer, manifest, output):
    from test_word_stage2_runner import dataset_fixture as stage2_fixture

    stage2_fixture(tokenizer, manifest, output)
    source = [
        json.loads(line) for line in (output / "train.jsonl").read_text().splitlines()
    ]
    train = []
    for repeat in range(2):
        for original in source:
            row = copy.deepcopy(original)
            row["example_id"] += f"-repeat{repeat}"
            row["group_id"] += f"-repeat{repeat}"
            prefix = row["prompt"].split(": ")[0] + ": "
            row["metadata"]["fact_token_spans"] = [
                [
                    len(tokenizer.encode(prefix, add_special_tokens=False)),
                    len(
                        tokenizer.encode(
                            prefix + row["answer"], add_special_tokens=False
                        )
                    ),
                ]
            ]
            train.append(row)
    old = json.loads((output / "cohorts.json").read_text())
    cohorts = {
        "acquisition": old["acquisition"],
        "held_combinations": old["held_combinations"],
        "new_keys": old["new_keys"][:16],
        "new_filler": old["new_filler"][:16],
        "regression": copy.deepcopy(old["acquisition"][:16]),
        "new_values": old["new_values"][:16],
        "old_recombinations": copy.deepcopy(old["held_combinations"]),
    }
    for name in ("held_combinations", "old_recombinations"):
        for row in cohorts[name]:
            row["example_id"] = name + row["example_id"]
            row["answer"] = "zz"
            ids = tokenizer.encode(" zz", add_special_tokens=False)
            row["input_ids"] = row["prompt_input_ids"] + ids + [tokenizer.eos_token_id]
            row["labels"] = (
                [-100] * len(row["prompt_input_ids"]) + ids + [tokenizer.eos_token_id]
            )
            row["metadata"]["bindings"][row["metadata"]["query_key"]] = "zz"
            row["metadata"]["answer_token_count"] = len(ids)
    baseline = {name: cohorts[name] for name in ("held_combinations", "regression")}
    manifest = json.loads((output / "manifest.json").read_text())
    manifest.update(design_version="broader-components-v1", files={})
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

    def test_actual_worker_preserves_adam_and_exports_seven_cohorts(self):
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
            parent_sha = file_sha256(parent / "trainer_state.pt")
            transitions = []

            def cpu_train(
                recipe,
                name,
                output,
                deadline,
                attempt,
                initial_checkpoint=None,
                probe_policy="recipe",
            ):
                self.assertTrue(
                    (output / "baseline-step1408" / "summary.json").exists()
                )
                config = load_config(recipe)
                self.assertTrue(config.data.preserve_order)
                self.assertEqual(config.training.max_steps, 1920)
                branch = torch.load(
                    initial_checkpoint / "trainer_state.pt", weights_only=False
                )
                for key in ("optimizer", "scheduler", "rng"):
                    assert_tree_equal(self, state[key], branch[key])
                model = load_initial_checkpoint(config, initial_checkpoint)
                configure_trainable_parameters(model, "taal_only")
                loader = create_dataloader(
                    config.data,
                    config.data.train,
                    config.loss,
                    True,
                    config.training.seed,
                )
                self.assertEqual(len(loader.dataset.rows), 256)
                optimizer = build_optimizer(model, config)
                scheduler = build_scheduler(optimizer, config)
                training_state = TrainingState(optimizer, scheduler, loader)
                progress = Progress()
                saves = ModelCheckpoints(
                    config, name, training_state, retention="rolling"
                )
                saves.tokenizer = tokenizer
                training_state.restore(
                    initial_checkpoint, config, model, progress, saves
                )
                transitions.append(progress.step)
                train(
                    model,
                    loader,
                    [],
                    optimizer,
                    scheduler,
                    config,
                    torch.device("cpu"),
                    lambda _: None,
                    lambda: False,
                    progress=progress,
                    training_state=training_state,
                    probe_policy=probe_policy,
                )
                saves.save_final(model, progress, "completed")
                return {"returncode": 0}

            request = {
                "name": "cpu-broader-component",
                "dataset_sha256": "a" * 64,
                "source_sha256": "b" * 64,
                "suite": "varied-answer-eos",
                "hours": 2,
                "attempts": 1,
            }
            with (
                chdir(root),
                patch.object(worker, "prepare_workspace"),
                patch.object(worker, "initial_checkpoint_source", return_value=parent),
                patch.object(worker, "artifacts", MagicMock()),
                patch.object(worker, "cache", MagicMock()),
                patch.object(worker, "executions", MagicMock()),
                patch.object(
                    worker.modal, "current_function_call_id", return_value="cpu"
                ),
                patch.object(worker, "train_until_deadline", side_effect=cpu_train),
                patch.object(
                    worker,
                    "copy_checkpoint",
                    side_effect=lambda a, b, **kw: copy_checkpoint(a, b),
                ),
            ):
                result = worker.learn.local(
                    request,
                    str(parent),
                    file_sha256(parent / "training_metadata.json"),
                    str(source),
                    file_sha256(source / "manifest.json"),
                    "cpu",
                )
                self.assertTrue(result["complete"])
                self.assertEqual(transitions, [1408])
                self.assertEqual(result["progress"]["step"], 1920)
                expected = {
                    "acquisition": 32,
                    "held_combinations": 32,
                    "new_filler": 16,
                    "new_keys": 16,
                    "new_values": 16,
                    "regression": 16,
                    "old_recombinations": 32,
                }
                self.assertEqual(set(result["audit"]["cohorts"]), set(expected))
                audit = root / "output" / request["name"] / "audit-step1920"
                for cohort in result["audit"]["cohorts"]:
                    self.assertEqual(
                        len(
                            (audit / cohort / "predictions.jsonl")
                            .read_text()
                            .splitlines()
                        ),
                        expected[cohort],
                    )
                    self.assertEqual(
                        len(
                            (audit / f"{cohort}-likelihood" / "records.jsonl")
                            .read_text()
                            .splitlines()
                        ),
                        expected[cohort],
                    )
                    self.assertTrue((audit / cohort / "batch-plan.json").exists())
                self.assertEqual(
                    len(list(audit.glob("*/memory_traces/episodes/*.gz"))), 160
                )
                baseline = root / "output" / request["name"] / "baseline-step1408"
                self.assertEqual(
                    len(list(baseline.glob("*/memory_traces/episodes/*.gz"))), 48
                )
                self.assertTrue(result["baseline_audit"]["complete"])
                self.assertEqual(file_sha256(parent / "trainer_state.pt"), parent_sha)

    def test_dataset_guard_rejects_context_changes_and_held_leakage(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _, data, _, tokenizer = fixture(root)
            source = root / "source"
            dataset_fixture(
                tokenizer, json.loads((data / "manifest.json").read_text()), source
            )
            manifest_path = source / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            rows = [
                json.loads(line)
                for line in (source / "train.jsonl").read_text().splitlines()
            ]
            rows[0]["prompt_input_ids"][-1] += 1
            path = source / "train.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            manifest["files"]["train"]["sha256"] = file_sha256(path)
            atomic_json(manifest_path, manifest)
            with self.assertRaisesRegex(ValueError, "more than the fact"):
                worker.stage_dataset(
                    source, root / "bad-context", file_sha256(manifest_path)
                )
            rows[0]["prompt_input_ids"][-1] -= 1
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            manifest["files"]["train"]["sha256"] = file_sha256(path)
            ancestry = source / "ancestry.json"
            atomic_json(ancestry, {"unique_task_answers": ["zz"]})
            manifest["files"]["ancestry"]["sha256"] = file_sha256(ancestry)
            atomic_json(manifest_path, manifest)
            with self.assertRaisesRegex(ValueError, "training ancestry"):
                worker.stage_dataset(
                    source, root / "bad-held", file_sha256(manifest_path)
                )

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
