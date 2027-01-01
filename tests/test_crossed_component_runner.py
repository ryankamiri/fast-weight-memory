"""Actual CPU parent baseline, preserved-state128updates and256final traced answers."""

import copy
from contextlib import chdir
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import torch

from data.dataloader import create_dataloader
from evaluation.storage import atomic_json, file_sha256
import scripts.modal_crossed_component as worker
from scripts.modal_acquisition32 import fork_acquisition_state
from training.checkpoint_storage import copy_checkpoint
from training.checkpoints import ModelCheckpoints
from training.config import load_config
from training.engine import Progress, build_scheduler, train
from training.optimization import build_optimizer
from training.resume import TrainingState
from training.train import configure_trainable_parameters, load_initial_checkpoint
from test_acquisition32 import fixture
from test_chunk8_lr_resume import assert_tree_equal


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
                self.assertEqual(config.training.max_steps, 1536)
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
                self.assertEqual(len(loader.dataset.rows), 64)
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
                "name": "cpu-crossed-component",
                "dataset_sha256": "a" * 64,
                "source_sha256": "b" * 64,
                "suite": "varied-answer-eos",
                "hours": 1,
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
                self.assertEqual(result["progress"]["step"], 1536)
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
                for cohort in result["audit"]["cohorts"]:
                    self.assertEqual(
                        len(
                            (audit / cohort / "predictions.jsonl")
                            .read_text()
                            .splitlines()
                        ),
                        32,
                    )
                    self.assertEqual(
                        len(
                            (audit / f"{cohort}-likelihood" / "records.jsonl")
                            .read_text()
                            .splitlines()
                        ),
                        32,
                    )
                    self.assertTrue((audit / cohort / "batch-plan.json").exists())
                self.assertEqual(
                    len(list(audit.glob("*/memory_traces/episodes/*.gz"))), 256
                )
                baseline = root / "output" / request["name"] / "baseline-step1408"
                self.assertEqual(
                    len(list(baseline.glob("*/memory_traces/episodes/*.gz"))), 64
                )
                self.assertTrue(result["baseline_audit"]["complete"])
                self.assertEqual(file_sha256(parent / "trainer_state.pt"), parent_sha)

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
