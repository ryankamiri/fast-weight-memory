"""Balanced stage selection, optimizer preservation and actual CPU worker execution."""

from contextlib import chdir
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import torch

from data.dataloader import create_dataloader
from evaluation.storage import atomic_json, file_sha256
import scripts.modal_acquisition32 as worker
from scripts.modal_chunk8_lr_resume import fork_resume_checkpoint
from training.checkpoint_storage import checkpoint_metadata, copy_checkpoint
from training.checkpoints import ModelCheckpoints
from training.config import load_config
from training.engine import Progress, build_scheduler, train
from training.optimization import build_optimizer
from training.resume import TrainingState
from training.train import configure_trainable_parameters, load_initial_checkpoint
from tests.test_acquisition_training import fixture_config
from test_chunk8_lr_resume import make_parent, assert_tree_equal
import test_varied_early_audit


def fixture(root):
    setup = test_varied_early_audit.EarlyAuditTests()
    setup.setUpClass()
    tokenizer = setup.tokenizer
    data_config, _ = fixture_config(root)
    data = Path(data_config.data.manifest_path).parent
    train_rows, val = setup.rows("train", 128), setup.rows("val", 32)
    for row in train_rows[:128]:
        row["metadata"]["answer_kind"] = "words"
        answer = "amber" if row["metadata"]["variant"] == "assignment0" else "anchor"
        row["prompt"] = row["prompt"].replace(row["answer"], answer)
        row["answer"] = answer
        row["metadata"]["bindings"][row["metadata"]["query_key"]] = answer
        prompt_ids = tokenizer.encode(row["prompt"], add_special_tokens=False)
        answer_ids = tokenizer.encode(" " + answer, add_special_tokens=False)
        row["prompt_input_ids"] = prompt_ids
        row["input_ids"] = prompt_ids + answer_ids + [tokenizer.eos_token_id]
        row["labels"] = [-100] * len(prompt_ids) + answer_ids + [tokenizer.eos_token_id]
        row["metadata"]["answer_token_count"] = len(answer_ids)
    manifest = json.loads((data / "manifest.json").read_text())
    for split, rows in [("train", train_rows), ("val", val)]:
        path = data / f"{split}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        manifest["files"][split] = {"rows": len(rows), "sha256": file_sha256(path)}
    atomic_json(data / "manifest.json", manifest)
    atomic_json(data / "audit-cohorts.json", {"val32": val})
    config, parent = make_parent(
        root, 1, len(tokenizer), tokenizer.eos_token_id, data_config.data, row_count=256
    )
    tokenizer.save_pretrained(parent)
    metadata = checkpoint_metadata(parent)
    for path in parent.iterdir():
        if path.name != "training_metadata.json":
            metadata["files"][path.name] = file_sha256(path)
    atomic_json(parent / "training_metadata.json", metadata)
    b4 = parent.parent / "b4-step768-immutable"
    fork_resume_checkpoint(parent, b4, 0.0003, 768, root / "old-b4.yaml", 4)
    state = torch.load(b4 / "trainer_state.pt", weights_only=False)
    state["progress"]["step"] = 768
    torch.save(state, b4 / "trainer_state.pt")
    metadata = checkpoint_metadata(parent)
    # This synthetic fixture advances only counters; tests do not claim768 trained updates.
    metadata = json.loads((b4 / "training_metadata.json").read_text())
    metadata["progress"] = state["progress"]
    metadata["files"]["trainer_state.pt"] = file_sha256(b4 / "trainer_state.pt")
    atomic_json(b4 / "training_metadata.json", metadata)
    baseline = root / "baseline.jsonl"
    atomic_json(
        root / "manifest.json",
        {
            "backend": {
                "checkpoint_sha256": metadata["files"]["model.safetensors"],
                "memory_read_scale": 1.0,
            }
        },
    )
    baseline.write_text(
        "".join(
            json.dumps({"example_id": row["example_id"], "hypothesis": row["answer"]})
            + "\n"
            for row in train_rows
        )
    )
    return b4, data, baseline, tokenizer


class Acquisition32Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_selection_pairs_and_numeric_mastery(self):
        setup = test_varied_early_audit.EarlyAuditTests()
        setup.setUpClass()
        rows = setup.rows("train", 20)
        for row in rows[:20]:
            row["metadata"]["answer_kind"] = "words"
        selected = worker.select_acquisition_rows(rows)
        self.assertEqual(len(selected), 32)
        predictions = {
            row["example_id"]: {"hypothesis": row["answer"]} for row in selected
        }
        metrics = worker.pair_metrics(selected, predictions)
        self.assertTrue(metrics["mastered"])
        self.assertEqual(metrics["number"]["families"], 8)
        for row in [
            row for row in selected if row["metadata"]["answer_kind"] == "number"
        ][:4]:
            predictions[row["example_id"]]["hypothesis"] = "wrong"
        self.assertFalse(worker.pair_metrics(selected, predictions)["mastered"])

    def test_stage_fork_preserves_Adam_and_resets_dataset_only(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            parent, data, baseline, _ = fixture(root)
            before = torch.load(parent / "trainer_state.pt", weights_only=False)
            original_sha = file_sha256(parent / "trainer_state.pt")
            destination = root / "stage"
            destination.mkdir()
            worker.prepare_data(data, destination / "dataset", baseline)
            worker.fork_acquisition_state(
                parent,
                destination / "resume",
                destination / "dataset",
                destination / "recipe.yaml",
            )
            after = torch.load(
                destination / "resume" / "trainer_state.pt", weights_only=False
            )
            for key in ["optimizer", "scheduler", "rng", "trainable_parameters"]:
                assert_tree_equal(self, before[key], after[key])
            self.assertEqual(after["progress"]["step"], 768)
            self.assertEqual(after["data"]["cursor"], 0)
            self.assertEqual(after["data"]["epoch"], 0)
            self.assertNotEqual(after["data"]["identity"], before["data"]["identity"])
            self.assertEqual(file_sha256(parent / "trainer_state.pt"), original_sha)
            self.assertEqual(
                file_sha256(parent / "model.safetensors"),
                file_sha256(destination / "resume" / "model.safetensors"),
            )

    def test_complete_worker_real_cpu_training_restore_audits_and_traces(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            parent, data, baseline, tokenizer = fixture(root)
            metadata_sha = file_sha256(parent / "training_metadata.json")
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
                config = load_config(recipe)
                model = load_initial_checkpoint(config, initial_checkpoint)
                configure_trainable_parameters(model, "taal_only")
                loader = create_dataloader(
                    config.data,
                    config.data.train,
                    config.loss,
                    True,
                    config.training.seed,
                )
                optimizer = build_optimizer(model, config)
                scheduler = build_scheduler(optimizer, config)
                state = TrainingState(optimizer, scheduler, loader)
                progress = Progress()
                saves = ModelCheckpoints(config, name, state, retention="rolling")
                saves.tokenizer = tokenizer
                state.restore(initial_checkpoint, config, model, progress, saves)
                transitions.append(
                    (progress.step, config.training.max_steps, len(loader.dataset.rows))
                )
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
                    training_state=state,
                    probe_policy=probe_policy,
                )
                saves.save_final(model, progress, "completed")
                return {"returncode": 0}

            request = {
                "name": "cpu-acquisition32",
                "dataset_sha256": "a" * 64,
                "source_sha256": "b" * 64,
                "suite": "varied-answer-eos",
                "hours": 2 / 3,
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
                    side_effect=lambda source, target, **kwargs: copy_checkpoint(
                        source, target
                    ),
                ),
            ):
                result = worker.acquire.local(
                    request, str(parent), metadata_sha, str(baseline), "cpu"
                )
            self.assertTrue(result["complete"], result)
            self.assertEqual(transitions[0], (768, 832, 32))
            self.assertEqual(transitions, [(768, 832, 32), (832, 896, 32)])
            for stage in result["stages"]:
                self.assertTrue(stage["audit"]["complete"])
                self.assertEqual(stage["pairs"]["all"]["families"], 16)
                self.assertEqual(
                    stage["audit"]["cohorts"]["val32"]["likelihood"]["questions"], 32
                )
            traces = list(
                (root / "output" / request["name"]).glob(
                    "audit-step*/*/memory_traces/episodes/*.gz"
                )
            )
            self.assertEqual(len(traces), 64 * len(transitions))
            self.assertEqual(checkpoint_metadata(parent)["progress"]["step"], 768)
