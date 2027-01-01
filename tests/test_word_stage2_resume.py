"""Actual CPU stage2 restoration,256updates and160 traced generations."""

from contextlib import chdir
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import torch

from data.dataloader import create_dataloader
from evaluation.storage import atomic_json, file_sha256
import scripts.modal_word_stage2_resume as worker
from scripts.modal_word_stage2 import COHORTS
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
from test_word_stage2_runner import dataset_fixture


class Stage2ResumeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_actual_worker_preserves_cursor_adam_and_exports_five_cohorts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            parent, data, _, tokenizer = fixture(root)
            source = root / "stage2"
            dataset_fixture(tokenizer, json.loads((data / "manifest.json").read_text()), source)
            branch = root / "step1152"
            fork_acquisition_state(parent, branch, source, root / "branch.yaml", preserve_order=True)
            parent = branch
            state = torch.load(parent / "trainer_state.pt", weights_only=False)
            state["progress"].update(step=1152, epoch=7)
            state["data"].update(epoch=7, cursor=12)
            state["recipe"]["model"]["working_memory_size"] = 128
            torch.save(state, parent / "trainer_state.pt")
            metadata = json.loads((parent / "training_metadata.json").read_text())
            metadata["progress"] = state["progress"]
            metadata["training_config"]["model"]["working_memory_size"] = 128
            model_config = json.loads((parent / "config.json").read_text())
            model_config["working_memory_size"] = 128
            atomic_json(parent / "config.json", model_config)
            metadata["files"]["config.json"] = file_sha256(parent / "config.json")
            metadata["files"]["trainer_state.pt"] = file_sha256(parent / "trainer_state.pt")
            atomic_json(parent / "training_metadata.json", metadata)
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
                config = load_config(recipe)
                self.assertTrue(config.data.preserve_order)
                self.assertEqual(config.training.max_steps, 1408)
                branch = torch.load(
                    initial_checkpoint / "trainer_state.pt", weights_only=False
                )
                for key in ("optimizer", "scheduler", "rng", "data", "loader_rng", "progress"):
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
                self.assertEqual(len(loader.dataset.rows), 128)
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
                assert_tree_equal(self, state["data"], loader.dataset.state_dict())
                assert_tree_equal(self, state["loader_rng"], loader.generator.get_state())
                assert_tree_equal(self, state["optimizer"], optimizer.state_dict())
                self.assertEqual(loader.dataset.state_dict()["cursor"], 12)
                self.assertEqual(loader.dataset.state_dict()["epoch"], 7)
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
                "name": "cpu-word-stage2-resume",
                "dataset_sha256": "a" * 64,
                "source_sha256": "b" * 64,
                "suite": "varied-answer-eos",
                "hours": 1.5,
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
                result = worker.continue_training.local(
                    request,
                    str(parent),
                    file_sha256(parent / "training_metadata.json"),
                    file_sha256(source / "manifest.json"),
                    "cpu",
                )
                self.assertTrue(result["complete"])
                self.assertEqual(transitions, [1152])
                self.assertEqual(result["progress"]["step"], 1408)
                self.assertEqual(set(result["audit"]["cohorts"]), set(COHORTS))
                audit = root / "output" / request["name"] / "audit-step1408"
                for cohort in COHORTS:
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
                self.assertEqual(len(list(audit.glob("*/memory_traces/episodes/*.gz"))), 160)
                self.assertEqual(file_sha256(parent / "trainer_state.pt"), parent_sha)
