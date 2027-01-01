"""Actual CPU stage2 restoration,256updates and160 traced generations."""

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
import scripts.modal_word_stage2 as worker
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
                self.assertEqual(config.training.max_steps, 1152)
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
                "name": "cpu-word-stage2",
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
                result = worker.learn.local(
                    request,
                    str(parent),
                    file_sha256(parent / "training_metadata.json"),
                    str(source),
                    file_sha256(source / "manifest.json"),
                    "cpu",
                )
                self.assertTrue(result["complete"])
                self.assertEqual(transitions, [896])
                self.assertEqual(result["progress"]["step"], 1152)
                self.assertEqual(set(result["audit"]["cohorts"]), set(worker.COHORTS))
                audit = root / "output" / request["name"] / "audit-step1152"
                for cohort in worker.COHORTS:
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
