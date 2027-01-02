"""Complete CPU entrypoint checks for both matched four-assignment stages."""

import ast
import copy
import os
from contextlib import chdir
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import torch

from data.dataloader import create_dataloader
from evaluation.storage import atomic_json, file_sha256
import scripts.modal_word_counterbalanced as worker
from training.checkpoint_storage import copy_checkpoint
from training.checkpoints import ModelCheckpoints
from training.config import load_config
from training.engine import Progress, build_scheduler, train
from training.optimization import build_optimizer
from training.resume import TrainingState
from training.train import configure_trainable_parameters, load_initial_checkpoint
from test_acquisition32 import fixture


def crossed_fixture(tokenizer, original_manifest, destination, condition):
    destination.mkdir()
    manifest = copy.deepcopy(original_manifest)
    manifest.update(
        generator_version="binding-learnability-v1",
        design_version="crossed-word-binding-v1",
        files={},
    )
    cohorts = {}
    for split in ("train", "held_combinations", "val"):
        rows = []
        for family in range(8):
            key = f"{'new' if split == 'val' else 'known'}{family // 4}"
            prefix = f"{key}: "
            family_id = f"{split}-{family}"
            for variant in range(4):
                value = ("aa", "bb", "cc", "dd")[
                    family % 4
                    if split == "train" and condition == "filler-shortcut-control"
                    else variant
                ]
                prompt = f"{prefix}{value}. filler{family} Answer:"
                prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
                answer_ids = tokenizer.encode(" " + value, add_special_tokens=False)
                span_start = len(tokenizer.encode(prefix, add_special_tokens=False))
                span_end = len(
                    tokenizer.encode(prefix + value, add_special_tokens=False)
                )
                rows.append(
                    {
                        "example_id": f"{family_id}-v{variant}",
                        "group_id": family_id,
                        "answer": value,
                        "prompt": prompt,
                        "prompt_input_ids": prompt_ids,
                        "input_ids": prompt_ids + answer_ids + [tokenizer.eos_token_id],
                        "labels": [-100] * len(prompt_ids)
                        + answer_ids
                        + [tokenizer.eos_token_id],
                        "metadata": {
                            "family_id": family_id,
                            "query_key": key,
                            "bindings": {key: value},
                            "split": split,
                            "variant": f"assignment{variant}",
                            "answer_kind": "words",
                            "condition": condition,
                            "verified_gap_tokens": 192,
                            "fact_token_spans": [[span_start, span_end]],
                            "answerable": True,
                            "abstention_response": "no answer",
                            "value_exposure": "familiar",
                            "template_exposure": "familiar",
                            "requested_gap_tokens": 192,
                            "requested_prefix_tokens": 0,
                            "filler_source": "fixture",
                            "answer_token_count": len(answer_ids),
                        },
                    }
                )
        cohorts[split] = rows
        path = destination / f"{split}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        manifest["files"][split] = {"rows": 32, "sha256": file_sha256(path)}
    atomic_json(destination / "manifest.json", manifest)
    return cohorts


class WordCounterbalancedRunnerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_real_worker_both_conditions_preserves_family_batches_and_exports_audits(
        self,
    ):
        for condition in worker.CONDITIONS:
            with self.subTest(condition=condition), TemporaryDirectory() as directory:
                root = Path(directory)
                parent, data, _, tokenizer = fixture(root)
                source = root / "crossed"
                cohorts = crossed_fixture(
                    tokenizer,
                    json.loads((data / "manifest.json").read_text()),
                    source,
                    condition,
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
                    model = load_initial_checkpoint(config, initial_checkpoint)
                    configure_trainable_parameters(model, "taal_only")
                    loader = create_dataloader(
                        config.data,
                        config.data.train,
                        config.loss,
                        True,
                        config.training.seed,
                    )
                    self.assertFalse(loader.dataset.shuffle)
                    for i in range(0, 32, 4):
                        self.assertEqual(
                            len(
                                {
                                    row["group_id"]
                                    for row in loader.dataset.rows[i : i + 4]
                                }
                            ),
                            1,
                        )
                    optimizer = build_optimizer(model, config)
                    scheduler = build_scheduler(optimizer, config)
                    state = TrainingState(optimizer, scheduler, loader)
                    progress = Progress()
                    saves = ModelCheckpoints(config, name, state, retention="rolling")
                    saves.tokenizer = tokenizer
                    state.restore(initial_checkpoint, config, model, progress, saves)
                    transitions.append((progress.step, config.training.max_steps))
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
                    "name": f"cpu-word-{condition}",
                    "dataset_sha256": "a" * 64,
                    "source_sha256": "b" * 64,
                    "suite": "varied-answer-eos",
                    "hours": 2 / 3,
                    "attempts": 1,
                }
                with (
                    chdir(root),
                    patch.object(worker, "prepare_workspace"),
                    patch.object(
                        worker, "initial_checkpoint_source", return_value=parent
                    ),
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
                        condition,
                        "cpu",
                    )
                    if condition == "filler-shortcut-control":
                        resume_from = (
                            root
                            / "checkpoints"
                            / request["name"]
                            / "word-stage-step832"
                        )
                        resume_sha = file_sha256(resume_from / "trainer_state.pt")
                        recovery_request = dict(
                            request, name="cpu-control-recovery", hours=25 / 60
                        )
                        with patch.object(
                            worker,
                            "initial_checkpoint_source",
                            return_value=resume_from,
                        ):
                            recovered = worker.resume_control.local(
                                recovery_request,
                                str(resume_from),
                                file_sha256(resume_from / "training_metadata.json"),
                                file_sha256(source / "manifest.json"),
                                "cpu",
                            )
                        self.assertTrue(recovered["complete"], recovered)
                        self.assertEqual(recovered["progress"]["step"], 896)
                        self.assertEqual(set(recovered["fact_following"]), set(cohorts))
                        self.assertEqual(
                            file_sha256(resume_from / "trainer_state.pt"), resume_sha
                        )
                        self.assertEqual(
                            file_sha256(
                                root
                                / "checkpoints"
                                / recovery_request["name"]
                                / "final"
                                / "model.safetensors"
                            ),
                            file_sha256(
                                root
                                / "checkpoints"
                                / request["name"]
                                / "final"
                                / "model.safetensors"
                            ),
                        )
                        self.assertEqual(
                            len(
                                list(
                                    (root / "output" / recovery_request["name"]).glob(
                                        "final-audit/*/memory_traces/episodes/*.gz"
                                    )
                                )
                            ),
                            96,
                        )
                self.assertTrue(result["complete"], result)
                self.assertEqual(
                    transitions,
                    [(768, 832), (832, 896)]
                    + ([(832, 896)] if condition == "filler-shortcut-control" else []),
                )
                self.assertEqual(set(result["stages"][0]["fact_following"]), {"train"})
                self.assertEqual(
                    set(result["stages"][1]["fact_following"]), set(cohorts)
                )
                self.assertEqual(
                    result["stages"][1]["fact_following"]["held_combinations"][
                        "fact_change_ordered_edges"
                    ],
                    96,
                )
                self.assertEqual(
                    result["stages"][1]["fact_following"]["train"][
                        "fact_change_ordered_edges"
                    ],
                    96 if condition == "counterbalanced" else 0,
                )
                self.assertEqual(file_sha256(parent / "trainer_state.pt"), parent_sha)
                traces = list(
                    (root / "output" / request["name"]).glob(
                        "audit-step*/*/memory_traces/episodes/*.gz"
                    )
                )
                self.assertEqual(len(traces), 128)

    def test_wandb_mode_is_validated_before_model_loading(self):
        import training.train as trainer

        with patch.dict(os.environ, {"WANDB_MODE": "surprise"}):
            with self.assertRaisesRegex(ValueError, "WANDB_MODE"):
                trainer.main()
        for mode in ("online", "offline", "disabled"):
            with (
                patch.dict(os.environ, {"WANDB_MODE": mode}),
                patch.object(
                    trainer.argparse.ArgumentParser,
                    "parse_args",
                    side_effect=RuntimeError("parser reached"),
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "parser reached"):
                    trainer.main()
        tree = ast.parse(Path(trainer.__file__).read_text())
        calls = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and isinstance(n.func.value, ast.Name)
            and n.func.value.id == "wandb"
            and n.func.attr == "init"
        ]
        self.assertEqual(len(calls), 1)
        self.assertEqual(
            ast.unparse(next(k.value for k in calls[0].keywords if k.arg == "mode")),
            "wandb_mode",
        )

    def test_fact_changes_require_both_endpoints_correct(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _, data, _, tokenizer = fixture(root)
            rows = crossed_fixture(
                tokenizer,
                json.loads((data / "manifest.json").read_text()),
                root / "crossed",
                "counterbalanced",
            )["train"]
            predictions = {
                row["example_id"]: {"hypothesis": row["answer"]} for row in rows
            }
            score = worker.fact_following(rows, predictions)
            self.assertEqual(
                (score["all_four_exact"], score["both_endpoints_correct_edges"]),
                (8, 96),
            )
            predictions[rows[0]["example_id"]]["hypothesis"] = "wrong"
            score = worker.fact_following(rows, predictions)
            self.assertEqual(
                (score["all_four_exact"], score["both_endpoints_correct_edges"]),
                (7, 90),
            )
            changed = copy.deepcopy(rows)
            changed[0]["prompt_input_ids"][-1] = 999
            with self.assertRaisesRegex(ValueError, "outside the fact"):
                worker.fact_following(changed, predictions)
