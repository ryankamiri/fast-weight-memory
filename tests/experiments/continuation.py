"""Shared checks for word curriculum forks and exact continuation."""

from contextlib import chdir
from unittest.mock import MagicMock, patch

import torch

from data.dataloader import create_dataloader
from evaluation.storage import file_sha256
from tests.experiments.test_chunk8_lr_resume import assert_tree_equal
from training.checkpoint_storage import copy_checkpoint
from training.checkpoints import ModelCheckpoints
from training.config import load_config
from training.engine import Progress, build_scheduler, train
from training.optimization import build_optimizer
from training.resume import TrainingState
from training.train import configure_trainable_parameters, load_initial_checkpoint


def run_stage(
    case,
    worker,
    root,
    parent,
    source,
    tokenizer,
    request,
    target_step,
    rows,
    baseline_step=None,
    resume=False,
):
    """Run one real CPU stage, checking the fork before allowing its first update."""
    parent_file = parent / "trainer_state.pt"
    digest = file_sha256(parent_file)
    original = torch.load(parent_file, weights_only=False)
    start = original["progress"]["step"]

    def cpu_train(recipe, name, output, deadline, attempt, initial_checkpoint=None, probe_policy="recipe"):
        if baseline_step is not None:
            assert (output / f"baseline-step{baseline_step}" / "summary.json").is_file()
        config = load_config(recipe)
        assert config.data.preserve_order
        assert config.training.max_steps == target_step
        branch = torch.load(initial_checkpoint / "trainer_state.pt", weights_only=False)
        fields = ["optimizer", "scheduler", "rng"]
        if resume:
            fields.extend(["data", "loader_rng", "progress"])
        for field in fields:
            assert_tree_equal(case, original[field], branch[field])

        model = load_initial_checkpoint(config, initial_checkpoint)
        configure_trainable_parameters(model, "taal_only")
        loader = create_dataloader(config.data, config.data.train, config.loss, True, config.training.seed)
        assert len(loader.dataset.rows) == rows
        optimizer = build_optimizer(model, config)
        scheduler = build_scheduler(optimizer, config)
        state = TrainingState(optimizer, scheduler, loader)
        progress = Progress()
        saves = ModelCheckpoints(config, name, state, retention="rolling")
        saves.tokenizer = tokenizer
        state.restore(initial_checkpoint, config, model, progress, saves)
        assert progress.step == start
        if resume:
            assert_tree_equal(case, original["data"], loader.dataset.state_dict())
            assert_tree_equal(case, original["loader_rng"], loader.generator.get_state())
            assert_tree_equal(case, original["optimizer"], optimizer.state_dict())
            assert (loader.dataset.state_dict()["cursor"], loader.dataset.state_dict()["epoch"]) == (12, 7)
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

    with (
        chdir(root),
        patch.object(worker, "prepare_workspace"),
        patch.object(worker, "initial_checkpoint_source", return_value=parent),
        patch.object(worker, "artifacts", MagicMock()),
        patch.object(worker, "cache", MagicMock()),
        patch.object(worker, "executions", MagicMock()),
        patch.object(worker.modal, "current_function_call_id", return_value="cpu"),
        patch.object(worker, "train_until_deadline", side_effect=cpu_train) as training,
        patch.object(worker, "copy_checkpoint", side_effect=lambda a, b, **kw: copy_checkpoint(a, b)),
    ):
        entry = worker.continue_training if resume else worker.learn
        args = [request, str(parent), file_sha256(parent / "training_metadata.json")]
        if not resume:
            args.append(str(source))
        result = entry.local(*args, file_sha256(source / "manifest.json"), "cpu")
        training.assert_called_once()
    assert result["complete"]
    assert result["progress"]["step"] == target_step
    assert file_sha256(parent_file) == digest
    return result


def check_cohorts(audit, counts):
    for cohort, count in counts.items():
        for path in (audit / cohort / "predictions.jsonl", audit / f"{cohort}-likelihood" / "records.jsonl"):
            assert len(path.read_text().splitlines()) == count, path
        assert (audit / cohort / "batch-plan.json").is_file()
    assert len(list(audit.glob("*/memory_traces/episodes/*.gz"))) == sum(counts.values())
