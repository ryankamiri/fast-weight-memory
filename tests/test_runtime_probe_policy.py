"""Runtime probe cadence must not alter resumable recipe or optimizer updates."""

import copy

import pytest
import torch

from training.config import TrainingConfig
from training.engine import Progress, build_scheduler, train
from training.resume import recipe_identity
from test_training import TinyLoader, TinyModel, batch


@pytest.mark.parametrize("eval_at_end", [False, True])
def test_end_only_skips_periodic_and_resume_due_probes_without_changing_updates(eval_at_end):
    config = TrainingConfig()
    config.training.max_steps = 4
    config.training.eval_every_steps = 1
    config.training.eval_at_end = eval_at_end
    config.training.gradient_accumulation_steps = 1
    config.checkpoints.save_steps = [2, 3]
    identity = copy.deepcopy(recipe_identity(config))
    outcomes = {}
    for policy in ("recipe", "end-only"):
        model = TinyModel()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        scheduler = build_scheduler(optimizer, config)
        evaluations = []
        updates = []

        def evaluate(model, progress, should_stop):
            evaluations.append(progress.step)
            return {"val/loss": 1.0}

        train(model, TinyLoader([batch(1)]), TinyLoader([batch(1)]), optimizer,
              scheduler, config, torch.device("cpu"), lambda metrics: None,
              lambda: False, progress=Progress(step=1), evaluate=evaluate,
              on_update=lambda model, progress: updates.append(progress.step), probe_policy=policy)
        outcomes[policy] = (model.weight.detach().clone(), evaluations, updates)
    torch.testing.assert_close(outcomes["recipe"][0], outcomes["end-only"][0], rtol=0, atol=0)
    assert outcomes["recipe"][1] == [1, 2, 3, 4]
    assert outcomes["end-only"][1] == ([4] if eval_at_end else [])
    assert outcomes["recipe"][2] == outcomes["end-only"][2] == [2, 3, 4]
    assert recipe_identity(config) == identity
