"""Run the real worker training CLI with CPU tensors and an offline tracker."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from training import train as cli
from training.checkpoint_storage import resume_checkpoint
from training.config import load_config
from training.resume import TrainingState


class CpuTorch:
    cuda = SimpleNamespace(
        is_available=lambda: True,
        set_device=lambda _: None,
        is_bf16_supported=lambda: True,
        get_device_name=lambda _: "CPU",
    )

    @staticmethod
    def device(*args, **kwargs):
        return torch.device("cpu")

    def __getattr__(self, name):
        return getattr(torch, name)


def train_on_cpu(tokenizer, recipe, name, checkpoint, policy, extra_args=()):
    args = [
        "training.train",
        "--config",
        str(recipe),
        "--resume",
        str(checkpoint),
        "--probe-policy",
        policy,
        "--checkpoint-retention",
        "rolling",
        *extra_args,
    ]
    with (
        patch.object(cli, "torch", CpuTorch()),
        patch.object(cli.AutoTokenizer, "from_pretrained", return_value=tokenizer),
        patch.object(cli.wandb, "init") as init,
        patch.object(sys, "argv", args),
        patch.dict("os.environ", {"CHECKPOINT_RUN_ID": name}),
    ):
        init.return_value.__enter__.return_value = MagicMock(id=name)
        cli.main()
    return {"returncode": 0}


def run_training_cli_on_cpu(
    tokenizer, recipe, name, output, deadline, attempt, initial_checkpoint=None,
    probe_policy="recipe", stop_after_step=None,
):
    """Resume rolling checkpoints while forbidding likelihood probes on generation-only runs."""
    checkpoint = resume_checkpoint(Path("checkpoints") / name) or initial_checkpoint
    extra = () if stop_after_step is None else ("--stop-after-step", str(stop_after_step))
    with patch("training.legacy.retrieval_validation.validate", side_effect=AssertionError("Likelihood must be skipped")):
        return train_on_cpu(tokenizer, recipe, name, checkpoint, probe_policy, extra)


def ruler_training(tokenizer):
    """Check both a fresh fork and exact continuation before the next update."""

    def train(recipe, name, output, deadline, attempt, initial_checkpoint=None, probe_policy="recipe"):
        cfg = load_config(recipe)
        assert (cfg.data.seq_len, cfg.data.batch_size) == (1024, 4)
        state = torch.load(initial_checkpoint / "trainer_state.pt", weights_only=False)
        slots = state["optimizer"]["state"]
        if cfg.training.max_steps == 128:
            assert slots == {} and state["progress"]["step"] == 0
        else:
            assert state["progress"]["step"] == 128
            assert (state["data"]["epoch"], state["data"]["cursor"]) == (0, 512)
            assert slots and all(int(v["step"]) == 128 for v in slots.values())

        restore = TrainingState.restore

        def verify_restore(restored, *args, **kwargs):
            restore(restored, *args, **kwargs)
            assert restored.scheduler.state_dict() == state["scheduler"]
            assert restored.loader.dataset.state_dict() == state["data"]
            assert torch.equal(restored.loader.generator.get_state(), state["loader_rng"])
            assert torch.equal(torch.get_rng_state(), state["rng"]["torch"])
            torch.testing.assert_close(restored.optimizer.state_dict(), state["optimizer"], rtol=0, atol=0)

        with patch.object(TrainingState, "restore", verify_restore):
            return train_on_cpu(
                tokenizer,
                recipe,
                name,
                initial_checkpoint,
                probe_policy,
                ("--recovery-every-steps", "50", "--recovery-every-seconds", "300"),
            )

    return train
