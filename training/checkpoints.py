"""Keep best, final and explicitly selected validation snapshots, with optional complete training state."""

from dataclasses import asdict
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch

from evaluation.storage import file_sha256
from training.checkpoint_storage import recover_replacement


class ModelCheckpoints:
    def __init__(self, config, run_id, training_state=None, tokenizer=None, sync_directory=None):
        self.tokenizer = tokenizer
        self.training_state = training_state
        self.sync_directory = sync_directory
        self.config = config
        self.directory = Path(config.checkpoints.output_dir) / run_id
        self.best_metric_value: float | None = None
        self.saved_steps: set[int] = set()

    def save(self, model, progress, name, val_loss=None, selection_value=None, reason=None):
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.directory / name
        if self.config.checkpoints.save_training_state:
            recover_replacement(target)
        temporary = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=self.directory))
        backup = self.directory / f".{name}-previous"
        
        try:
            model.save_pretrained(temporary, safe_serialization=True)
            if self.tokenizer is not None:
                self.tokenizer.save_pretrained(temporary)
            if self.config.checkpoints.save_training_state:
                if self.training_state is None:
                    raise ValueError("Full checkpoints require a bound optimizer, scheduler and data loader")

                state = self.training_state.capture(self.config, model, progress, self)
                torch.save(state, temporary / "trainer_state.pt")
            metadata = {
                "progress": asdict(progress), "val_loss": val_loss, "reason": reason,
                "selection_metric": self.config.checkpoints.selection_metric,
                "selection_value": selection_value,
                "training_config": self.config.to_dict(),
                "contents": "Model/config only. No optimizer, scheduler, RNG, KV cache, or session fast weights.",
            }
            if self.config.checkpoints.save_training_state:
                metadata["contents"] = "Model plus optimizer, scheduler, RNG, data cursor and selection state. Fresh session memory per episode."
                metadata["files"] = {}
                for path in sorted(temporary.iterdir()):
                    if path.is_file():
                        metadata["files"][path.name] = file_sha256(path)
            (temporary / "training_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
            # Keep the previous snapshot intact until the new one is fully written.
            if backup.exists():
                raise FileExistsError(f"Recover or remove interrupted checkpoint backup first: {backup}")
            if target.exists():
                target.rename(backup)
            try:
                temporary.rename(target)
                if self.sync_directory is not None:
                    # On Modal Volume v2, sync persists the snapshot beyond this container.
                    subprocess.run(["sync", str(self.sync_directory)], check=True)
            except BaseException:
                if backup.exists() and not target.exists():
                    backup.rename(target)
                raise
            if backup.exists():
                shutil.rmtree(backup)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
        print(f"Saved {name} model at optimizer step {progress.step}: {target}", flush=True)

    def on_validation(self, model, progress, metrics):
        metric = self.config.checkpoints.selection_metric
        if metric not in metrics:
            raise ValueError(f"Checkpoint selection metric was not logged: {metric}")
        value = metrics[metric]
        mode = self.config.checkpoints.selection_mode
        improved = (
            self.best_metric_value is None
            or (mode == "min" and value < self.best_metric_value)
            or (mode == "max" and value > self.best_metric_value)
        )
        if self.config.checkpoints.save_best and math.isfinite(value) and improved:
            previous = self.best_metric_value
            self.best_metric_value = value
            try:
                self.save(
                    model, progress, "best", val_loss=metrics.get("val/loss"),
                    selection_value=value, reason=f"best {metric} ({mode})",
                )
            except BaseException:
                self.best_metric_value = previous
                raise

        # A fixed-step snapshot lets accumulation runs be compared both at
        # equal optimizer updates and at equal supervised-example budgets.
        # Save only after complete validation, never from a partial pass.
        should_save_step = (
            progress.step in self.config.checkpoints.save_steps
            and progress.step not in self.saved_steps
            and math.isfinite(value)
            and math.isfinite(metrics.get("val/loss", value))
        )
        if should_save_step:
            self.saved_steps.add(progress.step)
            try:
                self.save(
                    model, progress, f"step-{progress.step}",
                    val_loss=metrics.get("val/loss"), selection_value=value,
                    reason="matched optimizer-step snapshot",
                )
            except BaseException:
                self.saved_steps.remove(progress.step)
                raise

    def save_final(self, model, progress, reason):
        if self.config.checkpoints.save_final:
            self.save(model, progress, "final", reason=reason)
