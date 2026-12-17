"""Keep complete training checkpoints with rolling or explicit-snapshot retention."""

from dataclasses import asdict
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import torch

from evaluation.storage import atomic_json, file_sha256
from training.checkpoint_storage import preserve_durable_final, publish_checkpoint, recover_replacement
from training.taal_timing import training_timing


@contextmanager
def checkpoint_stage(timings, name):
    started = time.perf_counter()
    try:
        yield
    except BaseException:
        timings["failed_stage"] = name
        raise
    finally:
        timings[name + "_wall_s"] = time.perf_counter() - started


class ModelCheckpoints:
    def __init__(self, config, run_id, training_state=None, tokenizer=None, sync_directory=None, retention="snapshots",
                 recovery_every_steps=0, recovery_every_seconds=0, modal_volume=None):
        if retention not in ("snapshots", "rolling"):
            raise ValueError("Checkpoint retention must be snapshots or rolling")
        if retention == "rolling" and (not config.checkpoints.save_training_state or not config.checkpoints.save_final):
            raise ValueError("Rolling checkpoints require complete training state and final saves")
        if recovery_every_steps < 0 or not math.isfinite(recovery_every_seconds) or recovery_every_seconds < 0:
            raise ValueError("Recovery checkpoint intervals must be finite and nonnegative")
        if (recovery_every_steps or recovery_every_seconds or modal_volume is not None) and not config.checkpoints.save_training_state:
            raise ValueError("Recovery and remote commits require complete training state")
        self.retention = retention
        self.tokenizer = tokenizer
        self.training_state = training_state
        self.sync_directory = sync_directory
        self.modal_volume = modal_volume
        self.recovery_every_steps = recovery_every_steps
        self.recovery_every_seconds = recovery_every_seconds
        self.last_saved_monotonic = time.monotonic()
        self.last_current_step = None
        self.config = config
        self.directory = Path(config.checkpoints.output_dir) / run_id
        self.best_metric_value: float | None = None
        self.saved_steps: set[int] = set()

    def save(self, model, progress, name, val_loss=None, selection_value=None, reason=None):
        if self.retention == "rolling" and name not in ("current", "best", "final"):
            raise ValueError("Rolling retention only permits current, best and final")
        if self.config.checkpoints.save_training_state:
            if self.training_state is None:
                raise ValueError("Full checkpoints require a bound optimizer, scheduler and data loader")
            if not getattr(self.training_state, "safe_to_save", True):
                raise ValueError("Cannot serialize an incomplete optimizer update")
            # Detect an unusable CUDA context before touching checkpoint files.
            if hasattr(model, "parameters") and any(parameter.is_cuda for parameter in model.parameters()):
                torch.cuda.synchronize()
        destination = None
        if os.environ.get("TAAL_TIMING_LOG") or os.environ.get("FWM_TRAINING_METRICS"):
            destination = self.directory / "timings.jsonl"
        record = {
            "kind": "training_checkpoint", "step": progress.step,
            "checkpoint": name, "reason": reason,
            "checkpoint_directory": str(self.directory),
            "modal_volume": self.modal_volume,
            "serialization_wall_s": 0.0, "hashing_wall_s": 0.0,
            "volume_sync_wall_s": 0.0,
        }
        with training_timing(record, destination):
            self.directory.mkdir(parents=True, exist_ok=True)
            target = self.directory / name
            if self.config.checkpoints.save_training_state:
                recover_replacement(target)
            temporary = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=self.directory))

            try:
                with checkpoint_stage(record, "serialization"):
                    model.save_pretrained(temporary, safe_serialization=True)
                    if self.tokenizer is not None:
                        self.tokenizer.save_pretrained(temporary)
                    if self.config.checkpoints.save_training_state:
                        state = self.training_state.capture(self.config, model, progress, self)
                        torch.save(state, temporary / "trainer_state.pt")
                metadata = {
                    "progress": asdict(progress), "val_loss": val_loss, "reason": reason,
                    "selection_metric": self.config.checkpoints.selection_metric,
                    "selection_value": selection_value,
                    "training_config": self.config.to_dict(),
                    "checkpoint_retention": self.retention,
                    "contents": "Model/config only. No optimizer, scheduler, RNG, KV cache, or session fast weights.",
                }
                if self.config.checkpoints.save_training_state:
                    metadata["contents"] = "Model plus optimizer, scheduler, RNG, data cursor and selection state. Fresh session memory per episode."
                    metadata["files"] = {}
                    with checkpoint_stage(record, "hashing"):
                        for path in sorted(temporary.iterdir()):
                            if path.is_file():
                                metadata["files"][path.name] = file_sha256(path)
                (temporary / "training_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
                if self.sync_directory is not None:
                    with checkpoint_stage(record, "volume_sync"):
                        publish_checkpoint(temporary, target, self.sync_directory, self.modal_volume)
                elif self.modal_volume is not None:
                    with checkpoint_stage(record, "volume_sync"):
                        publish_checkpoint(temporary, target, modal_volume=self.modal_volume)
                else:
                    publish_checkpoint(temporary, target)
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)
            print(f"Saved {name} model at optimizer step {progress.step}: {target}", flush=True)
            self.last_saved_monotonic = time.monotonic()
            if name == "current":
                self.last_current_step = progress.step

    def on_update(self, model, progress):
        step_due = self.recovery_every_steps and progress.step % self.recovery_every_steps == 0
        time_due = self.recovery_every_seconds and time.monotonic() - self.last_saved_monotonic >= self.recovery_every_seconds
        if step_due or time_due:
            # The engine invokes this only after a complete optimizer update.
            name = "current" if self.retention == "rolling" else "recovery"
            reason = "periodic recovery" if step_due else "elapsed-time recovery"
            self.save(model, progress, name, reason=reason)

    def before_validation(self, model, progress):
        if self.retention == "rolling" and progress.step > 0 and progress.step != self.last_current_step:
            # A long probe can be interrupted before its scores arrive. Preserve
            # completed training now; only a completed probe may select best.
            self.save(model, progress, "current", reason="before validation")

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
        best_metadata = self.directory / "best/training_metadata.json"
        if self.retention == "rolling" and best_metadata.exists():
            # Once the full validation set selects best, tiny training probes
            # must not replace it with a checkpoint selected on fewer examples.
            if json.loads(best_metadata.read_text()).get("selection_scope") == "full_epoch_validation":
                improved = False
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
                    model, progress, "current" if self.retention == "rolling" else f"step-{progress.step}",
                    val_loss=metrics.get("val/loss"), selection_value=value,
                    reason="matched optimizer-step snapshot",
                )
            except BaseException:
                self.saved_steps.remove(progress.step)
                raise

    def save_final(self, model, progress, reason):
        if self.config.checkpoints.save_final:
            self.save(model, progress, "final", reason=reason)

    def save_after_failure(self, model, progress):
        """Save a proven complete update, otherwise retain the last durable state."""
        error = None
        try:
            self.save(model, progress, "final", reason="exception at completed update boundary")
            receipt = {"checkpoint": str(self.directory / "final"), "recovered_step": progress.step,
                       "saved_latest_in_memory": True}
        except Exception as failure:
            error = str(failure)
            receipt = preserve_durable_final(self.directory, self.sync_directory, self.modal_volume)
        receipt["in_memory_step"] = progress.step
        receipt["serialization_error"] = error
        atomic_json(self.directory / "failure-recovery.json", receipt)
        if self.sync_directory is not None:
            subprocess.run(["sync", str(self.sync_directory)], check=True)
        return receipt
