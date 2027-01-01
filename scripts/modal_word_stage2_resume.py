"""Matched same-data continuation of the completed Stage2 word checkpoint."""

import copy
from pathlib import Path
import time

import modal
import yaml

from evaluation.storage import atomic_json, ensure_manifest
from scripts.cloud_training import CloudRun
from scripts.modal_batching_pilots import initial_checkpoint_source, train_until_deadline
from scripts.modal_chunk8_continuation import audit_stage
from scripts.modal_training import artifacts, cache, executions, image, prepare_workspace, volumes
from scripts.modal_word_stage2 import stage_dataset
from training.checkpoint_storage import checkpoint_metadata, copy_checkpoint
from training.config import load_config

app = modal.App("taal-word-stage2-matched-continuation", include_source=False)
PARENT_STEP = 1152
TARGET_STEP = 1408


@app.function(image=image, gpu="A100-40GB", cpu=2, memory=32768, volumes=volumes,
              env={"WANDB_MODE": "offline"}, secrets=[modal.Secret.from_name("taal-wandb")],
              timeout=5400, retries=0, single_use_containers=True, max_containers=1)
def continue_training(request, checkpoint, metadata_sha256, manifest_sha256, device="cuda"):
    run = CloudRun(**request)
    if run.hours != 1.5 or run.attempts != 1:
        raise ValueError("Exactly one90-minute continuation with no automatic retry")
    if not executions.put(f"word-stage2-resume:{run.name}", modal.current_function_call_id(), skip_if_exists=True):
        raise ValueError("Stage2 continuation already attempted")
    started = time.time()
    output = Path("output") / run.name
    summary = {"complete": False, "automatic_extension": False, "target_step": TARGET_STEP}
    try:
        prepare_workspace(run)
        parent = initial_checkpoint_source(checkpoint, metadata_sha256, run.name)
        metadata = checkpoint_metadata(parent)
        if metadata["progress"]["step"] != PARENT_STEP:
            raise ValueError("Expected immutable completed Stage2 step1152")
        output.mkdir(parents=True, exist_ok=True)
        settings = copy.deepcopy(metadata["training_config"])
        settings["loss"].pop("objective", None)
        settings["training"]["max_steps"] = TARGET_STEP
        settings["wandb"]["name"] = run.name
        recipe = output / "recipe.yaml"
        recipe.write_text(yaml.safe_dump(settings, sort_keys=False))
        config = load_config(recipe)
        if (config.data.batch_size != 4 or not config.data.preserve_order
                or config.model.memory_chunk_size != 8 or config.model.execution_precision != "fp32"
                or config.model.working_memory_size != 128 or config.optimizer.lr != .0003
                or config.scheduler.warmup_steps != 0 or config.scheduler.final_lr != .0003
                or config.loss.eos_weight != 1):
            raise ValueError("Expected unchanged Stage2 C8 B4 FP32 KV128 constantLR3e-4 recipe")
        dataset = Path(config.data.manifest_path).parent
        cohorts = stage_dataset(dataset, output / "dataset", manifest_sha256)
        ensure_manifest(output / "request.json", {
            "run": request, "checkpoint": str(parent), "parent_metadata_sha256": metadata_sha256,
            "parent_weights_sha256": metadata["files"]["model.safetensors"],
            "parent_trainer_sha256": metadata["files"]["trainer_state.pt"],
            "dataset_manifest_sha256": manifest_sha256, "starting_step": PARENT_STEP,
            "target_step": TARGET_STEP, "additional_updates": 256, "additional_presentations": 1024,
            "reset_state": False,
            "preserved": "Adam/scheduler/model RNG/loader RNG/dataset identity/epoch/cursor/best metric",
            "baseline": "Stage2 step1152 exact same five32-row cohorts; compare per-example outcomes",
            "training_cutoff_seconds": 3900, "audit_cutoff_seconds": 5340, "hard_seconds": 5400,
            "budget_reservation_usd": 5.5, "wandb_mode": "offline", "save_traces": True,
        })
        artifacts.commit()
        if time.time() >= started + 3900:
            summary["stop_reason"] = "Startup exceeded training cutoff"
            return summary
        outcome = train_until_deadline(recipe, run.name, output, started + 3900, 0,
                                       initial_checkpoint=parent, probe_policy="end-only")
        final = Path("checkpoints") / run.name / "final"
        progress = checkpoint_metadata(final)["progress"]
        nonfinite = any(progress[key] != metadata["progress"][key] for key in
                        ("skipped_updates", "nan_losses", "nan_gradients", "infinite_losses", "infinite_gradients"))
        snapshot = final.parent / f"stage2-continuation-step{progress['step']}"
        copy_checkpoint(final, snapshot, sync_directory="/artifacts", modal_volume="taal-runs")
        summary.update(training=outcome, progress=progress, checkpoint=str(snapshot),
                       new_nonfinite_or_skipped_updates=nonfinite)
        atomic_json(output / "summary.json", summary)
        artifacts.commit()
        audit = audit_stage(snapshot, cohorts, output / f"audit-step{progress['step']}",
                            started + 5340, run.source_sha256, device, generation_batch_size=4)
        summary["audit"] = audit
        summary["complete"] = progress["step"] == TARGET_STEP and audit["complete"] and not nonfinite
        return summary
    except Exception as error:
        summary["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        summary["wall_seconds"] = time.time() - started
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(output / "summary.json", summary)
        artifacts.commit()
        cache.commit()
