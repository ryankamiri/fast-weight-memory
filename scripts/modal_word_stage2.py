"""Bounded expansion from learned crossed word bindings; retain optimizer history."""

import json
from pathlib import Path
import shutil
import time

import modal
import yaml

from evaluation.storage import atomic_json, ensure_manifest, file_sha256
from scripts.cloud_training import CloudRun
from scripts.modal_acquisition32 import fork_acquisition_state
from scripts.modal_batching_pilots import (
    initial_checkpoint_source,
    train_until_deadline,
)
from scripts.modal_chunk8_continuation import audit_stage
from scripts.modal_training import (
    artifacts,
    cache,
    executions,
    image,
    prepare_workspace,
    volumes,
)
from training.checkpoint_storage import checkpoint_metadata, copy_checkpoint

COHORTS = ("acquisition", "held_combinations", "new_filler", "new_keys", "new_values")
PARENT_STEP = 896
TARGET_STEP = 1152
HARD_SECONDS = 5400
app = modal.App("taal-word-stage2-expansion", include_source=False)


def stage_dataset(source, destination, manifest_sha256):
    source, destination = Path(source), Path(destination)
    if file_sha256(source / "manifest.json") != manifest_sha256:
        raise ValueError("Stage2 dataset manifest hash differs")
    manifest = json.loads((source / "manifest.json").read_text())
    if manifest.get("design_version") != "word-stage2-v1":
        raise ValueError("Expected word-stage2-v1")
    for name, count in (
        ("train", 128),
        ("val", 32),
        ("held_combinations", 128),
        ("cohorts", 160),
        ("pretraining", 16),
    ):
        suffix = "json" if name in ("cohorts", "pretraining") else "jsonl"
        path = source / f"{name}.{suffix}"
        if manifest["files"][name] != {"sha256": file_sha256(path), "rows": count}:
            raise ValueError(f"Stage2 file identity/count differs: {name}")
    rows = [
        json.loads(line) for line in (source / "train.jsonl").read_text().splitlines()
    ]
    if len(rows) != 128 or len({r["example_id"] for r in rows}) != 128:
        raise ValueError("Expected128 distinct training rows")
    for start in range(0, 128, 8):
        family = rows[start : start + 8]
        if (
            len({r["group_id"] for r in family}) != 1
            or len({r["answer"] for r in family}) != 8
        ):
            raise ValueError("Keep each eight-assignment family contiguous")
    cohorts = json.loads((source / "cohorts.json").read_text())
    if set(cohorts) != set(COHORTS):
        raise ValueError("Expected five registered cohorts")
    for name, examples in cohorts.items():
        if len(examples) != 32 or len({r["example_id"] for r in examples}) != 32:
            raise ValueError(f"Expected32 unique rows: {name}")
    for row in rows + [r for examples in cohorts.values() for r in examples]:
        if row["metadata"]["verified_gap_tokens"] != 192:
            raise ValueError("Stage2 gap must remain192 beyondKV128")
    shutil.copytree(source, destination)
    return cohorts


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=2,
    memory=32768,
    volumes=volumes,
    env={"WANDB_MODE": "offline"},
    secrets=[modal.Secret.from_name("taal-wandb")],
    timeout=HARD_SECONDS,
    retries=0,
    single_use_containers=True,
    max_containers=1,
)
def learn(
    request, checkpoint, metadata_sha256, dataset, manifest_sha256, device="cuda"
):
    run = CloudRun(**request)
    if run.hours != 1.5 or run.attempts != 1:
        raise ValueError("Exactly one90-minute allocation; no automatic retry")
    if not executions.put(
        f"word-stage2:{run.name}", modal.current_function_call_id(), skip_if_exists=True
    ):
        raise ValueError("Stage2 already attempted")
    started = time.time()
    output = Path("output") / run.name
    summary = {
        "complete": False,
        "automatic_extension": False,
        "target_step": TARGET_STEP,
    }
    try:
        prepare_workspace(run)
        parent = initial_checkpoint_source(checkpoint, metadata_sha256, run.name)
        parent_progress = checkpoint_metadata(parent)["progress"]
        output.mkdir(parents=True, exist_ok=True)
        cohorts = stage_dataset(dataset, output / "dataset", manifest_sha256)
        recipe, initializer = output / "recipe.yaml", output / "initial-step896"
        identity = fork_acquisition_state(
            parent,
            initializer,
            output / "dataset",
            recipe,
            preserve_order=True,
            parent_step=PARENT_STEP,
            additional_updates=256,
        )
        settings = yaml.safe_load(recipe.read_text())
        settings["training"]["max_steps"] = TARGET_STEP
        settings["wandb"]["name"] = run.name
        recipe.write_text(yaml.safe_dump(settings, sort_keys=False))
        ensure_manifest(
            output / "request.json",
            {
                "run": request,
                "stage": identity,
                "dataset_manifest_sha256": manifest_sha256,
                "target_step": TARGET_STEP,
                "updates": 256,
                "presentations": 1024,
                "training_rows": 128,
                "epochs": 8,
                "optimizer_policy": "Preserve Adam/scheduler/model RNG; reset dataset cursor and loader RNG only for new stage",
                "batch_policy": "Fixed16 eight-assignment families; consecutive B4 halves, fixed order every epoch",
                "audit_policy": "No midpoint or initial audit; final five32-row cohorts with generation, content/EOS likelihood and traces",
                "generation_batch_size": 4,
                "batch_scope": "global exact-length; approximate FP32 trace scalars, not bitwise parity",
                "allocation_seconds": HARD_SECONDS,
                "training_cutoff_since_allocation_seconds": 3900,
                "audit_cutoff_since_allocation_seconds": 5340,
                "save_traces": True,
                "budget_reservation_usd": 5.5,
                "wandb_mode": "offline",
            },
        )
        artifacts.commit()
        if time.time() >= started + 3900:
            summary["stop_reason"] = "Startup exceeded training cutoff"
            return summary
        training = train_until_deadline(
            recipe,
            run.name,
            output,
            started + 3900,
            0,
            initial_checkpoint=initializer,
            probe_policy="end-only",
        )
        final = Path("checkpoints") / run.name / "final"
        progress = checkpoint_metadata(final)["progress"]
        snapshot = final.parent / f"stage2-step{progress['step']}"
        copy_checkpoint(
            final, snapshot, sync_directory="/artifacts", modal_volume="taal-runs"
        )
        nonfinite = any(
            progress.get(key, 0) > parent_progress.get(key, 0)
            for key in (
                "skipped_updates",
                "nan_losses",
                "nan_gradients",
                "infinite_losses",
                "infinite_gradients",
            )
        )
        summary.update(
            training=training,
            progress=progress,
            checkpoint=str(snapshot),
            new_nonfinite_or_skipped_updates=nonfinite,
        )
        atomic_json(output / "summary.json", summary)
        artifacts.commit()
        audit = audit_stage(
            snapshot,
            cohorts,
            output / f"audit-step{progress['step']}",
            started + 5340,
            run.source_sha256,
            device,
            generation_batch_size=4,
        )
        summary["audit"] = audit
        summary["complete"] = (
            progress["step"] == TARGET_STEP and audit["complete"] and not nonfinite
        )
        return summary
    finally:
        summary["wall_seconds"] = time.time() - started
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(output / "summary.json", summary)
        artifacts.commit()
        cache.commit()
