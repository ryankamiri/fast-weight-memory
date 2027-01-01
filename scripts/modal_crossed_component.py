"""Crossed-component acquisition from an immutable matched-continuation parent."""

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

PARENT_STEP = 1408
TARGET_STEP = 1536
HARD_SECONDS = 3600
app = modal.App("taal-crossed-component-acquisition", include_source=False)


def stage_dataset(source, destination, manifest_sha256):
    source, destination = Path(source), Path(destination)
    if file_sha256(source / "manifest.json") != manifest_sha256:
        raise ValueError("Component dataset manifest differs")
    manifest = json.loads((source / "manifest.json").read_text())
    if manifest.get("design_version") != "crossed-components-v1":
        raise ValueError("Expected crossed-components-v1")
    for name, entry in manifest["files"].items():
        path = source / f"{name}.{'jsonl' if name in ('train', 'val') else 'json'}"
        if file_sha256(path) != entry["sha256"]:
            raise ValueError(f"Component dataset file changed: {name}")
    rows = [
        json.loads(line) for line in (source / "train.jsonl").read_text().splitlines()
    ]
    if len(rows) != 64 or len({r["example_id"] for r in rows}) != 64:
        raise ValueError("Expected64 distinct training rows")
    for i in range(0, 64, 4):
        batch = rows[i : i + 4]
        if len({r["group_id"] for r in batch}) != 1 or sorted(
            r["metadata"]["component_condition"] for r in batch
        ) != ["anchor", "anchor", "crossed", "crossed"]:
            raise ValueError("Expected matched two-anchor/two-crossed B4 batches")
    cohorts = json.loads((source / "cohorts.json").read_text())
    baseline = json.loads((source / "baseline.json").read_text())
    ancestry = json.loads((source / "ancestry.json").read_text())
    if (
        len(cohorts) != 8
        or any(len(x) != 32 for x in cohorts.values())
        or set(baseline) != {"familiar_controls", "recombined_values"}
        or any(len(x) != 32 for x in baseline.values())
    ):
        raise ValueError("Expected final256 and matched initial64")
    held = {r["answer"] for r in baseline["recombined_values"]}
    if held & (set(ancestry["unique_task_answers"]) | {r["answer"] for r in rows}):
        raise ValueError("Held phrases appear in training ancestry")
    for name in baseline:
        if baseline[name] != cohorts[name]:
            raise ValueError("Before/after recombination rows differ")
    shutil.copytree(source, destination)
    return cohorts, baseline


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
    if run.hours != 1 or run.attempts != 1:
        raise ValueError("Exactly one60-minute allocation; no automatic retry")
    if not executions.put(
        f"crossed-component:{run.name}",
        modal.current_function_call_id(),
        skip_if_exists=True,
    ):
        raise ValueError("Component stage already attempted")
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
        cohorts, baseline = stage_dataset(dataset, output / "dataset", manifest_sha256)
        recipe, initializer = output / "recipe.yaml", output / "initial-step1408"
        identity = fork_acquisition_state(
            parent,
            initializer,
            output / "dataset",
            recipe,
            preserve_order=True,
            parent_step=PARENT_STEP,
            additional_updates=128,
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
                "updates": 128,
                "presentations": 512,
                "training_rows": 64,
                "epochs": 8,
                "optimizer_policy": "Preserve Adam/scheduler/model RNG; reset dataset cursor and loader RNG only for new stage",
                "batch_policy": "Four contexts; B4 has two anchor and two crossed phrases; fixed order every epoch",
                "audit_policy": "Before training: matched recombination64 at1408. Final: same64 plus160prior regression and32crossed acquisition; generation, content/EOS likelihood and traces",
                "generation_batch_size": 4,
                "batch_scope": "global exact-length; approximate FP32 trace scalars, not bitwise parity",
                "allocation_seconds": HARD_SECONDS,
                "training_cutoff_since_allocation_seconds": 2400,
                "audit_cutoff_since_allocation_seconds": 3540,
                "save_traces": True,
                "budget_reservation_usd": 4.0,
                "wandb_mode": "offline",
            },
        )
        artifacts.commit()
        baseline_audit = audit_stage(
            parent,
            baseline,
            output / "baseline-step1408",
            started + 1200,
            run.source_sha256,
            device,
            generation_batch_size=4,
        )
        summary["baseline_audit"] = baseline_audit
        atomic_json(output / "summary.json", summary)
        artifacts.commit()
        if not baseline_audit["complete"]:
            summary["stop_reason"] = "Matched parent baseline incomplete; do not train"
            return summary
        if time.time() >= started + 2400:
            summary["stop_reason"] = "Startup exceeded training cutoff"
            return summary
        training = train_until_deadline(
            recipe,
            run.name,
            output,
            started + 2400,
            0,
            initial_checkpoint=initializer,
            probe_policy="end-only",
        )
        final = Path("checkpoints") / run.name / "final"
        progress = checkpoint_metadata(final)["progress"]
        snapshot = final.parent / f"component-step{progress['step']}"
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
            started + 3540,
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
