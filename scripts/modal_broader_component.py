"""Broader-component acquisition from an immutable matched-continuation parent."""

import json
import shutil
import time
from pathlib import Path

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
TARGET_STEP = 1920
HARD_SECONDS = 7200
app = modal.App("taal-broader-component-acquisition", include_source=False)


def stage_dataset(source, destination, manifest_sha256):
    source, destination = Path(source), Path(destination)
    if file_sha256(source / "manifest.json") != manifest_sha256:
        raise ValueError("Component dataset manifest differs")
    manifest = json.loads((source / "manifest.json").read_text())
    if manifest.get("design_version") != "broader-components-v1":
        raise ValueError("Expected broader-components-v1")
    for name, entry in manifest["files"].items():
        path = source / f"{name}.{'jsonl' if name in ('train', 'val') else 'json'}"
        if file_sha256(path) != entry["sha256"]:
            raise ValueError(f"Component dataset file changed: {name}")
    rows = [
        json.loads(line) for line in (source / "train.jsonl").read_text().splitlines()
    ]
    if len(rows) != 256 or len({r["example_id"] for r in rows}) != 256:
        raise ValueError("Expected 256 distinct training rows")
    for i in range(0, 256, 4):
        batch = rows[i : i + 4]
        if (
            len({r["group_id"] for r in batch}) != 1
            or len({r["answer"] for r in batch}) != 4
        ):
            raise ValueError("Expected same-context B4 with four distinct answers")
        contexts = []
        for row in batch:
            start, end = row["metadata"]["fact_token_spans"][0]
            ids = row["prompt_input_ids"]
            if not 0 <= start < end <= len(ids):
                raise ValueError("Invalid fact token span")
            contexts.append((ids[:start], ids[end:]))
        if any(context != contexts[0] for context in contexts):
            raise ValueError("Counterbalanced batch changes more than the fact")
    cohorts = json.loads((source / "cohorts.json").read_text())
    baseline = json.loads((source / "baseline.json").read_text())
    ancestry = json.loads((source / "ancestry.json").read_text())
    expected = {
        "acquisition": 32,
        "held_combinations": 32,
        "new_keys": 16,
        "new_filler": 16,
        "regression": 16,
        "new_values": 16,
        "old_recombinations": 32,
    }
    if {name: len(values) for name, values in cohorts.items()} != expected:
        raise ValueError("Expected seven final cohorts totaling 160")
    if {name: len(values) for name, values in baseline.items()} != {
        "held_combinations": 32,
        "regression": 16,
    }:
        raise ValueError("Expected matched parent baseline48")
    held = {
        r["answer"]
        for name in ("held_combinations", "old_recombinations")
        for r in cohorts[name]
    }
    if held & (set(ancestry["unique_task_answers"]) | {r["answer"] for r in rows}):
        raise ValueError("Held phrases appear in training ancestry")
    for name in baseline:
        if baseline[name] != cohorts[name]:
            raise ValueError("Before/after baseline rows differ")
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
    if run.hours != 2 or run.attempts != 1:
        raise ValueError("Exactly one120-minute allocation; no automatic retry")
    if not executions.put(
        f"broader-component:{run.name}",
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
            additional_updates=512,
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
                "updates": 512,
                "presentations": 2048,
                "training_rows": 256,
                "epochs": 8,
                "optimizer_policy": "Preserve Adam/scheduler/model RNG; reset dataset cursor and loader RNG only for new stage",
                "batch_policy": "Same-context counterbalanced B4; four distinct phrases per batch; fixed order every epoch",
                "audit_policy": "Before training: held32 and regression16 at1408. Final: seven cohorts160; old recombination32 has saved identical1408 baseline. Generation, content/EOS likelihood and traces",
                "generation_batch_size": 4,
                "batch_scope": "global exact-length; approximate FP32 trace scalars, not bitwise parity",
                "allocation_seconds": HARD_SECONDS,
                "training_cutoff_since_allocation_seconds": 6000,
                "audit_cutoff_since_allocation_seconds": 7140,
                "save_traces": True,
                "budget_reservation_usd": 6.0,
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
        if time.time() >= started + 6000:
            summary["stop_reason"] = "Startup exceeded training cutoff"
            return summary
        training = train_until_deadline(
            recipe,
            run.name,
            output,
            started + 6000,
            0,
            initial_checkpoint=initializer,
            probe_policy="end-only",
        )
        final = Path("checkpoints") / run.name / "final"
        progress = checkpoint_metadata(final)["progress"]
        snapshot = final.parent / f"broader-component-step{progress['step']}"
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
            started + 7140,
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
