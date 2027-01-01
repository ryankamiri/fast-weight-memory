"""Matched short word-binding stages, with complete four-assignment minibatches."""

import json
from pathlib import Path
import shutil
import time

import modal
import yaml

from evaluation.shared.benchmarks import exact_match
from evaluation.storage import atomic_json, ensure_manifest, file_sha256, read_results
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

CONDITIONS = ("counterbalanced", "filler-shortcut-control")
app = modal.App("taal-word-counterbalanced-acquisition", include_source=False)


def fact_following(rows, predictions):
    if set(predictions) != {row["example_id"] for row in rows}:
        raise ValueError(
            "Fact-following scoring requires exactly the cohort predictions"
        )
    groups = {}
    for row in rows:
        groups.setdefault(row["group_id"], []).append(row)
    records, correct_edges, edges = [], 0, 0
    for key, group in groups.items():
        if len(group) != 4 or len({row["metadata"]["query_key"] for row in group}) != 1:
            raise ValueError("Expected four assignments per key/filler family")
        spans = {tuple(row["metadata"]["fact_token_spans"][0]) for row in group}
        if len(spans) != 1:
            raise ValueError("Fact spans differ across assignments")
        a, b = next(iter(spans))
        outside = {
            tuple(row["prompt_input_ids"][:a] + row["prompt_input_ids"][b:])
            for row in group
        }
        if len(outside) != 1:
            raise ValueError("Family changes tokens outside the fact")
        correct = [
            exact_match(predictions[row["example_id"]]["hypothesis"], row["answer"])
            for row in group
        ]
        for i, source in enumerate(group):
            for j, target in enumerate(group):
                if source["answer"] != target["answer"]:
                    edges += 1
                    correct_edges += int(correct[i] and correct[j])
        records.append(
            {
                "group_id": key,
                "all_four_exact": all(correct),
                "correct": sum(correct),
                "distinct_assigned_values": len({row["answer"] for row in group}),
                "distinct_predictions": len(
                    {
                        predictions[row["example_id"]]["hypothesis"].strip().casefold()
                        for row in group
                    }
                ),
            }
        )
    return {
        "questions": len(rows),
        "exact_correct": sum(record["correct"] for record in records),
        "families": len(records),
        "all_four_exact": sum(record["all_four_exact"] for record in records),
        "fact_change_ordered_edges": edges,
        "both_endpoints_correct_edges": correct_edges,
        "edge_definition": "Ordered within-family different-value facts, identical outside-fact token IDs; require both source and target exact.",
        "records": records,
    }


def stage_dataset(source, output, manifest_sha256, condition):
    source, output = Path(source), Path(output)
    if (
        condition not in CONDITIONS
        or file_sha256(source / "manifest.json") != manifest_sha256
    ):
        raise ValueError("Dataset condition or manifest identity invalid")
    manifest = json.loads((source / "manifest.json").read_text())
    if manifest.get("design_version") != "crossed-word-binding-v1":
        raise ValueError("Expected frozen crossed-word dataset")
    cohorts = {}
    for split in ("train", "held_combinations", "val"):
        path = source / f"{split}.jsonl"
        if file_sha256(path) != manifest["files"][split]["sha256"]:
            raise ValueError("Frozen dataset file hash mismatch")
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if len(rows) != 32 or any(
            row["metadata"]["condition"] != condition for row in rows
        ):
            raise ValueError("Expected32 rows of the selected arm in every cohort")
        if any(row["metadata"]["verified_gap_tokens"] != 192 for row in rows):
            raise ValueError("Every fact must have exact evicted gap192")
        # Validate family identity and fact-only changes before spending on training.
        fact_following(
            rows, {row["example_id"]: {"hypothesis": row["answer"]} for row in rows}
        )
        cohorts[split] = rows
    for start in range(0, 32, 4):
        block = cohorts["train"][start : start + 4]
        if len({row["group_id"] for row in block}) != 1:
            raise ValueError("Every physicalB4 update must contain one complete family")
        wanted = 4 if condition == "counterbalanced" else 1
        if len({row["answer"] for row in block}) != wanted:
            raise ValueError("Training assignments do not match arm definition")
    if output.exists():
        raise FileExistsError("Stage dataset is immutable")
    shutil.copytree(source, output)
    return cohorts


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=2,
    memory=32768,
    volumes=volumes,
    secrets=[modal.Secret.from_name("taal-wandb")],
    timeout=2400,
    retries=0,
    single_use_containers=True,
    max_containers=2,
)
def learn(
    request,
    checkpoint,
    metadata_sha256,
    dataset,
    manifest_sha256,
    condition,
    device="cuda",
):
    run = CloudRun(**request)
    if run.hours != 2 / 3 or run.attempts != 1 or condition not in CONDITIONS:
        raise ValueError("One registered40-minute arm; no automatic retry")
    if not executions.put(
        f"word-counterbalanced:{run.name}",
        modal.current_function_call_id(),
        skip_if_exists=True,
    ):
        raise ValueError("Already attempted")
    started = time.time()
    prepare_workspace(run)
    parent = initial_checkpoint_source(checkpoint, metadata_sha256, run.name)
    parent_progress = checkpoint_metadata(parent)["progress"]
    output = Path("output") / run.name
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "complete": False,
        "condition": condition,
        "stages": [],
        "automatic_extension": False,
    }
    try:
        cohorts = stage_dataset(dataset, output / "dataset", manifest_sha256, condition)
        recipe, branch = output / "recipe.yaml", output / "resume-step768"
        identity = fork_acquisition_state(
            parent, branch, output / "dataset", recipe, preserve_order=True
        )
        settings = yaml.safe_load(recipe.read_text())
        settings["wandb"]["name"] = run.name
        recipe.write_text(yaml.safe_dump(settings, sort_keys=False))
        ensure_manifest(
            output / "request.json",
            {
                "run": request,
                "stage": identity,
                "condition": condition,
                "dataset_manifest_sha256": manifest_sha256,
                "targets": [832, 896],
                "batch_policy": "B4 complete assignment family; fixed family order across epochs for both arms",
                "optimizer_policy": "Preserve identical parent Adam/scheduler; reset stage data and best metric",
                "audit_policy": "+64train32; +128train32/held32/newkeyval32; serial traces and content/EOS NLL",
                "baseline_rerun": False,
                "hard_seconds": 2400,
                "save_traces": True,
                "confound": "Same32presentations but32unique counterbalanced episodes vs8 unique repeated control episodes",
            },
        )
        artifacts.commit()
        final = Path("checkpoints") / run.name / "final"
        for attempt, target in enumerate((832, 896)):
            if time.time() >= started + 1500:
                summary["stop_reason"] = "Training cutoff; no new segment"
                break
            settings["training"]["max_steps"] = target
            recipe.write_text(yaml.safe_dump(settings, sort_keys=False))
            training = train_until_deadline(
                recipe,
                run.name,
                output,
                started + 1500,
                attempt,
                initial_checkpoint=branch if attempt == 0 else final,
                probe_policy="end-only",
            )
            progress = checkpoint_metadata(final)["progress"]
            snapshot = final.parent / f"word-stage-step{progress['step']}"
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
            # Preserve the partial checkpoint and evidence, but do not spend on another segment.
            chosen = cohorts if target == 896 else {"train": cohorts["train"]}
            audit_path = output / f"audit-step{progress['step']}"
            audit = audit_stage(
                snapshot, chosen, audit_path, started + 2340, run.source_sha256, device
            )
            stage = {
                "target": target,
                "progress": progress,
                "training": training,
                "audit": audit,
                "new_nonfinite_or_skipped_updates": nonfinite,
            }
            if audit["complete"]:
                stage["fact_following"] = {
                    name: fact_following(
                        rows,
                        read_results(
                            audit_path / name / "predictions.jsonl", "example_id"
                        ),
                    )
                    for name, rows in chosen.items()
                }
            summary["stages"].append(stage)
            atomic_json(output / "summary.json", summary)
            artifacts.commit()
            if nonfinite or not audit["complete"] or progress["step"] != target:
                summary["stop_reason"] = (
                    "Nonfinite/skipped update, incomplete segment or audit; no continuation"
                )
                break
            if target == 896:
                summary.update(
                    complete=True, stop_reason="128-update cap; no automatic extension"
                )
        return summary
    except Exception as error:
        summary["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        summary["wall_seconds"] = time.time() - started
        atomic_json(output / "summary.json", summary)
        artifacts.commit()
        cache.commit()


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=2,
    memory=32768,
    volumes=volumes,
    env={"WANDB_MODE": "offline"},
    timeout=1500,
    retries=0,
    single_use_containers=True,
    max_containers=1,
)
def resume_control(
    request, checkpoint, metadata_sha256, manifest_sha256, device="cuda"
):
    """One exact step832 control recovery after external logging failure."""
    from training.config import load_config

    run = CloudRun(**request)
    if run.hours != 25 / 60 or run.attempts != 1:
        raise ValueError("One25-minute recovery, no automatic retry")
    if not executions.put(
        f"word-control-recovery:{run.name}",
        modal.current_function_call_id(),
        skip_if_exists=True,
    ):
        raise ValueError("Recovery already attempted")
    started = time.time()
    prepare_workspace(run)
    parent = initial_checkpoint_source(checkpoint, metadata_sha256, run.name)
    metadata = checkpoint_metadata(parent)
    if metadata["progress"]["step"] != 832:
        raise ValueError("Recovery requires immutable step832, not a fresh initializer")
    output = Path("output") / run.name
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "complete": False,
        "recovery_from": str(parent),
        "automatic_retry": False,
    }
    try:
        settings = metadata["training_config"]
        settings["loss"].pop("objective", None)
        settings["training"]["max_steps"] = 896
        settings["wandb"]["name"] = run.name
        recipe = output / "recipe.yaml"
        recipe.write_text(yaml.safe_dump(settings, sort_keys=False))
        config = load_config(recipe)
        if (
            config.data.batch_size != 4
            or not config.data.preserve_order
            or config.model.memory_chunk_size != 8
            or config.model.execution_precision != "fp32"
            or config.optimizer.lr != 0.0003
            or config.scheduler.warmup_steps != 0
            or config.scheduler.final_lr != 0.0003
            or config.loss.eos_weight != 1
        ):
            raise ValueError("Recovery recipe is not the matched C8B4 control")
        dataset = Path(config.data.manifest_path).parent
        cohorts = stage_dataset(
            dataset, output / "dataset", manifest_sha256, "filler-shortcut-control"
        )
        ensure_manifest(
            output / "request.json",
            {
                "run": request,
                "parent_metadata_sha256": metadata_sha256,
                "parent_trainer_sha256": metadata["files"]["trainer_state.pt"],
                "parent_weights_sha256": metadata["files"]["model.safetensors"],
                "dataset_manifest_sha256": manifest_sha256,
                "starting_step": 832,
                "target_step": 896,
                "reset_state": False,
                "preserved": "Adam/scheduler/RNG/loader RNG/dataset epoch and cursor/progress",
                "wandb_mode": "offline",
                "metrics": "Durable JSONL/stdout plus offline W&B under /artifacts/wandb",
                "hard_seconds": 1500,
                "training_cutoff_seconds": 900,
                "audit_cutoff_seconds": 1440,
            },
        )
        artifacts.commit()
        outcome = train_until_deadline(
            recipe,
            run.name,
            output,
            started + 900,
            0,
            initial_checkpoint=parent,
            probe_policy="end-only",
        )
        final = Path("checkpoints") / run.name / "final"
        progress = checkpoint_metadata(final)["progress"]
        summary.update(progress=progress, training=outcome)
        snapshot = final.parent / f"word-control-recovery-step{progress['step']}"
        copy_checkpoint(
            final, snapshot, sync_directory="/artifacts", modal_volume="taal-runs"
        )
        audit_path = output / "final-audit"
        audit = audit_stage(
            snapshot, cohorts, audit_path, started + 1440, run.source_sha256, device
        )
        summary["audit"] = audit
        if audit["complete"]:
            summary["fact_following"] = {
                name: fact_following(
                    rows,
                    read_results(audit_path / name / "predictions.jsonl", "example_id"),
                )
                for name, rows in cohorts.items()
            }
        summary["complete"] = progress["step"] == 896 and audit["complete"]
        return summary
    except Exception as error:
        summary["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        summary["wall_seconds"] = time.time() - started
        atomic_json(output / "summary.json", summary)
        artifacts.commit()
        cache.commit()
