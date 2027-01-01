"""Bounded balanced acquisition stage; preserve Adam and reset only data-stage state."""

import copy
import json
from pathlib import Path
import shutil
import tempfile
import time

import modal
import torch
import yaml

from data.dataloader import create_dataloader
from data.retrieval import load_retrieval_splits
from evaluation.storage import atomic_json, ensure_manifest, file_sha256, read_results
from scripts.cloud_training import CloudRun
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
from scripts.varied_retrieval_early_audit import counterfactual_pairs
from training.checkpoint_storage import (
    checkpoint_metadata,
    copy_checkpoint,
    publish_checkpoint,
)
from training.config import load_config
from training.resume import recipe_identity

HARD_SECONDS = 2400
app = modal.App("taal-balanced32-acquisition", include_source=False)


def select_acquisition_rows(rows):
    families = {}
    for row in rows:
        families.setdefault(row["metadata"]["family_id"], []).append(row)
    selected = []
    for kind in ("words", "number"):
        pairs = [
            pair
            for pair in families.values()
            if len(pair) == 2
            and all(row["metadata"]["answer_kind"] == kind for row in pair)
        ]
        if len(pairs) < 8:
            raise ValueError("Need eight complete families of each answer kind")
        selected.extend(row for pair in pairs[:8] for row in pair)
    counterfactual_pairs(
        selected, {row["example_id"]: {"hypothesis": row["answer"]} for row in selected}
    )
    return selected


def pair_metrics(rows, predictions):
    selected = {row["example_id"]: predictions[row["example_id"]] for row in rows}
    result = {"all": counterfactual_pairs(rows, selected)}
    for kind in ("words", "number"):
        subset = [row for row in rows if row["metadata"]["answer_kind"] == kind]
        result[kind] = counterfactual_pairs(
            subset, {row["example_id"]: selected[row["example_id"]] for row in subset}
        )
    numeric = [row for row in rows if row["metadata"]["answer_kind"] == "number"]
    result["numeric_first_character"] = {
        "correct": sum(
            selected[row["example_id"]]["hypothesis"].strip()[:1] == row["answer"][:1]
            for row in numeric
        ),
        "total": len(numeric),
        "scope": "First emitted non-whitespace character; no extraction of a later digit.",
    }
    result["mastered"] = (
        result["all"]["both_exact"] >= 14 and result["number"]["both_exact"] >= 7
    )
    return result


def prepare_data(parent_dataset, destination, baseline_predictions):
    parent_dataset, destination = Path(parent_dataset), Path(destination)
    rows = [
        json.loads(line)
        for line in (parent_dataset / "train.jsonl").read_text().splitlines()
    ]
    if len(rows) != 256 or len({row["example_id"] for row in rows}) != 256:
        raise ValueError("Expected original256 distinct broad training rows")
    selected = select_acquisition_rows(rows)
    val = json.loads((parent_dataset / "audit-cohorts.json").read_text())["val32"]
    if len(val) != 32:
        raise ValueError("Expected existing fixed32 validation rows")
    predictions = read_results(Path(baseline_predictions), "example_id")
    if set(predictions) != {row["example_id"] for row in rows}:
        raise ValueError("Baseline must contain every original256 training prediction")
    manifest = copy.deepcopy(json.loads((parent_dataset / "manifest.json").read_text()))
    manifest["files"] = {}
    manifest["acquisition_stage"] = {
        "selection": "First8 complete families per kind in original train order; no outcome selection",
        "parent_manifest_sha256": file_sha256(parent_dataset / "manifest.json"),
        "baseline_predictions": str(baseline_predictions),
        "baseline_sha256": file_sha256(Path(baseline_predictions)),
    }
    destination.mkdir(parents=True, exist_ok=True)
    for split, records in (("train", selected), ("val", val)):
        path = destination / f"{split}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in records))
        manifest["files"][split] = {"rows": len(records), "sha256": file_sha256(path)}
    ensure_manifest(destination / "manifest.json", manifest)
    cohorts = {"acquisition32": selected, "val32": val}
    ensure_manifest(destination / "audit-cohorts.json", cohorts)
    ensure_manifest(
        destination / "baseline-pairs.json", pair_metrics(selected, predictions)
    )
    ensure_manifest(
        destination / "baseline-predictions.json",
        {row["example_id"]: predictions[row["example_id"]] for row in selected},
    )
    return cohorts


def fork_acquisition_state(
    parent,
    destination,
    dataset,
    recipe,
    preserve_order=False,
    parent_step=768,
    additional_updates=128,
):
    parent, destination, dataset, recipe = map(
        Path, (parent, destination, dataset, recipe)
    )
    metadata = checkpoint_metadata(parent)
    original = metadata["training_config"]
    if (
        metadata["progress"]["step"] != parent_step
        or original["data"]["batch_size"] != 4
        or original["optimizer"]["lr"] != 0.0003
        or original["model"]["memory_chunk_size"] != 8
        or original["model"]["execution_precision"] != "fp32"
        or not original["model"]["memory_pre_rmsnorm"]
        or original["model"]["memory_max_write_grad_norm"] != 1.0
        or original["loss"].get("eos_weight", 1.0) != 1
        or original["loss"].get("prompt_weight", 0) != 0
        or original["scheduler"]["warmup_steps"] != 0
        or original["scheduler"]["final_lr"] != 0.0003
    ):
        raise ValueError(
            f"Expected exact C8 B4 step{parent_step} constantLR.0003 FP32 RMS clip1 EOS parent"
        )
    state = torch.load(
        parent / "trainer_state.pt", map_location="cpu", weights_only=False
    )
    original_path = recipe.parent / "parent-recipe.yaml"
    parent_settings = copy.deepcopy(original)
    parent_settings["loss"].pop("objective", None)
    original_path.write_text(yaml.safe_dump(parent_settings, sort_keys=False))
    if state["schema"] != "training-resume/v1" or state["recipe"] != recipe_identity(
        load_config(original_path)
    ):
        raise ValueError("Parent trainer recipe does not match metadata")
    settings = copy.deepcopy(original)
    settings["loss"].pop("objective", None)
    settings["data"].update(
        dataset_id=str(dataset),
        manifest_path=str(dataset / "manifest.json"),
        split_files={
            split: str(dataset / f"{split}.jsonl") for split in ("train", "val")
        },
        preserve_order=preserve_order,
    )
    settings["training"].update(
        max_steps=parent_step + min(64, additional_updates), eval_at_end=False
    )
    settings["wandb"]["name"] = "balanced32-acquisition-from-c8-b4-step768"
    recipe.write_text(yaml.safe_dump(settings, sort_keys=False))
    config = load_config(recipe)
    loader = create_dataloader(
        config.data, config.data.train, config.loss, True, config.training.seed
    )
    identity = {
        "parent": str(parent),
        "parent_metadata_sha256": file_sha256(parent / "training_metadata.json"),
        "weights_sha256": metadata["files"]["model.safetensors"],
        "trainer_sha256": metadata["files"]["trainer_state.pt"],
        "preserved": [
            "weights",
            "Adam moments/counters",
            "scheduler",
            "RNG",
            "global step/examples counters",
        ],
        "reset": [
            "dataset identity/order/cursor/epoch",
            "loader RNG",
            "best validation metric",
            "saved-step registry",
        ],
        "starting_step": parent_step,
        "max_additional_updates": additional_updates,
    }
    state["recipe"] = recipe_identity(config)
    state["data"] = loader.dataset.state_dict()
    state["loader_rng"] = loader.generator.get_state()
    state["progress"]["epoch"] = 0
    state["best_metric_value"] = None
    state["saved_steps"] = []
    if destination.exists():
        raise FileExistsError("Acquisition initializer is immutable")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".acquisition-", dir=destination.parent))
    try:
        shutil.copytree(parent, temporary, dirs_exist_ok=True)
        torch.save(state, temporary / "trainer_state.pt")
        metadata["progress"] = state["progress"]
        metadata["training_config"] = config.to_dict()
        metadata["files"]["trainer_state.pt"] = file_sha256(
            temporary / "trainer_state.pt"
        )
        metadata["acquisition_stage"] = identity
        atomic_json(temporary / "training_metadata.json", metadata)
        checkpoint_metadata(temporary)
        publish_checkpoint(temporary, destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return identity


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=2,
    memory=32768,
    volumes=volumes,
    secrets=[modal.Secret.from_name("taal-wandb")],
    timeout=HARD_SECONDS,
    retries=0,
    single_use_containers=True,
    max_containers=1,
)
def acquire(request, checkpoint, metadata_sha256, baseline_predictions, device="cuda"):
    run = CloudRun(**request)
    if run.hours != 2 / 3 or run.attempts != 1:
        raise ValueError("One40-minute allocation, no automatic retry")
    if not executions.put(
        f"acquisition32:{run.name}",
        modal.current_function_call_id(),
        skip_if_exists=True,
    ):
        raise ValueError("Already attempted")
    started = time.time()
    prepare_workspace(run)
    parent = initial_checkpoint_source(checkpoint, metadata_sha256, run.name)
    parent_metadata = checkpoint_metadata(parent)
    baseline_manifest = json.loads(
        (Path(baseline_predictions).parent / "manifest.json").read_text()
    )
    backend = baseline_manifest["backend"]
    if (
        backend["checkpoint_sha256"] != parent_metadata["files"]["model.safetensors"]
        or backend["memory_read_scale"] != 1.0
    ):
        raise ValueError(
            "Full-training reference must match parent weights and full memory reads"
        )
    parent_dataset = Path(
        parent_metadata["training_config"]["data"]["manifest_path"]
    ).parent
    output = Path("output") / run.name
    output.mkdir(parents=True, exist_ok=True)
    summary = {"complete": False, "stages": [], "automatic_extension": False}
    try:
        cohorts = prepare_data(parent_dataset, output / "dataset", baseline_predictions)
        recipe, branch = output / "recipe.yaml", output / "resume-step768"
        identity = fork_acquisition_state(parent, branch, output / "dataset", recipe)
        load_retrieval_splits(load_config(recipe).data)
        ensure_manifest(
            output / "request.json",
            {
                "run": request,
                "stage": identity,
                "targets": [832, 896],
                "save_traces": True,
                "hard_seconds": HARD_SECONDS,
                "early_stop": "Training both-exact >=14/16 AND numeric both-exact >=7/8; validation never selects stopping",
                "baseline_predictions": str(baseline_predictions),
                "baseline_generation_mode": baseline_manifest.get("batching", "serial"),
                "stage_audit_mode": "serial; B4 baseline may differ numerically, strict scalar parity not claimed",
            },
        )
        artifacts.commit()
        final = Path("checkpoints") / run.name / "final"
        for attempt, target in enumerate((832, 896)):
            if time.time() >= started + 1500:
                summary["stop_reason"] = "Training cutoff; no new segment"
                break
            settings = yaml.safe_load(recipe.read_text())
            settings["training"]["max_steps"] = target
            recipe.write_text(yaml.safe_dump(settings, sort_keys=False))
            trained = train_until_deadline(
                recipe,
                run.name,
                output,
                started + 1500,
                attempt,
                initial_checkpoint=branch if attempt == 0 else final,
                probe_policy="end-only",
            )
            progress = checkpoint_metadata(final)["progress"]
            snapshot = final.parent / f"acquisition-step{progress['step']}"
            copy_checkpoint(
                final, snapshot, sync_directory="/artifacts", modal_volume="taal-runs"
            )
            audit_path = output / f"audit-step{progress['step']}"
            audit = audit_stage(
                snapshot, cohorts, audit_path, started + 2340, run.source_sha256, device
            )
            stage = {
                "target": target,
                "progress": progress,
                "training": trained,
                "audit": audit,
            }
            if audit["complete"]:
                stage["pairs"] = pair_metrics(
                    cohorts["acquisition32"],
                    read_results(
                        audit_path / "acquisition32" / "predictions.jsonl", "example_id"
                    ),
                )
            summary["stages"].append(stage)
            atomic_json(output / "summary.json", summary)
            artifacts.commit()
            if not audit["complete"] or progress["step"] != target:
                summary["stop_reason"] = "Incomplete training or audit; bounded stop"
                break
            if stage["pairs"]["mastered"]:
                summary.update(
                    complete=True,
                    stop_reason="Training paired-mastery criterion reached",
                )
                break
            if target == 896:
                summary.update(complete=True, stop_reason="128-update cap reached")
        return summary
    except Exception as error:
        summary["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        summary["wall_seconds"] = time.time() - started
        atomic_json(output / "summary.json", summary)
        artifacts.commit()
        cache.commit()
