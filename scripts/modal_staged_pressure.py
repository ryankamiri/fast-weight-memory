"""Two bounded continuations of a protected staged checkpoint, with traced audits."""

import json
import os
import shutil
import time
from pathlib import Path

import modal
from transformers import AutoTokenizer

from evaluation.storage import atomic_json, file_sha256
from scripts.cloud_training import CloudRun
from scripts.modal_batching_pilots import (
    initial_checkpoint_source,
    train_until_deadline,
)
from scripts.modal_matched_memory import healthy_final
from scripts.modal_ruler_initialization import initialize_arm
from scripts.modal_ruler_numeric import audit
from scripts.modal_training import (
    artifacts,
    cache,
    executions,
    image,
    prepare_workspace,
    volumes,
)
from scripts.ruler_staged_continuation_data import validate_rows
from training.checkpoint_storage import checkpoint_metadata, copy_checkpoint

app = modal.App(
    os.environ.get("FWM_MODAL_APP_NAME", "taal-staged-pressure-dec03"),
    include_source=False,
)


def prepare_data(
    source, digest, output, tokenizer, arm, parent_digest, include_audit=False, train_rows=128
):
    source = Path(source)
    if file_sha256(source / "manifest.json") != digest:
        raise ValueError("Dataset manifest changed")
    manifest = json.loads((source / "manifest.json").read_text())
    if (
        manifest.get("continuation_design") != "staged-pressure-v1"
        or manifest["arm"] != arm
        or manifest["parent_metadata_sha256"] != parent_digest
        or manifest["tokenizer_backend"]
        != json.loads(tokenizer.backend_tokenizer.to_str())
        or manifest["special_tokens"] != tokenizer.special_tokens_map
    ):
        raise ValueError("Continuation identity or tokenizer differs")
    selected = [("train", train_rows), ("val", 32)] + (
        [("audit_val", 128)] if include_audit else []
    )
    rows = {}
    output.mkdir(parents=True, exist_ok=True)
    for split, count in selected:
        path = source / (split + ".jsonl")
        if file_sha256(path) != manifest["files"][split]["sha256"]:
            raise ValueError("Split changed")
        rows[split] = [json.loads(line) for line in path.read_text().splitlines()]
        validate_rows(rows[split], tokenizer, count)
        shutil.copy2(path, output / path.name)
    shutil.copy2(source / "manifest.json", output / "manifest.json")
    return rows


def begin(request, role, hours):
    run = CloudRun(**request)
    if run.hours != hours or run.attempts != 1:
        raise ValueError("One bounded allocation required")
    if not executions.put(
        "staged-pressure:" + role + ":" + run.name,
        modal.current_function_call_id(),
        skip_if_exists=True,
    ):
        raise ValueError("Already claimed; no automatic paid retries")
    prepare_workspace(run)
    output = Path("output") / run.name
    output.mkdir(parents=True, exist_ok=True)
    return run, output


def finish(output, summary, started):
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
    secrets=[modal.Secret.from_name("taal-wandb")],
    timeout=int(os.environ.get("FWM_STAGED_TRAIN_TIMEOUT", "7200")),
    retries=0,
    max_containers=3,
    single_use_containers=True,
)
def learn(
    request,
    checkpoint,
    metadata_sha256,
    dataset,
    manifest_sha256,
    arm,
    device="cuda",
    updates=128,
    learning_rate=0.0003,
    probe_every=64,
    include_train_probe=True,
    select_best=False,
):
    started = time.time()
    hours = 1 if updates in (32, 64) else 2
    run, output = begin(request, "train", hours)
    summary = {
        "complete": False,
        "arm": arm,
        "reservation_usd": 3 * hours,
        "automatic_extension": False,
    }
    try:
        if arm not in ("a", "b", "c"):
            raise ValueError("Unknown continuation")
        parent = initial_checkpoint_source(checkpoint, metadata_sha256, run.name)
        parent_metadata = checkpoint_metadata(parent)
        parent_weights = parent_metadata["files"]["model.safetensors"]
        tokenizer = AutoTokenizer.from_pretrained(parent, local_files_only=True)
        prepare_data(
            dataset,
            manifest_sha256,
            output / "dataset",
            tokenizer,
            arm,
            metadata_sha256,
        )
        recipe, initial = initialize_arm(
            parent,
            output / "dataset",
            output,
            run.name,
            "inherited",
            updates,
            128,
            1152,
            8,
            16,
            learning_rate=learning_rate,
            probe_every=probe_every,
            include_train_probe=include_train_probe,
            selection_metric="val/probe_greedy_accuracy" if select_best else "val/loss",
            selection_mode="max" if select_best else "min",
        )
        atomic_json(
            output / "request.json",
            {
                "run": request,
                "parent": checkpoint,
                "parent_metadata_sha256": metadata_sha256,
                "parent_weights_sha256": parent_weights,
                "dataset_manifest_sha256": manifest_sha256,
                "arm": arm,
                "updates": updates,
                "presentations": updates * 4,
                "optimizer": "fresh Adam, as in prior staged continuations",
                "probe_steps": list(range(probe_every, updates + 1, probe_every)),
                "include_train_probe": include_train_probe,
                "learning_rate": learning_rate,
                "select_best": select_best,
                "probe_examples": 32,
                "save_traces": True,
            },
        )
        artifacts.commit()
        summary["training"] = train_until_deadline(
            recipe,
            run.name,
            output,
            started + hours * 3600 - 150,
            0,
            initial_checkpoint=initial,
            probe_policy="recipe",
        )
        final = Path("checkpoints") / run.name / "final"
        metadata = healthy_final(final, updates)
        if file_sha256(parent / "training_metadata.json") != metadata_sha256:
            raise ValueError("Protected parent metadata changed")
        if checkpoint_metadata(parent)["files"]["model.safetensors"] != parent_weights:
            raise ValueError("Protected parent weights changed")
        selected = final.parent / "best" if select_best else final
        selected_step = checkpoint_metadata(selected)["progress"]["step"]
        healthy_final(selected, selected_step)
        immutable = final.parent / f"step-{selected_step}-immutable"
        if immutable.exists():
            raise FileExistsError("Never replace a protected selected checkpoint")
        copy_checkpoint(
            selected,
            immutable,
            {"protected_parent": checkpoint, "parent_metadata_sha256": metadata_sha256},
            sync_directory="/artifacts",
            modal_volume="taal-runs",
        )
        summary.update(
            complete=True,
            progress=metadata["progress"],
            checkpoint=str(immutable),
            metadata_sha256=file_sha256(immutable / "training_metadata.json"),
            parent_unchanged=True,
            selected_step=selected_step,
            final_checkpoint=str(final),
        )
        probes = final.parent / "probes"
        if probes.exists():
            shutil.copytree(probes, output / "probes", dirs_exist_ok=True)
        shutil.rmtree(output / "initial")
        return summary
    finally:
        finish(output, summary, started)


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=2,
    memory=32768,
    volumes=volumes,
    timeout=1800,
    retries=0,
    max_containers=3,
    single_use_containers=True,
)
def evaluate(
    request,
    checkpoint,
    metadata_sha256,
    dataset,
    manifest_sha256,
    arm,
    parent_metadata_sha256,
    parent_only=False,
    device="cuda",
    expected_steps=128,
):
    started = time.time()
    run, output = begin(request, "eval", 0.5)
    summary = {
        "complete": False,
        "arm": arm,
        "parent_only": parent_only,
        "reservation_usd": 1.5,
    }
    try:
        source = initial_checkpoint_source(checkpoint, metadata_sha256, run.name)
        healthy_final(source, expected_steps)
        tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
        rows = prepare_data(
            dataset,
            manifest_sha256,
            output / "dataset",
            tokenizer,
            arm,
            parent_metadata_sha256,
            include_audit=True,
        )
        cohorts = {"validation": rows["audit_val"], "train_probe": rows["train"][:32]}
        conditions = [("reads-on", "validation", 1.0, 16)]
        if not parent_only:
            conditions += [("reads-on", "train_probe", 1.0, 16)]
        atomic_json(output / "cohorts.json", cohorts)
        summary["audit"] = audit(
            source,
            cohorts,
            output / "evaluation",
            started + 1720,
            run.source_sha256,
            device,
            conditions,
            (),
        )
        summary["complete"] = summary["audit"]["complete"]
        summary["checkpoint"] = checkpoint
        return summary
    finally:
        finish(output, summary, started)


@app.function(
    image=image,
    cpu=0.125,
    memory=512,
    volumes=volumes,
    timeout=14400,
    retries=0,
    max_containers=3,
    single_use_containers=True,
)
def dependent_evaluate(
    request, training_call_id, dataset, manifest_sha256, arm, parent_digest
):
    run = CloudRun(**request)
    output = Path("/artifacts/output") / run.name
    output.mkdir(parents=True, exist_ok=True)
    receipt_path = output / "dependency.json"
    # A repeated coordinator must attach to its saved GPU call, never allocate twice.
    artifacts.reload()
    if receipt_path.exists():
        prior = json.loads(receipt_path.read_text())
        if prior.get("evaluation_call_id"):
            return modal.FunctionCall.from_id(prior["evaluation_call_id"]).get()
    if not executions.put(
        "staged-pressure:dependency:" + run.name,
        modal.current_function_call_id(),
        skip_if_exists=True,
    ):
        return {
            "complete": False,
            "reason": "Coordinator already owned; no duplicate GPU allocation",
        }
    receipt = {"complete": False, "training_call_id": training_call_id}
    try:
        result = modal.FunctionCall.from_id(training_call_id).get()
        if not result.get("complete"):
            raise ValueError("Training incomplete or unhealthy; evaluation blocked")
        call = evaluate.spawn(
            request,
            result["checkpoint"],
            result["metadata_sha256"],
            dataset,
            manifest_sha256,
            arm,
            parent_digest,
            expected_steps=result.get("selected_step", 128),
        )
        receipt["evaluation_call_id"] = call.object_id
        atomic_json(receipt_path, receipt)
        artifacts.commit()
        return call.get()
    except Exception as error:  # noqa: BLE001 - persist remote failure without launching another GPU
        receipt["reason"] = repr(error)
        atomic_json(receipt_path, receipt)
        artifacts.commit()
        return receipt
