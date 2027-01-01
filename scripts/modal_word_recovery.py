"""Matched bounded recovery from successful-word or numeric-adapted parents."""

import json
import os
from pathlib import Path
import shutil
import time

import modal
from transformers import AutoTokenizer

from evaluation.storage import atomic_json, file_sha256
from scripts.cloud_training import CloudRun
from scripts.modal_batching_pilots import (
    initial_checkpoint_source,
    train_until_deadline,
)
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
from training.checkpoint_storage import checkpoint_metadata
from scripts.ruler_word_recovery_data import DESIGN

app = modal.App(
    os.environ.get("FWM_MODAL_APP_NAME", "taal-word-recovery"), include_source=False
)


def prepare_data(source, manifest_sha256, destination, tokenizer):
    source = Path(source)
    if file_sha256(source / "manifest.json") != manifest_sha256:
        raise ValueError("Recovery manifest changed")
    manifest = json.loads((source / "manifest.json").read_text())
    if (
        manifest["design_version"] != DESIGN
        or manifest["config"]["kv_window"] != 128
        or manifest["tokenizer_backend"]
        != json.loads(tokenizer.backend_tokenizer.to_str())
        or manifest["special_tokens"] != tokenizer.special_tokens_map
    ):
        raise ValueError("Recovery design/tokenizer differs")
    cohorts = {}
    for split, n in [("train", 32), ("val", 128)]:
        path = source / (split + ".jsonl")
        if file_sha256(path) != manifest["files"][split]["sha256"]:
            raise ValueError("Split changed")
        rows = [json.loads(x) for x in path.read_text().splitlines()]
        if len(rows) != n:
            raise ValueError("Wrong recovery split size")
        for row in rows:
            ids = tokenizer.encode(row["prompt"], add_special_tokens=False)
            target = tokenizer.encode(" " + row["answer"], add_special_tokens=False) + [
                tokenizer.eos_token_id
            ]
            start, end = row["metadata"]["value_token_span"]
            query = row["metadata"]["query_start_token"]
            if (
                len(target) != 2
                or row["prompt_input_ids"] != ids
                or row["input_ids"] != ids + target
                or row["labels"] != [-100] * len(ids) + target
                or query - end != 160
                or end > query - 128
                or ids[start:end] != target[:1]
                or len(ids) + 128 > 512
            ):
                raise ValueError("Recovery token/eviction contract differs")
        for offset in range(0, n, 4):
            group = rows[offset : offset + 4]
            if (
                len({r["group_id"] for r in group}) != 1
                or len({r["answer"] for r in group}) != 4
            ):
                raise ValueError("B4 must contain complete counterbalanced family")
        cohorts[split] = rows
    if file_sha256(source / "regression.json") != manifest["regression_sha256"]:
        raise ValueError("Phrase controls changed")
    cohorts["regression"] = json.loads((source / "regression.json").read_text())
    if len(cohorts["regression"]) != 8:
        raise ValueError("Expected eight phrase regression controls")
    cohorts["reads_off"] = cohorts["val"][:32]
    cohorts["val_first64"] = cohorts["val"][:64]
    cohorts["val_second64"] = cohorts["val"][64:]
    destination.mkdir(parents=True)
    for name in ("manifest.json", "train.jsonl", "val.jsonl", "regression.json"):
        shutil.copyfile(source / name, destination / name)
    return cohorts, manifest


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=2,
    memory=32768,
    volumes=volumes,
    env={"WANDB_MODE": "offline"},
    secrets=[modal.Secret.from_name("taal-wandb")],
    timeout=7200,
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
    parent_condition,
    device="cuda",
):
    run = CloudRun(**request)
    if run.hours != 2 or run.attempts != 1:
        raise ValueError("One bounded two-hour recovery allocation")
    if not executions.put(
        "word-recovery:" + run.name,
        modal.current_function_call_id(),
        skip_if_exists=True,
    ):
        raise ValueError("Already attempted")
    started = time.time()
    output = Path("output") / run.name
    summary = {
        "complete": False,
        "automatic_extension": False,
        "reservation_usd": 6,
        "parent_condition": parent_condition,
    }
    try:
        prepare_workspace(run)
        parent = initial_checkpoint_source(checkpoint, metadata_sha256, run.name)
        tokenizer = AutoTokenizer.from_pretrained(parent, local_files_only=True)
        cohorts, manifest = prepare_data(
            dataset, manifest_sha256, output / "dataset", tokenizer
        )
        expected = manifest["parents"].get(parent_condition)
        if expected != {
            "step": checkpoint_metadata(parent)["progress"]["step"],
            "metadata_sha256": metadata_sha256,
        }:
            raise ValueError("Wrong matched recovery parent")
        atomic_json(output / "cohorts.json", cohorts)
        atomic_json(
            output / "request.json",
            dict(
                run=request,
                checkpoint=str(parent),
                metadata_sha256=metadata_sha256,
                dataset_manifest_sha256=manifest_sha256,
                parent_condition=parent_condition,
                updates=128,
                unique_train=32,
                presentations=512,
                passes=16,
                batch_policy="Complete four-answer family per B4 update",
                optimizer="fresh Adam",
                max_new_tokens=128,
                save_traces=True,
                planned_generations=200,
                audit_order=["val128", "reads-off32", "regression8", "train32"],
                training_cutoff_seconds=5400,
                audit_cutoff_seconds=7140,
                interpretation="Controlled familiar-component recovery; whole single-word answers and EOS location are new; not official RULER",
            ),
        )
        recipe, initial = initialize_arm(
            parent,
            output / "dataset",
            output,
            run.name,
            "inherited",
            128,
            32,
            512,
            2,
            128,
        )
        summary["initialization_seconds"] = time.time() - started
        atomic_json(output / "summary.json", summary)
        artifacts.commit()
        if time.time() >= started + 5400:
            summary["stop_reason"] = "Initialization exceeded training cutoff"
            return summary
        train_started = time.time()
        summary["training"] = train_until_deadline(
            recipe,
            run.name,
            output,
            started + 5400,
            0,
            initial_checkpoint=initial,
            probe_policy="recipe",
        )
        summary["training_wall_seconds"] = time.time() - train_started
        final = Path("checkpoints") / run.name / "final"
        metadata = checkpoint_metadata(final)
        progress = metadata["progress"]
        bad = any(
            progress[k]
            for k in (
                "skipped_updates",
                "nan_losses",
                "nan_gradients",
                "infinite_losses",
                "infinite_gradients",
            )
        )
        summary.update(
            progress=progress,
            checkpoint=str(final),
            checkpoint_sha256=metadata["files"]["model.safetensors"],
            new_nonfinite_or_skipped_updates=bad,
        )
        shutil.rmtree(output / "initial")
        atomic_json(output / "summary.json", summary)
        artifacts.commit()
        audit_started = time.time()
        summary["audit"] = audit(
            final,
            cohorts,
            output / f"audit-step{progress['step']}",
            started + 7140,
            run.source_sha256,
            device,
            [
                ("trained", "val_first64", 1.0, 128),
                ("trained", "val_second64", 1.0, 128),
                ("reads-off", "reads_off", 0.0, 128),
                ("trained", "regression", 1.0, 128),
                ("trained", "train", 1.0, 128),
            ],
            (),
        )
        summary["audit_wall_seconds"] = time.time() - audit_started
        summary["complete"] = (
            progress["step"] == 128 and summary["audit"]["complete"] and not bad
        )
        return summary
    finally:
        summary["wall_seconds"] = time.time() - started
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(output / "summary.json", summary)
        artifacts.commit()
        cache.commit()
