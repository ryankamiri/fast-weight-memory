"""Matched distance and filler curricula from the recovered word checkpoint."""

import json
import os
import shutil
import time
from pathlib import Path

import modal
import torch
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
from scripts.ruler_prefix_curriculum_data import DESIGN as PREFIX_DESIGN
from scripts.ruler_word_curriculum_data import DESIGN, GAPS
from training.checkpoint_storage import checkpoint_metadata

app = modal.App(
    os.environ.get("FWM_MODAL_APP_NAME", "taal-word-curriculum"), include_source=False
)


def prepare_data(source, manifest_sha256, destination, tokenizer):
    source = Path(source)
    if file_sha256(source / "manifest.json") != manifest_sha256:
        raise ValueError("Recovery manifest changed")
    manifest = json.loads((source / "manifest.json").read_text())
    prefix = manifest["design_version"] == PREFIX_DESIGN
    staged_prefix = manifest.get("condition") in (
        "small-prefix-mixture",
        "large-prefix-mixture",
    )
    if staged_prefix and (
        not prefix
        or manifest.get("pretraining_parent_probe") is not True
        or manifest.get("prefixes")
        not in (
            ([0, 128, 256, 384],)
            if manifest["condition"] == "large-prefix-mixture"
            else ([0, 32, 64, 96], [0, 64, 128, 192])
        )
    ):
        raise ValueError("Small-prefix parent probe/prefix protocol differs")
    if (
        staged_prefix
        and manifest["prefixes"] == [0, 64, 128, 192]
        and (
            manifest.get("stage_purpose") != "medium-after-small"
            or not manifest.get("parent_training_manifest_sha256")
        )
    ):
        raise ValueError("Medium prefix stage requires its small-stage parent identity")
    if manifest.get("condition") == "large-prefix-mixture" and (
        manifest.get("stage_purpose") != "large-after-medium"
        or not manifest.get("parent_training_manifest_sha256")
    ):
        raise ValueError("Large prefix stage requires its medium-stage parent identity")
    if manifest.get("pretraining_parent_probe", False) and not staged_prefix:
        raise ValueError("Parent probe requires explicit small-prefix protocol")
    if (
        manifest["design_version"] not in (DESIGN, PREFIX_DESIGN)
        or manifest["config"]["kv_window"] != 128
        or manifest["tokenizer_backend"]
        != json.loads(tokenizer.backend_tokenizer.to_str())
        or manifest["special_tokens"] != tokenizer.special_tokens_map
    ):
        raise ValueError("Recovery design/tokenizer differs")
    cohorts = {}
    for split, n in [("train", 128), ("val", 32 if prefix else 128)]:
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
                or query - end
                not in (
                    GAPS if split == "train" else ((160, 512) if prefix else (160,))
                )
                or end > query - 128
                or ids[start:end] != target[:1]
                or len(ids) + 128 > (1152 if prefix else 1024)
            ):
                raise ValueError("Recovery token/eviction contract differs")
        for offset in range(0, n, 4):
            group = rows[offset : offset + 4]
            if (
                len({r["group_id"] for r in group}) != 1
                or len({r["answer"] for r in group}) != 4
                or len({len(r["input_ids"]) for r in group}) != 1
            ):
                raise ValueError("B4 must contain complete counterbalanced family")
        cohorts[split] = rows
    if file_sha256(source / "cohorts.json") != manifest["cohorts_sha256"]:
        raise ValueError("Transfer controls changed")
    panels = json.loads((source / "cohorts.json").read_text())
    expected_panels = (
        {
            "controlled512",
            "ruler_noise160",
            "late_fact_0",
            "late_fact_1",
            "early_noise512",
            "base128",
        }
        if prefix
        else {"controlled512", "ruler_noise160"}
    )
    if staged_prefix:
        expected_panels |= {"late3841608", "late3845128"}
    if set(panels) != expected_panels or any(
        len(rows)
        != (
            128
            if name == "base128"
            else 8
            if name in ("late3841608", "late3845128")
            else 32
        )
        for name, rows in panels.items()
    ):
        raise ValueError("Expected two 32-row transfer panels")
    if prefix:
        if manifest["condition"] not in (
            "prefix-diversity",
            "continuation-control",
            "small-prefix-mixture",
            "large-prefix-mixture",
        ):
            raise ValueError("Unknown prefix continuation condition")
        if file_sha256(source / "probes.json") != manifest["probes_sha256"]:
            raise ValueError("Prefix probes changed")
    cohorts.update(panels)
    if prefix:
        cohorts["base32"] = cohorts["base128"][:32]
    cohorts["val_first64"] = cohorts["val"][:64]
    cohorts["val_second64"] = cohorts["val"][64:]
    destination.mkdir(parents=True)
    for name in ("manifest.json", "train.jsonl", "val.jsonl", "cohorts.json"):
        shutil.copyfile(source / name, destination / name)
    if prefix:
        shutil.copyfile(source / "probes.json", destination / "probes.json")
    return cohorts, manifest


def prefix_probe_summary(directory, rows):
    """Score actual saved generations without conflating NLL and retrieval."""
    summaries = {}
    expected = {row["example_id"]: row for row in rows}
    for step in (64, 128):
        path = directory / "probes" / f"step-{step}" / "val" / "predictions.jsonl"
        records = (
            [json.loads(line) for line in path.read_text().splitlines()]
            if path.exists()
            else []
        )
        if len({r["example_id"] for r in records}) != len(records):
            raise ValueError("Duplicate validation predictions")
        panels = {}
        for panel in sorted({r["metadata"]["probe_panel"] for r in rows}):
            selected = [
                r
                for r in records
                if expected[r["example_id"]]["metadata"]["probe_panel"] == panel
            ]
            families = {}
            exact = nongreen = nongreen_n = 0
            for record in selected:
                row = expected[record["example_id"]]
                correct = (
                    " ".join(record["hypothesis"].casefold().split())
                    == row["answer"].casefold()
                )
                exact += correct
                nongreen_n += row["answer"] != "green"
                nongreen += correct and row["answer"] != "green"
                families.setdefault(row["group_id"], []).append(correct)
            panels[panel] = {
                "completed": len(selected),
                "planned": 8,
                "exact": exact,
                "nongreen_exact": nongreen,
                "nongreen_completed": nongreen_n,
                "complete_four_answer_families": sum(
                    len(v) == 4 and all(v) for v in families.values()
                ),
                "planned_families": 2,
            }
        summaries[str(step)] = {"complete": len(records) == len(rows), "panels": panels}
    return summaries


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
    condition,
    device="cuda",
):
    run = CloudRun(**request)
    if run.hours != 2 or run.attempts != 1:
        raise ValueError("One bounded two-hour recovery allocation")
    if not executions.put(
        "word-curriculum:" + run.name,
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
        "condition": condition,
    }
    try:
        prepare_workspace(run)
        parent = initial_checkpoint_source(checkpoint, metadata_sha256, run.name)
        tokenizer = AutoTokenizer.from_pretrained(parent, local_files_only=True)
        cohorts, manifest = prepare_data(
            dataset, manifest_sha256, output / "dataset", tokenizer
        )
        if (
            manifest["parent_metadata_sha256"] != metadata_sha256
            or manifest["condition"] != condition
            or checkpoint_metadata(parent)["progress"]["step"] != 128
        ):
            raise ValueError("Wrong immutable recovery parent or curriculum")
        prefix = manifest["design_version"] == PREFIX_DESIGN
        staged_prefix = condition in ("small-prefix-mixture", "large-prefix-mixture")
        if prefix:
            state = torch.load(
                parent / "trainer_state.pt", map_location="cpu", weights_only=False
            )
            if state["data"]["identity"]["manifest_sha256"] != manifest.get(
                "parent_training_manifest_sha256", manifest["source_manifest_sha256"]
            ):
                raise ValueError("Prefix continuation parent dataset differs")
            del state
        conditions = (
            [
                ("trained", "base32", 1.0, 128),
                ("trained", "ruler_noise160", 1.0, 128),
            ]
            if prefix
            else [
                ("trained", "controlled512", 1.0, 128),
                ("trained", "ruler_noise160", 1.0, 128),
                ("trained", "val_first64", 1.0, 128),
                ("trained", "val_second64", 1.0, 128),
                ("reads-off", "controlled512", 0.0, 128),
                ("reads-off", "ruler_noise160", 0.0, 128),
            ]
        )
        if staged_prefix:
            conditions.extend(
                [
                    ("trained", "late3841608", 1.0, 128),
                    ("trained", "late3845128", 1.0, 128),
                ]
            )
        atomic_json(output / "cohorts.json", cohorts)
        atomic_json(
            output / "request.json",
            {
                "run": request,
                "checkpoint": str(parent),
                "metadata_sha256": metadata_sha256,
                "dataset_manifest_sha256": manifest_sha256,
                "condition": condition,
                "updates": 128,
                "unique_train": 128,
                "presentations": 512,
                "passes": 4,
                "batch_policy": "Complete four-answer family per B4 update",
                "optimizer": "fresh Adam",
                "max_new_tokens": 128,
                "save_traces": True,
                "planned_generations": sum(
                    len(cohorts[name]) for _, name, _, _ in conditions
                ),
                "pretraining_parent_probe_generations": 32 if staged_prefix else 0,
                "audit_order": [f"{mode}/{name}" for mode, name, _, _ in conditions],
                "probe_families": 8 if prefix else 2,
                "sequence_budget": 1152 if prefix else 1024,
                "native128_audit": "separate dependent evaluation" if prefix else None,
                "training_cutoff_seconds": 5400,
                "audit_cutoff_seconds": 7140,
                "interpretation": "Matched distance curriculum; familiar values and four training keys; fixed development panels, not official RULER",
            },
        )
        if staged_prefix:
            baseline_started = time.time()
            summary["parent_probe"] = audit(
                parent,
                cohorts,
                output / "parent-probe",
                min(started + 900, started + 5400),
                run.source_sha256,
                device,
                [("parent", "val", 1.0, 128)],
                (),
            )
            summary["parent_probe_wall_seconds"] = time.time() - baseline_started
            atomic_json(output / "summary.json", summary)
            artifacts.commit()
            if not summary["parent_probe"]["complete"]:
                summary["stop_reason"] = "Parent probe incomplete; no training started"
                return summary
        recipe, initial = initialize_arm(
            parent,
            output / "dataset",
            output,
            run.name,
            "inherited",
            128,
            128,
            1152 if prefix else 1024,
            8 if prefix else 2,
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
        if prefix:
            summary["generated_validation_probes"] = prefix_probe_summary(
                final.parent, cohorts["val"]
            )
            atomic_json(
                output / "prefix-probe-summary.json",
                summary["generated_validation_probes"],
            )
            probe_directory = final.parent / "probes"
            if probe_directory.exists():
                shutil.copytree(probe_directory, output / "probes")
            artifacts.commit()
        audit_started = time.time()
        summary["audit"] = audit(
            final,
            cohorts,
            output / f"audit-step{progress['step']}",
            started + 7140,
            run.source_sha256,
            device,
            conditions,
            (),
        )
        summary["audit_wall_seconds"] = time.time() - audit_started
        core = tuple(
            f"{mode}/{name}" for mode, name, _, _ in conditions if mode == "trained"
        )
        summary["core_evaluation_complete"] = all(
            summary["audit"]["conditions"].get(name, {}).get("complete", False)
            and summary["audit"]["conditions"][name]["completed"]
            == summary["audit"]["conditions"][name]["planned"]
            for name in core
        )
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
