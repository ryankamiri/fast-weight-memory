"""Bounded matched reads-off and untouched-host controls for word transfer."""

from pathlib import Path
import re
import time

import modal
import torch
from transformers import AutoTokenizer

from architectures.taal.qwen.configuration import TaalQwen3Config
from evaluation.models import load_model
from evaluation.storage import atomic_json, ensure_manifest, read_results
from scripts.cloud_training import CloudRun
from scripts.modal_batching_pilots import initial_checkpoint_source, TimedAudit
from scripts.modal_training import (
    artifacts,
    cache,
    executions,
    image,
    prepare_workspace,
    volumes,
)
from scripts.modal_word_counterbalanced import stage_dataset, fact_following
from scripts.retrieval_parallel_audit import load_baseline
from scripts.varied_retrieval import generation
from training.checkpoint_storage import checkpoint_metadata

app = modal.App("taal-word-transfer-controls", include_source=False)


def control_scores(rows, predictions):
    result = fact_following(rows, predictions)
    result["boundary_contained"] = sum(
        bool(
            re.search(
                r"(?<!\w)" + re.escape(row["answer"]) + r"(?!\w)",
                predictions[row["example_id"]]["hypothesis"],
                re.IGNORECASE,
            )
        )
        for row in rows
    )
    result["containment_definition"] = (
        "Complete expected value bounded by nonword characters; diagnostic, not exact success."
    )
    return result


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=2,
    memory=32768,
    volumes=volumes,
    timeout=900,
    retries=0,
    single_use_containers=True,
    max_containers=1,
)
def evaluate(
    request, checkpoint, metadata_sha256, dataset, manifest_sha256, device="cuda"
):
    run = CloudRun(**request)
    if run.hours != 0.25 or run.attempts != 1:
        raise ValueError("One15-minute control audit; no automatic retry")
    if not executions.put(
        f"word-transfer-controls:{run.name}",
        modal.current_function_call_id(),
        skip_if_exists=True,
    ):
        raise ValueError("Already attempted")
    started = time.time()
    prepare_workspace(run)
    parent = initial_checkpoint_source(checkpoint, metadata_sha256, run.name)
    metadata = checkpoint_metadata(parent)
    if metadata["progress"]["step"] != 896:
        raise ValueError("Expected final step896 immutable checkpoint")
    config = TaalQwen3Config.from_pretrained(parent, local_files_only=True)
    if config.memory_chunk_size != 8 or config.execution_precision != "fp32":
        raise ValueError("Expected C8 FP32 learned checkpoint")
    output = Path("output") / run.name
    output.mkdir(parents=True, exist_ok=True)
    cohorts = stage_dataset(
        dataset, output / "dataset", manifest_sha256, "counterbalanced"
    )
    cohorts = {name: cohorts[name] for name in ("held_combinations", "val")}
    allocation = TimedAudit(started + 840)
    summary = {
        "complete": False,
        "conditions": {},
        "planned_questions": 192,
        "automatic_extension": False,
    }
    ensure_manifest(
        output / "request.json",
        {
            "run": request,
            "checkpoint": str(parent),
            "metadata_sha256": metadata_sha256,
            "weights_sha256": metadata["files"]["model.safetensors"],
            "dataset_manifest_sha256": manifest_sha256,
            "cohort_ids": {k: [r["example_id"] for r in v] for k, v in cohorts.items()},
            "conditions": ["reads-off", "sliding-window", "full-attention"],
            "max_new_tokens": 32,
            "save_traces": True,
            "read_intervention": "Scale0 for entire episode, including prefix; not final-query-only",
            "timing": "Whole evaluation wall + per-cohort generation/export and capture timings",
            "batching": "Trained-off global equal-length B4 approximate FP32; bare backends serial fallback. Reads-on reference remains serial.",
        },
    )
    artifacts.commit()
    try:
        for mode in ("reads-off", "sliding-window", "full-attention"):
            if allocation.stopped():
                break
            if mode == "reads-off":
                model = (
                    load_model(str(parent), config, dtype=torch.float32)
                    .to(device)
                    .eval()
                )
                tokenizer = AutoTokenizer.from_pretrained(parent, local_files_only=True)
                provenance = {
                    "checkpoint": str(parent),
                    "tokenizer": str(parent),
                    "checkpoint_sha256": metadata["files"]["model.safetensors"],
                    "metadata_sha256": metadata_sha256,
                    "source_sha256": run.source_sha256,
                    "precision": "fp32",
                    "chunk_size": 8,
                }
            else:
                model, tokenizer, provenance = load_baseline(
                    "u_sw128" if mode == "sliding-window" else "u_full",
                    torch.device(device),
                    output / mode / "baseline",
                    next(iter(cohorts.values()))[0],
                    "fp32",
                )
                if model.config.teacher_window_size < 512 and mode == "full-attention":
                    raise ValueError(
                        "Full baseline must contain every prompt and32generated tokens"
                    )
            try:
                for name, rows in cohorts.items():
                    destination = output / mode / name
                    finished = generation(
                        model,
                        tokenizer,
                        provenance,
                        rows,
                        destination,
                        allocation,
                        read_scale=0.0 if mode == "reads-off" else 1.0,
                        dataset_manifest=output / "dataset" / "manifest.json",
                        max_new_tokens=32,
                        generation_batch_size=4,
                    )
                    predictions = read_results(
                        destination / "predictions.jsonl", "example_id"
                    )
                    entry = {
                        "complete": finished,
                        "planned": 32,
                        "completed": len(predictions),
                    }
                    if finished:
                        entry["scores"] = control_scores(rows, predictions)
                    summary["conditions"][f"{mode}/{name}"] = entry
                    atomic_json(output / "summary.json", summary)
                    artifacts.commit()
                    if not finished:
                        break
            finally:
                del model
                if torch.device(device).type == "cuda":
                    torch.cuda.empty_cache()
            if allocation.stopped():
                break
        summary["complete"] = len(summary["conditions"]) == 6 and all(
            x["complete"] for x in summary["conditions"].values()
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
