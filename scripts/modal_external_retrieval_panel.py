"""Small official retrieval transfer panel with matched untouched Qwen controls."""

import json
from pathlib import Path
import shutil
import time

import modal
import torch
from transformers import AutoTokenizer

from architectures.taal.qwen.configuration import TaalQwen3Config
from evaluation.models import load_model
from evaluation.shared.backends import QwenBackend
from evaluation.shared.benchmarks import make_benchmark
from evaluation.shared.runner import run as evaluate_examples
from evaluation.storage import atomic_json, ensure_manifest, file_sha256, read_results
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
from scripts.retrieval_parallel_audit import load_baseline
from training.checkpoint_storage import checkpoint_metadata
from utils.precision import precision_context

app = modal.App("taal-external-retrieval-panel", include_source=False)


def stage_panel(source, destination, manifest_sha256, ruler_only=False):
    source, destination = Path(source), Path(destination)
    if file_sha256(source / "manifest.json") != manifest_sha256:
        raise ValueError("Panel manifest hash differs")
    manifest = json.loads((source / "manifest.json").read_text())
    if manifest.get("schema") != "external-retrieval-panel-v1":
        raise ValueError("Expected external panel")
    panels = {}
    expected = [
        ("ruler", "niah_single_1", 128),
        ("babilong", "qa1", 64),
    ]
    if ruler_only:
        expected = expected[:1]
        if manifest.get("ruler_max_seq_length") != 1024 or manifest.get("ruler_seed") == 42:
            raise ValueError("Short screen requires independent-seed1K data")
    if set(manifest["panels"]) != {x[0] for x in expected}:
        raise ValueError("Unexpected panel selection")
    for name, task, budget in expected:
        path = source / f"{name}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if len(rows) != 16 or manifest["files"][name] != {
            "rows": 16,
            "sha256": file_sha256(path),
        }:
            raise ValueError("Panel rows/hash differ")
        entry = manifest["panels"][name]
        if entry["task"] != task or entry["max_new_tokens"] != budget:
            raise ValueError("Official panel protocol changed")
        panels[name] = rows
    destination.mkdir(parents=True)
    for name in ["manifest.json"] + [name + ".jsonl" for name in panels]:
        shutil.copy2(source / name, destination / name)
    return panels, manifest


def evaluate_panel(request, checkpoint, metadata_sha256, dataset, manifest_sha256, device="cuda", ruler_only=False):
    allocation_run = CloudRun(**request)
    hours = 1 / 3 if ruler_only else 0.75
    if allocation_run.hours != hours or allocation_run.attempts != 1:
        raise ValueError("Allocation duration differs; no retries")
    if not executions.put(
        f"external-panel:{allocation_run.name}",
        modal.current_function_call_id(),
        skip_if_exists=True,
    ):
        raise ValueError("Already attempted")
    started = time.time()
    output = Path("output") / allocation_run.name
    summary = {
        "complete": False,
        "conditions": {},
        "planned_generations": 48 if ruler_only else 96,
        "automatic_extension": False,
    }
    try:
        prepare_workspace(allocation_run)
        parent = initial_checkpoint_source(
            checkpoint, metadata_sha256, allocation_run.name
        )
        metadata = checkpoint_metadata(parent)
        config = TaalQwen3Config.from_pretrained(parent, local_files_only=True)
        if (
            config.execution_precision != "fp32"
            or config.memory_chunk_size != 8
            or config.working_memory_size != 128
        ):
            raise ValueError("Expected learned C8 FP32 KV128 checkpoint")
        output.mkdir(parents=True, exist_ok=True)
        panels, manifest = stage_panel(dataset, output / "dataset", manifest_sha256, ruler_only)
        if ruler_only and metadata["progress"]["step"] != 1920:
            raise ValueError("Short screen requires stronger immutable step1920")
        tokenizer = AutoTokenizer.from_pretrained(parent, local_files_only=True)
        benchmarks = {
            name: make_benchmark(
                {"name": name, "task": manifest["panels"][name]["task"]}
            )
            for name in panels
        }
        examples = {
            name: [benchmarks[name].prepare(row, tokenizer) for row in rows]
            for name, rows in panels.items()
        }
        maximum = max(
            len(e.prompt.token_ids) + manifest["panels"][name]["max_new_tokens"]
            for name, items in examples.items()
            for e in items
        )
        if ruler_only:
            from scripts.external_retrieval_panel_data import evidence_distance
            checked = [evidence_distance(row, tokenizer, "ruler") for row in panels["ruler"]]
            if checked != manifest["panels"]["ruler"]["evidence"]:
                raise ValueError("Recorded evidence spans differ from checkpoint tokenizer")
        if maximum > (1024 if ruler_only else 4096):
            raise ValueError(
                "Panel exceeds full-attention4096 baseline; do not truncate"
            )
        ensure_manifest(
            output / "request.json",
            {
                "run": request,
                "checkpoint": str(parent),
                "metadata_sha256": metadata_sha256,
                "weights_sha256": metadata["files"]["model.safetensors"],
                "parent_step": metadata["progress"]["step"],
                "panel_manifest_sha256": manifest_sha256,
                "max_prompt_plus_generation": maximum,
                "save_traces": True,
                "hard_seconds": 1200 if ruler_only else 2700,
                "reservation_usd": 1.25 if ruler_only else None,
                "conditions": ["full-attention", "sliding-window", "trained"],
                "precision": "fp32",
                "scope": "16rows/task exploratory external transfer, not complete benchmark. Official prompts/values unchanged.",
                "generation_batch_size": 4,
                "approximate_fp32_batched_trace_scalars": True,
            },
        )
        allocation = TimedAudit(started + (1140 if ruler_only else 2640))
        for mode in ("full-attention", "sliding-window", "trained"):
            if allocation.stopped():
                break
            if mode == "trained":
                model = (
                    load_model(str(parent), config, dtype=torch.float32)
                    .to(device)
                    .eval()
                )
                active_tokenizer = tokenizer
                provenance = {
                    "checkpoint": str(parent),
                    "tokenizer": str(parent),
                    "checkpoint_sha256": metadata["files"]["model.safetensors"],
                    "metadata_sha256": metadata_sha256,
                    "source_sha256": allocation_run.source_sha256,
                    "precision": "fp32",
                }
            else:
                model, active_tokenizer, provenance = load_baseline(
                    "u_full" if mode == "full-attention" else "u_sw128",
                    torch.device(device),
                    output / mode / "baseline",
                    {"prompt_input_ids": list(examples["ruler"][0].prompt.token_ids)},
                    "fp32",
                )
            if mode == "full-attention" and model.config.teacher_window_size < maximum:
                raise ValueError("Full baseline would evict panel context")
            if mode == "sliding-window" and (
                model.config.teacher_window_size != 128
                or model.config.student_window_size != 128
            ):
                raise ValueError("Sliding baseline must use KV128")
            try:
                for name, rows in panels.items():
                    repeated = [
                        benchmarks[name].prepare(row, active_tokenizer) for row in rows
                    ]
                    if [e.prompt.token_ids for e in repeated] != [
                        e.prompt.token_ids for e in examples[name]
                    ]:
                        raise ValueError("Baseline tokenizer changed matched prompts")
                    budget = manifest["panels"][name]["max_new_tokens"]
                    backend = QwenBackend(
                        model,
                        active_tokenizer,
                        provenance=provenance,
                        generation={"max_new_tokens": budget, "do_sample": False},
                        retain_task_prefix=False,
                    )
                    backend.validate([e.prompt for e in repeated], save_traces=True)
                    destination = output / mode / name
                    with precision_context(torch.device(device), "fp32"):
                        atomic_json(destination / "execution-precision.json", {
                            "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
                            "cudnn_tf32": torch.backends.cudnn.allow_tf32,
                            "matmul_precision": torch.get_float32_matmul_precision(),
                        })
                        result = evaluate_examples(
                            backend,
                            benchmarks[name],
                            repeated,
                            destination,
                            dataset_identity={
                                "sha256": manifest["files"][name]["sha256"],
                                "revision": manifest["panels"][name]["revision"],
                                "split": "validation" if name == "ruler" else "test",
                            },
                            seed=42,
                            save_traces=True,
                            should_stop=allocation.stopped,
                            generation_batch_size=4,
                        )
                    predictions = read_results(
                        destination / "predictions.jsonl", "example_id"
                    )
                    summary["conditions"][f"{mode}/{name}"] = {
                        "complete": result is not None,
                        "completed": len(predictions),
                        "planned": 16,
                        "scores": result,
                    }
                    evidence = manifest["panels"][name].get("evidence")
                    if evidence is not None:
                        strata = {}
                        for beyond in (False, True):
                            selected = [e for e, info in zip(repeated, evidence)
                                        if info["beyond_kv128"] is beyond and e.example_id in predictions]
                            metric = "official_match" if name == "ruler" else "official_accuracy"
                            strata["beyond_kv128" if beyond else "inside_kv128"] = {
                                "total": len(selected), "correct": sum(benchmarks[name].score(e, predictions[e.example_id]["hypothesis"])[metric] for e in selected)}
                        summary["conditions"][f"{mode}/{name}"]["evidence_strata"] = strata
                    atomic_json(output / "summary.json", summary)
                    artifacts.commit()
                    if result is None:
                        break
            finally:
                del model
                if torch.device(device).type == "cuda":
                    torch.cuda.empty_cache()
            if allocation.stopped():
                break
        summary["complete"] = len(summary["conditions"]) == (3 if ruler_only else 6) and all(
            x["complete"] for x in summary["conditions"].values()
        )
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


@app.function(image=image, gpu="A100-40GB", cpu=2, memory=32768, volumes=volumes,
              timeout=2700, retries=0, single_use_containers=True, max_containers=1)
def evaluate(request, checkpoint, metadata_sha256, dataset, manifest_sha256, device="cuda"):
    return evaluate_panel(request, checkpoint, metadata_sha256, dataset, manifest_sha256, device)


@app.function(image=image, gpu="A100-40GB", cpu=2, memory=32768, volumes=volumes,
              timeout=1200, retries=0, single_use_containers=True, max_containers=1)
def evaluate_ruler_short(request, checkpoint, metadata_sha256, dataset, manifest_sha256, device="cuda"):
    return evaluate_panel(request, checkpoint, metadata_sha256, dataset, manifest_sha256, device, True)
