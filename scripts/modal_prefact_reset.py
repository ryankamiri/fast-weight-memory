"""Bounded pre-fact state reset with unchanged attention KV and parity controls."""

import json
import time
from pathlib import Path

import modal
import torch
from transformers import AutoTokenizer

from architectures.taal.qwen.configuration import TaalQwen3Config
from evaluation.models import load_model
from evaluation.shared.backends import QwenBackend
from evaluation.shared.benchmarks import RulerBenchmark
from evaluation.shared.runner import run
from evaluation.storage import atomic_json, file_sha256, read_results
from scripts.cloud_training import CloudRun
from scripts.modal_batching_pilots import initial_checkpoint_source
from scripts.modal_training import (
    artifacts,
    executions,
    image,
    prepare_workspace,
    volumes,
)
from scripts.prefact_reset_data import DESIGN
from scripts.prefact_state_reset import prefact_intervention
from training.checkpoint_storage import checkpoint_metadata
from utils.precision import precision_context

app = modal.App("taal-prefact-state-reset", include_source=False)


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=2,
    memory=32768,
    volumes=volumes,
    timeout=900,
    retries=0,
    max_containers=3,
    single_use_containers=True,
)
def evaluate(
    request, checkpoint, metadata_sha256, dataset, manifest_sha256, shard, device="cuda"
):
    allocation = CloudRun(**request)
    if (
        allocation.hours != 0.25
        or allocation.attempts != 1
        or shard
        not in (
            "late-normal",
            "late-reset",
            "early",
            "late-clear",
            "early-clear",
            "late-kv-only",
            "early-kv-only",
        )
    ):
        raise ValueError("Expected one bounded reset shard")
    if not executions.put(
        "prefact-reset:" + allocation.name,
        modal.current_function_call_id(),
        skip_if_exists=True,
    ):
        raise ValueError("Already attempted")
    started = time.time()
    output = Path("output") / allocation.name
    summary = {"complete": False, "conditions": {}, "training_updates": 0}
    try:
        prepare_workspace(allocation)
        source = initial_checkpoint_source(checkpoint, metadata_sha256, allocation.name)
        before = checkpoint_metadata(source)
        config = TaalQwen3Config.from_pretrained(source, local_files_only=True)
        if (
            config.execution_precision != "fp32"
            or config.memory_chunk_size != 8
            or config.working_memory_size != 128
            or config.max_persistent_kv_tokens
        ):
            raise ValueError("Expected FP32 C8 KV128 no pinned KV")
        progress = before["progress"]
        if progress["step"] != 128 or any(
            progress[k]
            for k in (
                "skipped_updates",
                "nan_losses",
                "nan_gradients",
                "infinite_losses",
                "infinite_gradients",
            )
        ):
            raise ValueError("Unhealthy or wrong source step")
        data = Path(dataset)
        manifest = json.loads((data / "manifest.json").read_text())
        if (
            file_sha256(data / "manifest.json") != manifest_sha256
            or manifest["parent_metadata_sha256"] != metadata_sha256
        ):
            raise ValueError("Frozen manifest or parent changed")
        if manifest["design_version"] != DESIGN or manifest["boundaries"] != {
            "late": 408,
            "early": 24,
        }:
            raise ValueError("Wrong reset protocol")
        if file_sha256(data / "cohorts.json") != manifest["cohorts_sha256"]:
            raise ValueError("Frozen cohorts changed")
        if file_sha256(data / "expected.json") != manifest["expected_sha256"]:
            raise ValueError("Saved normal references changed")
        cohorts = json.loads((data / "cohorts.json").read_text())
        references = json.loads((data / "expected.json").read_text())
        state = torch.load(
            source / "trainer_state.pt", map_location="cpu", weights_only=False
        )
        if (
            state["data"]["identity"]["manifest_sha256"]
            != manifest["source_manifest_sha256"]
        ):
            raise ValueError("Wrong training data ancestry")
        del state
        tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
        if (
            json.loads(tokenizer.backend_tokenizer.to_str())
            != manifest["tokenizer_backend"]
        ):
            raise ValueError("Tokenizer changed")
        clear_kv = shard in (
            "late-clear",
            "early-clear",
            "late-kv-only",
            "early-kv-only",
        )
        conditions = (
            [("late", False)]
            if shard == "late-kv-only"
            else [("early", False)]
            if shard == "early-kv-only"
            else [("early", True)]
            if shard == "early-clear"
            else [("late", True)]
            if shard == "late-clear"
            else [("early", False), ("early", True)]
            if shard == "early"
            else [("late", shard == "late-reset")]
        )
        for name, reset in conditions:
            rows = cohorts[name]
            if len(rows) != (32 if name == "late" else 8) or len(
                {r["example_id"] for r in rows}
            ) != len(rows):
                raise ValueError("Wrong condition coverage")
            for row in rows:
                if (
                    tokenizer.encode(row["prompt"], add_special_tokens=False)
                    != row["prompt_input_ids"]
                ):
                    raise ValueError("Prompt changed")
        model = load_model(str(source), config, dtype=torch.float32).to(device).eval()
        provenance = {
            "checkpoint": str(source),
            "tokenizer": str(source),
            "precision": "fp32",
            "checkpoint_sha256": before["files"]["model.safetensors"],
            "source_sha256": allocation.source_sha256,
        }
        benchmark = RulerBenchmark("niah_single_1")
        backend = QwenBackend(
            model,
            tokenizer,
            provenance,
            {"max_new_tokens": 128, "do_sample": False, "execution_block_size": 128},
        )
        atomic_json(
            output / "request.json",
            {
                "request": request,
                "shard": shard,
                "manifest_sha256": manifest_sha256,
                "metadata_sha256": metadata_sha256,
                "checkpoint": checkpoint,
                "save_traces": True,
                "max_new_tokens": 128,
            },
        )
        artifacts.commit()
        for name, reset in conditions:
            if time.time() > started + 780:
                break
            label = name + (
                "-kv-only"
                if clear_kv and not reset
                else "-clear"
                if clear_kv
                else "-reset"
                if reset
                else "-normal"
            )
            dest = output / label
            events = []
            boundary = manifest["boundaries"][name]

            def publish(dest=dest, label=label, name=name, events=events):
                count = (
                    len(read_results(dest / "predictions.jsonl", "example_id"))
                    if (dest / "predictions.jsonl").exists()
                    else 0
                )
                atomic_json(
                    output / "progress.json",
                    {
                        "condition": label,
                        "completed": count,
                        "planned": len(cohorts[name]),
                    },
                )
                atomic_json(output / (label + "-events.json"), events)
                artifacts.commit()
                return time.time() > started + 780

            with (
                precision_context(torch.device(device), "fp32"),
                prefact_intervention(model, boundary, reset, events, clear_kv),
            ):
                scores = run(
                    backend,
                    benchmark,
                    [benchmark.prepare(r, tokenizer) for r in cohorts[name]],
                    dest,
                    {
                        "manifest_sha256": manifest_sha256,
                        "condition": label,
                        "boundary": boundary,
                        "reset": reset,
                        "clear_kv": clear_kv,
                    },
                    seed=42,
                    save_traces=True,
                    generation_batch_size=4,
                    should_stop=publish,
                )
            predictions = read_results(dest / "predictions.jsonl", "example_id")
            parity = None
            if not reset and not clear_kv:
                parity = all(
                    p["generated_token_ids"]
                    == references[name][key]["generated_token_ids"]
                    and p["stop_reason"] == references[name][key]["stop_reason"]
                    for key, p in predictions.items()
                )
                if not parity:
                    atomic_json(output / (label + "-events.json"), events)
                    raise ValueError("Normal split-path token/stop parity failed")
            if sum(e["batch_size"] for e in events) != len(predictions):
                raise ValueError("Missing intervention coverage")
            atomic_json(output / (label + "-events.json"), events)
            summary["conditions"][label] = {
                "completed": len(predictions),
                "planned": len(cohorts[name]),
                "scores": scores,
                "normal_parity": parity,
                "event_batches": len(events),
                "boundary": boundary,
            }
            artifacts.commit()
        summary["source_preserved"] = checkpoint_metadata(source) == before
        summary["complete"] = (
            summary["source_preserved"]
            and len(summary["conditions"]) == len(conditions)
            and all(
                v["completed"] == v["planned"] and v["scores"] is not None
                for v in summary["conditions"].values()
            )
        )
        return summary
    finally:
        summary["wall_seconds"] = time.time() - started
        atomic_json(output / "summary.json", summary)
        artifacts.commit()
