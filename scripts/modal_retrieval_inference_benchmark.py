"""Bounded matched inference measurement, separate from accuracy evaluation."""

import gc
import json
import os
import time
from pathlib import Path

import modal
import torch
from transformers import AutoTokenizer

from architectures.taal.qwen.configuration import TaalQwen3Config
from evaluation.models import load_model
from evaluation.shared.backends import QwenBackend
from evaluation.shared.benchmarks import RulerBenchmark
from evaluation.storage import atomic_json, file_sha256
from scripts.cloud_training import CloudRun
from scripts.modal_batching_pilots import initial_checkpoint_source
from scripts.modal_training import (
    artifacts,
    executions,
    image,
    prepare_workspace,
    volumes,
)
from scripts.retrieval_inference_benchmark import (
    UtilizationSampler,
    measure,
    tensor_storage,
)
from scripts.retrieval_parallel_audit import load_baseline
from scripts.ruler_joint_noise_data import DESIGN as JOINT_DESIGN
from scripts.ruler_word_curriculum_data import DESIGN as CURRICULUM_DESIGN
from training.checkpoint_storage import checkpoint_metadata
from utils.precision import precision_context

app = modal.App(
    os.environ.get("FWM_MODAL_APP_NAME", "taal-retrieval-inference-benchmark"),
    include_source=False,
)


def panels(dataset, manifest_sha256, joint, joint_manifest_sha256, metadata_sha256):
    dataset, joint = Path(dataset), Path(joint)
    manifest = json.loads((dataset / "manifest.json").read_text())
    other = json.loads((joint / "manifest.json").read_text())
    if (
        file_sha256(dataset / "manifest.json") != manifest_sha256
        or manifest["design_version"] != CURRICULUM_DESIGN
        or manifest["condition"] != "noise-mixture"
        or file_sha256(joint / "manifest.json") != joint_manifest_sha256
        or other["design_version"] != JOINT_DESIGN
        or other["source_manifest_sha256"] != manifest_sha256
        or other["parent_metadata_sha256"] != metadata_sha256
        or file_sha256(dataset / "val.jsonl") != manifest["files"]["val"]["sha256"]
        or file_sha256(joint / "cohorts.json") != other["cohorts_sha256"]
    ):
        raise ValueError("Frozen development panel identity differs")
    short = [
        json.loads(line) for line in (dataset / "val.jsonl").read_text().splitlines()
    ]
    long = json.loads((joint / "cohorts.json").read_text())["ruler_noise512"]
    if len(short) != 128 or len(long) != 32:
        raise ValueError("Expected frozen128/32 development rows")
    selected = {
        "controlled160": [short[i] for i in (0, 1, 4, 5)],
        "noise512": [long[i] for i in (0, 1, 4, 5)],
    }
    return selected, manifest


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=2,
    memory=32768,
    volumes=volumes,
    timeout=600,
    retries=0,
    max_containers=1,
    single_use_containers=True,
)
def benchmark(
    request,
    checkpoint,
    metadata_sha256,
    dataset,
    manifest_sha256,
    joint,
    joint_manifest_sha256,
    gpu_usd_per_second=0.000608,
    all_in_proxy_usd_per_hour=3.0,
    device="cuda",
):
    allocation = CloudRun(**request)
    if allocation.hours != 0.25 or allocation.attempts != 1:
        raise ValueError("One bounded ten-minute benchmark")
    if not executions.put(
        "inference-benchmark:" + allocation.name,
        modal.current_function_call_id(),
        skip_if_exists=True,
    ):
        raise ValueError("Already attempted")
    started = time.time()
    output = Path("output") / allocation.name
    summary = {"complete": False, "modes": {}, "reservation_usd": 1}
    sampler = UtilizationSampler()
    try:
        prepare_workspace(allocation)
        output.mkdir(parents=True, exist_ok=True)
        source = initial_checkpoint_source(checkpoint, metadata_sha256, allocation.name)
        metadata = checkpoint_metadata(source)
        selected, manifest = panels(
            dataset, manifest_sha256, joint, joint_manifest_sha256, metadata_sha256
        )
        state = torch.load(
            source / "trainer_state.pt", map_location="cpu", weights_only=False
        )
        if (
            state["data"]["identity"]["manifest_sha256"] != manifest_sha256
            or metadata["progress"]["step"] != 128
        ):
            raise ValueError("Wrong trained mixture checkpoint")
        del state
        tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
        if (
            json.loads(tokenizer.backend_tokenizer.to_str())
            != manifest["tokenizer_backend"]
        ):
            raise ValueError("Tokenizer differs")
        continuation = tokenizer.encode(
            " The passage continues with another ordinary sentence about the room and the nearby table and the quiet garden.",
            add_special_tokens=False,
        )[:16]
        if len(continuation) != 16:
            raise ValueError("Need sixteen matched forced continuation tokens")
        summary["protocol"] = {
            "precision": "fp32",
            "batch_size": 1,
            "execution_block_size": 128,
            "repetitions": 3,
            "warmups_per_prompt": 1,
            "forced_token_ids": continuation,
            "primary_traces": False,
            "reserved_memory_scope": "Allocator-reserved includes warmup retention; not per-session memory.",
            "generation_max_new_tokens": 128,
            "scope": "B1 implementation timing on eight development prompts; forced decode is not free-generation accuracy or full-benchmark throughput.",
            "ttft": "Local synchronized prefill plus greedy first-token selection; excludes network, model loading and queue time.",
            "storage": "Actual resident tensor storage deduplicated by device/pointer; excludes Python overhead. KV and memory breakdowns are not summed when aliasing.",
            "utilization": "Device-wide1Hz nvidia-smi samples; not SM occupancy or attribution to this process. Sampling and finite-endpoint checks add overhead.",
            "pricing": {
                "gpu_usd_per_second": gpu_usd_per_second,
                "all_in_proxy_usd_per_hour": all_in_proxy_usd_per_hour,
                "source": "https://modal.com/pricing",
                "checked_date": "2026-12-02",
                "actual_invoice": False,
            },
        }
        if device != "cpu":
            prop = torch.cuda.get_device_properties(torch.device(device))
            summary["hardware"] = {
                "name": prop.name,
                "total_memory_bytes": prop.total_memory,
                "capability": [prop.major, prop.minor],
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
            }
            sampler.start()
        atomic_json(
            output / "request.json",
            {
                "request": request,
                "checkpoint": checkpoint,
                "metadata_sha256": metadata_sha256,
                "manifest_sha256": manifest_sha256,
                "joint_manifest_sha256": joint_manifest_sha256,
                "protocol": summary["protocol"],
            },
        )
        artifacts.commit()
        for mode in ("trained", "u_full", "u_sw128"):
            if time.time() > started + 540:
                break
            sampler.phase = mode + "/loading"
            if mode == "trained":
                config = TaalQwen3Config.from_pretrained(source, local_files_only=True)
                if (
                    config.execution_precision != "fp32"
                    or config.working_memory_size != 128
                    or config.memory_chunk_size != 8
                ):
                    raise ValueError("Expected FP32 C8 KV128")
                model = (
                    load_model(str(source), config, dtype=torch.float32)
                    .to(device)
                    .eval()
                )
                tok = tokenizer
                provenance = {
                    "checkpoint": str(source),
                    "tokenizer": str(source),
                    "checkpoint_sha256": metadata["files"]["model.safetensors"],
                    "precision": "fp32",
                }
            else:
                model, tok, provenance = load_baseline(
                    mode,
                    torch.device(device),
                    output / mode,
                    parity_row=selected["controlled160"][0],
                    precision="fp32",
                )
            if (
                json.loads(tok.backend_tokenizer.to_str())
                != manifest["tokenizer_backend"]
            ):
                raise ValueError("Baseline tokenizer differs")
            if any(
                p.dtype != torch.float32
                for p in model.parameters()
                if p.is_floating_point()
            ):
                raise ValueError("Non-FP32 model")
            records = []
            backend = QwenBackend(
                model,
                tok,
                provenance,
                {
                    "max_new_tokens": 128,
                    "do_sample": False,
                    "execution_block_size": 128,
                },
            )
            benchmark_task = RulerBenchmark("niah_single_1")
            for cohort, rows in selected.items():
                for row in rows:
                    if time.time() > started + 540:
                        break
                    example = benchmark_task.prepare(row, tok)
                    if list(example.prompt.token_ids) != row["prompt_input_ids"]:
                        raise ValueError("Matched prompt token IDs differ")
                    sampler.phase = mode + "/" + cohort + "/primary"
                    with precision_context(torch.device(device), "fp32") as policy:
                        measurements = measure(
                            model, row["prompt_input_ids"], continuation
                        )
                    summary["protocol"]["execution_precision_flags"] = policy
                    for timing in measurements:
                        matched_seconds = (
                            timing["ttft_seconds"] + timing["forced_decode_seconds"]
                        )
                        timing["gpu_only_cost_estimate_usd"] = (
                            matched_seconds * gpu_usd_per_second
                        )
                        timing["all_in_proxy_cost_usd"] = (
                            matched_seconds * all_in_proxy_usd_per_hour / 3600
                        )

                    sampler.phase = mode + "/" + cohort + "/generation"
                    with precision_context(torch.device(device), "fp32"):
                        prediction = backend.generate(
                            row["example_id"],
                            example.prompt,
                            output / mode / cohort,
                            42,
                            False,
                        )
                    record = {
                        "cohort": cohort,
                        "example_id": row["example_id"],
                        "gold": row["answer"],
                        "measurements": measurements,
                        "generation": {
                            "text": prediction.hypothesis,
                            "ids": prediction.generated_token_ids,
                            "seconds": prediction.seconds,
                            "stop": prediction.stop_reason,
                            "exact": prediction.hypothesis.strip() == row["answer"],
                            "contains": row["answer"] in prediction.hypothesis.lower(),
                        },
                    }
                    records.append(record)
                    summary["modes"][mode] = {
                        "model_parameter_storage": tensor_storage(
                            list(model.parameters())
                        ),
                        "records": records,
                    }
                    atomic_json(output / "summary.json", summary)
                    artifacts.commit()
                if time.time() > started + 540:
                    break
            # Same prompt and free-generation policy, separate from primary trace-free timings.
            if records and time.time() < started + 520:
                row = selected["controlled160"][0]
                sampler.phase = mode + "/trace-overhead"
                example = benchmark_task.prepare(row, tok)
                trace_start = time.perf_counter()
                with precision_context(torch.device(device), "fp32"):
                    traced = backend.generate(
                        row["example_id"],
                        example.prompt,
                        output / mode / "trace-overhead",
                        42,
                        True,
                    )
                summary["modes"][mode]["trace_overhead_sample"] = {
                    "seconds_with_export": time.perf_counter() - trace_start,
                    "generation_seconds": traced.seconds,
                    "generated_ids": traced.generated_token_ids,
                    "matched_untraced_ids": records[0]["generation"]["ids"]
                    == traced.generated_token_ids,
                    "untraced_generation_seconds": records[0]["generation"]["seconds"],
                    "samples": 1,
                }
            del backend, model
            gc.collect()
            if device != "cpu":
                torch.cuda.empty_cache()
        summary["complete"] = len(summary["modes"]) == 3 and all(
            len(v["records"]) == 8 for v in summary["modes"].values()
        )
        summary["source_preserved"] = checkpoint_metadata(source) == metadata
        return summary
    finally:
        if sampler.thread.is_alive():
            sampler.stop()
        summary["utilization_samples"] = sampler.samples
        summary["utilization_errors"] = sampler.errors
        summary["wall_seconds"] = time.time() - started
        summary["gpu_only_cost_estimate_usd"] = (
            summary["wall_seconds"] * gpu_usd_per_second if device != "cpu" else 0
        )
        summary["all_in_proxy_cost_usd"] = (
            summary["wall_seconds"] * all_in_proxy_usd_per_hour / 3600
            if device != "cpu"
            else 0
        )
        atomic_json(output / "summary.json", summary)
        artifacts.commit()
