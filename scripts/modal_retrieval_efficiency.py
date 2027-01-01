"""Bounded learned-checkpoint batch/chunk timing; no scientific continuation."""

import copy
import json
import os
from pathlib import Path
import statistics
import time

import modal
import torch
from transformers import AutoTokenizer
import yaml

from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from architectures.taal.qwen.configuration import TaalQwen3Config
from evaluation.storage import atomic_json, file_sha256
from scripts.cloud_training import CloudRun
from scripts.modal_batching_pilots import initial_checkpoint_source
from scripts.modal_batching_smoke import measure_update, memory_fraction, set_checkpointing
from scripts.modal_large_batch_smoke import large_batch_rows
from scripts.modal_training import artifacts, cache, executions, image, prepare_workspace, volumes
from training.checkpoint_storage import checkpoint_metadata
from training.config import load_config
from training.optimization import build_optimizer
from training.train import configure_trainable_parameters
from utils.seed import seed_everything


CONDITIONS = ((16, 1), (32, 1), (16, 4), (16, 8))
GPU = os.environ.get("TAAL_EFFICIENCY_GPU", "A100-40GB")
if GPU not in ("A100-40GB", "L4"):
    raise ValueError("TAAL_EFFICIENCY_GPU supports only A100-40GB or L4")
HARD_SECONDS = 480 if GPU == "L4" else 600
DEFAULT_APP = "taal-c8-l4-efficiency" if GPU == "L4" else "taal-learned-retrieval-efficiency"
app = modal.App(os.environ.get("TAAL_EFFICIENCY_APP_NAME", DEFAULT_APP), include_source=False)


def efficiency_rows(rows, B):
    eligible = [row for row in rows if len(row["input_ids"]) <= 320]
    if len(eligible) < B:
        raise ValueError("Need B distinct training rows no longer than320tokens")
    return large_batch_rows(eligible, B)["mixed"]


def efficiency_recipe(metadata, checkpoint, B, chunk_size, output, prompt_weight=0.0):
    if (B, chunk_size) not in CONDITIONS or type(B) is not int or type(chunk_size) is not int:
        raise ValueError("Only registered batch/chunk conditions")
    if prompt_weight not in (0.0, 0.1) or (prompt_weight and (B, chunk_size) != (16, 1)):
        raise ValueError("Auxiliary prompt NTP fit uses B16/C1 and weight0.1 only")
    settings = copy.deepcopy(metadata["training_config"])
    settings["loss"].pop("objective", None)
    settings["data"]["batch_size"] = B
    settings["loss"]["reduction"] = "example_mean"
    settings["loss"]["eos_weight"] = 1.0
    if prompt_weight:
        settings["loss"]["prompt_weight"] = prompt_weight
    settings["model"]["memory_chunk_size"] = chunk_size
    settings["optimizer"]["lr"] = 0.0012 * (B / 16) ** 0.5
    settings["scheduler"]["final_lr"] = settings["optimizer"]["lr"]
    settings["training"].update(initialize_from_checkpoint=str(checkpoint), initial_taal_gate=None,
                                gradient_checkpointing=True, gradient_accumulation_steps=1)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "recipe.yaml"
    path.write_text(yaml.safe_dump(settings, sort_keys=False))
    config = load_config(path)
    if (config.model.execution_precision != "fp32" or config.model.working_memory_size != 128
            or not config.model.memory_pre_rmsnorm):
        raise ValueError("Efficiency comparison requires learned FP32/RMSNorm/KV128 parent")
    return config


def run_efficiency(model, rows, config, pad_token_id, output, deadline, persist=lambda: None, profile=False):
    output.mkdir(parents=True, exist_ok=True)
    B = config.data.batch_size
    selected = efficiency_rows(rows, B)
    summary = {"complete": False, "status": "running", "B": B,
               "chunk_size": config.model.memory_chunk_size, "prompt_weight": getattr(config.loss, "prompt_weight", 0.0),
               "measurements": [],
               "scope": "One warmup plus two timed retained-Adam updates. Chunking changes math; not convergence or parity evidence.",
               "profiler_requested": profile, "profile_complete": False}
    started = time.monotonic()

    def save():
        summary["wall_seconds"] = time.monotonic() - started
        atomic_json(output / "summary.json", summary)
        persist()

    try:
        if time.monotonic() >= deadline:
            raise TimeoutError("No-new-update deadline reached")
        set_checkpointing(model, True)
        optimizer = build_optimizer(model, config)
        for index in range(3):
            if time.monotonic() >= deadline:
                raise TimeoutError("No-new-update deadline reached")
            summary["active_update"] = index + 1
            save()
            update_started = time.perf_counter()
            measurement = measure_update(model, selected, config, pad_token_id, optimizer, capture=False)
            measurement["call_wall_seconds_including_safety_checks"] = time.perf_counter() - update_started
            measurement.pop("tensors")
            measurement["warmup"] = index == 0
            summary["measurements"].append(measurement)
            save()
        measured = summary["measurements"][1:]
        summary["median_training_seconds"] = statistics.median(m["timing"]["training_seconds"] for m in measured)
        summary["median_diagnostic_wall_seconds"] = statistics.median(m["timing"]["diagnostic_wall_seconds"] for m in measured)
        summary["median_call_wall_seconds_including_safety_checks"] = statistics.median(m["call_wall_seconds_including_safety_checks"] for m in measured)
        summary["examples_per_training_second"] = B / summary["median_training_seconds"]
        summary["examples_per_call_wall_second"] = B / summary["median_call_wall_seconds_including_safety_checks"]
        summary["nonpadding_tokens_per_training_second"] = measured[0]["useful_tokens"] / summary["median_training_seconds"]
        summary["padding_fraction"] = 1 - measured[0]["useful_tokens"] / measured[0]["processed_tokens"]
        summary["complete"] = True
        summary["status"] = "complete"
        # A fourth profiled update is separately labeled and excluded from timing medians.
        # Skip it unless enough of the original bounded allocation remains.
        needed = 2 * summary["median_diagnostic_wall_seconds"] + 60
        if profile and time.monotonic() + needed < deadline:
            activities = [torch.profiler.ProfilerActivity.CPU]
            if next(model.parameters()).device.type == "cuda":
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            with torch.profiler.profile(activities=activities, record_shapes=False, with_stack=False) as profiler:
                measurement = measure_update(model, selected, config, pad_token_id, optimizer, capture=False)
                measurement.pop("tensors")
            profiler.export_chrome_trace(str(output / "training-profiler.json"))
            (output / "profiler-table.txt").write_text(profiler.key_averages().table(sort_by="self_cpu_time_total", row_limit=40))
            summary.update(profile_complete=True, profiled_update=measurement)
        elif profile:
            summary["profile_skipped_reason"] = "insufficient_remaining_time"
    except torch.cuda.OutOfMemoryError as error:
        summary.update(complete=False, status="oom", error=str(error))
    except TimeoutError as error:
        summary.update(complete=False, status="deadline", error=str(error))
    except Exception as error:
        summary.update(complete=False, status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        save()
    return summary


def check_cached_chunk_execution(model, row):
    """Check the learned GPU weights on identical short tokens before timing updates."""
    ids = torch.tensor([row["input_ids"][:48]], device=next(model.parameters()).device)
    model.eval()
    with torch.no_grad():
        full = model(ids, use_cache=False).logits
        state, pieces = None, []
        # An odd first prefix deliberately leaves a pending chunk for decoding.
        for start, end in [(0, 17)] + [(i, i + 1) for i in range(17, ids.shape[1])]:
            result = model(ids[:, start:end], state=state, use_cache=True)
            state = result.state
            pieces.append(result.logits)
        cached = torch.cat(pieces, dim=1)
        difference = (full - cached).abs()
        metrics = {"tokens": ids.shape[1], "max_abs_logit_difference": difference.max().item(),
                   "mean_abs_logit_difference": difference.mean().item(),
                   "top1_disagreements": (full.argmax(-1) != cached.argmax(-1)).sum().item()}
        torch.testing.assert_close(full, cached, atol=2e-3, rtol=2e-3)
    model.train()
    return metrics


@app.function(image=image, gpu=GPU, cpu=2, memory=32768, volumes=volumes,
              env={"TAAL_EFFICIENCY_GPU": GPU},
              timeout=HARD_SECONDS, retries=0, single_use_containers=True, max_containers=1 if GPU == "L4" else 4)
def probe(request, checkpoint, metadata_sha256, B=16, chunk_size=1, profile=False, prompt_weight=0.0):
    if (type(B) is not int or type(chunk_size) is not int
            or (B, chunk_size) not in CONDITIONS or (profile and (B, chunk_size) != (16, 1))):
        raise ValueError("Registered conditions only; profiler reserved for B16/C1")
    if GPU == "L4" and (B != 16 or chunk_size != 8 or profile or prompt_weight != 0.0):
        raise ValueError("L4 acceptance is restricted to B16/C8 without profiling or auxiliary loss")
    run = CloudRun(**request)
    started = time.time()
    key = f"retrieval-efficiency:{run.name}"
    if not executions.put(key, {"call_id": modal.current_function_call_id(), "started_unix": started}, skip_if_exists=True):
        raise ValueError("Efficiency run already attempted; no duplicate spending")
    prepare_workspace(run)
    output = Path("output") / run.name
    output.mkdir(parents=True, exist_ok=True)
    try:
        parent = initial_checkpoint_source(checkpoint, metadata_sha256, run.name)
        metadata = checkpoint_metadata(parent)
        config = efficiency_recipe(metadata, parent, B, chunk_size, output, prompt_weight)
        saved = TaalQwen3Config.from_pretrained(parent, local_files_only=True)
        original_chunk_size = saved.memory_chunk_size
        saved.memory_chunk_size = chunk_size
        seed_everything(42)
        device = torch.device("cuda", 0)
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(memory_fraction(total), device)
        model, loading = TaalQwen3ForCausalLM.from_pretrained(parent, config=saved, dtype=torch.float32,
            attn_implementation="sdpa", local_files_only=True, output_loading_info=True)
        if any(loading.get(name) for name in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError(f"Incomplete learned checkpoint load: {loading}")
        model.to(device)
        configure_trainable_parameters(model, config.training.trainable_parameters)
        model.train()
        tokenizer = AutoTokenizer.from_pretrained(parent, local_files_only=True)
        rows = [json.loads(line) for line in Path("data/varied_retrieval/train.jsonl").read_text().splitlines()]
        atomic_json(output / "request.json", {"run": request, "checkpoint": str(parent),
            "parent_metadata_sha256": metadata_sha256, "parent_chunk_size": original_chunk_size,
            "B": B, "chunk_size": chunk_size, "profile": profile, "prompt_weight": prompt_weight, "recipe": config.to_dict(),
            "gpu": torch.cuda.get_device_name(device), "requested_gpu": GPU, "torch": torch.__version__,
            "hard_seconds": HARD_SECONDS, "max_sequence_tokens": 320,
            "checkpoint_scope": "Parent immutable. Probe updates discarded; not a scientific checkpoint or continuation."})
        artifacts.commit()
        parity = check_cached_chunk_execution(model, rows[0])
        atomic_json(output / "cached-chunk-parity.json", parity)
        artifacts.commit()
        deadline = time.monotonic() + max(0, HARD_SECONDS - 90 - (time.time() - started))
        pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        result = run_efficiency(model, rows, config, pad_token_id,
                                output, deadline, artifacts.commit, profile)
        result["parent_metadata_unchanged"] = file_sha256(parent / "training_metadata.json") == metadata_sha256
        result["function_elapsed_seconds"] = time.time() - started
        atomic_json(output / "summary.json", result)
        return result
    except Exception as error:
        atomic_json(output / "failure.json", {"error": f"{type(error).__name__}: {error}",
                                              "function_elapsed_seconds": time.time() - started})
        raise
    finally:
        artifacts.commit()
        cache.commit()
