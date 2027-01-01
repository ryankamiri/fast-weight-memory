"""Bounded A100-40GB fit checks for physical B4/B8/B16/B32, without parity claims."""

from dataclasses import asdict
import json
from pathlib import Path
import time

import modal
import torch
from tokenizers import Tokenizer

from evaluation.storage import atomic_json, file_sha256
from scripts.cloud_training import CloudRun, source_fingerprint
from scripts.modal_batching_smoke import measure_update, memory_fraction, set_checkpointing
from scripts.modal_training import ROOT, artifacts, cache, executions, image, prepare_workspace, volumes
from training.config import load_config
from training.optimization import build_optimizer
from training.train import configure_trainable_parameters, initialize_taal_gates, load_model
from utils.seed import seed_everything


BATCH_SIZES = (4, 8, 16, 32)
HARD_SECONDS = 15 * 60
START_WORK_SECONDS = 12 * 60
app = modal.App("taal-large-batch-finite-update-and-fit", include_source=False)


def large_batch_rows(rows, B):
    if type(B) is not int or B not in BATCH_SIZES:
        raise ValueError("Large-batch smoke accepts physical B4, B8, B16 or B32")
    if len(rows) < B or len({row["example_id"] for row in rows}) != len(rows):
        raise ValueError("Need at least B distinct real training examples")
    ordered = sorted(rows, key=lambda row: (len(row["input_ids"]), row["example_id"]))
    # The mixed case covers the entire observed length range, including the
    # shortest and longest lane. Its padded tails must also remain finite.
    mixed = [ordered[index * (len(ordered) - 1) // (B - 1)] for index in range(B)]
    return {"longest": ordered[-B:], "mixed": mixed}


def run_large_batch_smoke(model, rows, config, pad_token_id, B, output, deadline,
                          persist=lambda: None, source_sha256=None):
    selected = large_batch_rows(rows, B)
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "complete": False, "status": "running", "B": B,
        "fit_passed": False, "accepted_batch_sizes": [],
        "source_sha256": source_sha256, "recipe": config.to_dict(),
        "evidence_kind": "fit_and_finite_updates_only", "strict_parity_tested": False,
        "parity": "Not measured here; this smoke does not establish B-to-B1 numerical equivalence.",
        "required_updates": 2, "completed_required_updates": 0,
        "mixed_length_status": "pending", "measurements": [],
        "timing_scope": "wall_seconds covers the update checks; outer function timing includes setup and model loading",
        "scope": "FP32 fresh-session training with whole-layer checkpointing and per-example mean loss. Padded final state is checked for finiteness and discarded.",
    }
    started = time.monotonic()

    def save():
        summary["wall_seconds"] = time.monotonic() - started
        atomic_json(output / "summary.json", summary)
        persist()

    def measure(name, batch_rows, optimizer):
        if time.monotonic() >= deadline:
            raise TimeoutError("No-new-case deadline reached")
        summary["active_case"] = name
        save()
        measurement = measure_update(model, batch_rows, config, pad_token_id, optimizer,
                                     independent=False, capture=False)
        measurement.pop("tensors")
        summary["measurements"].append({"case": name, **measurement})
        save()
        print(json.dumps({"kind": "large_batch_smoke", "case": name, **measurement}), flush=True)

    try:
        set_checkpointing(model, True)
        optimizer = build_optimizer(model, config)
        for step in (1, 2):
            measure(f"B{B}-longest-retained-Adam-step-{step}", selected["longest"], optimizer)
            summary["completed_required_updates"] = step
            save()
        if time.monotonic() < deadline:
            summary["mixed_length_status"] = "running"
            measure(f"B{B}-mixed-retained-Adam-step-3", selected["mixed"], optimizer)
            summary["mixed_length_status"] = "passed"
        else:
            summary["mixed_length_status"] = "skipped_start_work_deadline"
        summary.update(complete=True, status="complete", fit_passed=True,
                       accepted_batch_sizes=[B], active_case=None)
    except torch.cuda.OutOfMemoryError as error:
        summary.update(status="oom", error=f"{type(error).__name__}: {error}")
    except TimeoutError as error:
        summary.update(status="deadline", error=str(error))
    except Exception as error:
        summary.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        save()
    return summary


@app.function(image=image, gpu="A100-40GB", cpu=2, memory=32768, volumes=volumes,
              timeout=HARD_SECONDS, retries=0, single_use_containers=True)
def smoke(request, B):
    if type(B) is not int or B not in BATCH_SIZES:
        raise ValueError("Large-batch smoke accepts physical B4, B8, B16 or B32")
    run = CloudRun(**request)
    call_id = modal.current_function_call_id()
    key = f"large-batch-smoke:{run.name}"
    executions.put(key, {"call_id": call_id, "started_unix": time.time(),
                         "source_sha256": run.source_sha256, "B": B}, skip_if_exists=True)
    owner = executions[key]
    if owner["call_id"] != call_id or owner["source_sha256"] != run.source_sha256 or owner["B"] != B:
        raise ValueError("This smoke name already belongs to a different call or setup")
    remaining = owner["started_unix"] + START_WORK_SECONDS - time.time()
    deadline = time.monotonic() + max(remaining, 0)
    prepare_workspace(run)
    output = Path("output") / run.name
    output.mkdir(parents=True, exist_ok=True)
    initial = {"complete": False, "status": "initializing", "B": B,
               "fit_passed": False, "accepted_batch_sizes": [],
               "evidence_kind": "fit_and_finite_updates_only", "strict_parity_tested": False,
               "source_sha256": run.source_sha256}
    atomic_json(output / "summary.json", initial)
    artifacts.commit()
    try:
        if time.monotonic() >= deadline:
            raise TimeoutError("Original smoke start-work budget expired before model initialization")
        config = load_config("training/configs/taal/varied_retrieval_answer_only.yaml")
        config.data.batch_size = B
        config.loss.reduction = "example_mean"
        config.training.gradient_checkpointing = True
        device = torch.device("cuda", 0)
        total = torch.cuda.get_device_properties(device).total_memory
        fraction = memory_fraction(total)
        torch.cuda.set_per_process_memory_fraction(fraction, device)
        atomic_json(output / "request.json", {
            "request": request, "B": B, "call_id": call_id,
            "started_unix": owner["started_unix"], "requested_gpu": "A100-40GB",
            "actual_gpu": torch.cuda.get_device_name(device), "actual_gpu_gib": total / 2**30,
            "allocator_cap_gib": total * fraction / 2**30,
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "hard_seconds": HARD_SECONDS, "start_work_seconds": START_WORK_SECONDS,
            "strict_parity_tested": False, "recipe": config.to_dict(),
        })
        artifacts.commit()
        seed_everything(42)
        model = load_model(config).to(device)
        initialize_taal_gates(model, config.training.initial_taal_gate)
        configure_trainable_parameters(model, config.training.trainable_parameters)
        model.train()
        rows = [json.loads(line) for line in Path("data/varied_retrieval/train.jsonl").read_text().splitlines()]
        manifest = json.loads(Path("data/varied_retrieval/manifest.json").read_text())
        tokenizer = Tokenizer.from_str(json.dumps(manifest["tokenizer_backend"]))
        padding_token = manifest["special_tokens"].get("pad_token") or manifest["special_tokens"]["eos_token"]
        pad_id = tokenizer.token_to_id(padding_token)
        if pad_id is None:
            raise ValueError("Dataset padding token is absent from its saved tokenizer")
        startup_seconds = time.time() - owner["started_unix"]
        result = run_large_batch_smoke(model, rows, config, pad_id, B, output, deadline,
                                      artifacts.commit, run.source_sha256)
        result["startup_wall_seconds"] = startup_seconds
        result["function_elapsed_wall_seconds"] = time.time() - owner["started_unix"]
        atomic_json(output / "summary.json", result)
        return result
    except Exception as error:
        saved = json.loads((output / "summary.json").read_text())
        status = "failed"
        if isinstance(error, TimeoutError):
            status = "deadline"
        elif isinstance(error, torch.cuda.OutOfMemoryError):
            status = "oom"
        saved.update(complete=False, fit_passed=False, accepted_batch_sizes=[],
                     status=status, function_elapsed_wall_seconds=time.time() - owner["started_unix"],
                     error=f"{type(error).__name__}: {error}")
        atomic_json(output / "summary.json", saved)
        raise
    finally:
        artifacts.commit()
        cache.commit()


@app.local_entrypoint()
def main(batch_size: int = 8, run_name: str = "", launch: bool = False):
    if type(batch_size) is not int or batch_size not in BATCH_SIZES:
        raise ValueError("Large-batch smoke accepts physical B4, B8, B16 or B32")
    run_name = run_name or f"varied-physical-b{batch_size}-finite-fit-smoke-20261201"
    run = CloudRun(run_name, file_sha256(ROOT / "data/varied_retrieval/manifest.json"),
                   source_fingerprint(ROOT), "varied-answer-only", HARD_SECONDS / 3600, 1)
    print(json.dumps({"run": asdict(run), "physical_B": batch_size,
                      "maximum_gpu_hours": HARD_SECONDS / 3600,
                      "start_work_seconds": START_WORK_SECONDS, "allocator_cap_gib": 38,
                      "strict_parity_tested": False, "evidence_kind": "fit_and_finite_updates_only",
                      "required_updates": 2, "optional_mixed_length_update": True,
                      "automatic_continuation": False}, indent=2), flush=True)
    if launch:
        call = smoke.spawn(asdict(run), batch_size)
        print(f"LARGE_BATCH_SMOKE_CALL {call.object_id}", flush=True)
        print(json.dumps(call.get(), indent=2), flush=True)
