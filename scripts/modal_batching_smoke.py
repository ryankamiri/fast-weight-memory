"""Bounded true-minibatch fit, gradient parity and timing on actual FP32 Qwen."""

from dataclasses import asdict
import gc
import json
import math
from pathlib import Path
import time

import modal
import torch
from tokenizers import Tokenizer

from data.dataloader import CausalLMCollator
from evaluation.storage import atomic_json, file_sha256
from scripts.cloud_training import CloudRun, source_fingerprint
from scripts.modal_memory_benchmark import compare_updates
from scripts.modal_qwen_compile_benchmark import restore_trainable, snapshot_trainable
from scripts.modal_qwen_sequence_benchmark import update_error_summary
from scripts.modal_training import ROOT, artifacts, cache, image, prepare_workspace, volumes
from training.config import load_config
from training.engine import forward_batch, move_batch
from training.optimization import build_optimizer, clip_training_gradients
from training.train import configure_trainable_parameters, initialize_taal_gates, load_model
from utils.precision import precision_context
from utils.seed import seed_everything


app = modal.App("taal-true-minibatch-fit-and-parity", include_source=False)
HARD_SECONDS = 25 * 60
START_WORK_SECONDS = 20 * 60
MAX_SMOKE_CALLS = 2
MEMORY_CAP_GIB = 38
TOLERANCE = {"atol": 2e-6, "rtol": 2e-4, "update_limit": 0.002}


def memory_fraction(total_bytes):
    if total_bytes <= 0:
        raise ValueError("GPU memory must be positive")
    return min(MEMORY_CAP_GIB * 2**30 / total_bytes, 1.0)


def smoke_rows(rows):
    if len(rows) < 4:
        raise ValueError("Batching smoke needs at least four real examples")
    ordered = sorted(rows, key=lambda row: len(row["input_ids"]))
    middle = len(ordered) // 2
    return {"parity": [ordered[0], ordered[-1]],
            "median": [ordered[middle]],
            "mixed_four": [ordered[0], ordered[middle], ordered[-2], ordered[-1]],
            "longest_four": ordered[-4:]}


def set_checkpointing(model, enabled):
    if enabled:
        model.gradient_checkpointing_enable({"use_reentrant": False})
    else:
        model.gradient_checkpointing_disable()


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure_update(model, rows, config, pad_token_id, optimizer, independent=False, capture=True):
    """One outer Adam update; independent rows accumulate the mean B1 loss."""
    device = next(model.parameters()).device
    collator = CausalLMCollator(pad_token_id)
    groups = [[row] for row in rows] if independent else [rows]
    before = snapshot_trainable(model)
    model.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    captured = {}
    loss_value = 0.0
    forward_seconds = backward_seconds = 0.0
    longest = max(len(row["input_ids"]) for row in rows)
    row_offset = 0
    started = time.perf_counter()
    for group in groups:
        hidden = {}

        def record_hidden(module, arguments, result):
            hidden["values"] = result.detach()

        batch = move_batch(collator(group), device)
        handle = model.model.norm.register_forward_hook(record_hidden)
        synchronize(device)
        forward_started = time.perf_counter()
        try:
            with precision_context(device, "fp32"):
                output = forward_batch(model, batch, config.loss)
                loss = output.loss / len(groups)
            synchronize(device)
        finally:
            handle.remove()
        forward_seconds += time.perf_counter() - forward_started
        if not bool(torch.isfinite(loss)) or not bool(torch.isfinite(hidden["values"]).all()):
            raise ValueError("Non-finite loss or hidden values, including padded positions")
        loss_value += float(loss.detach())
        with torch.no_grad():
            for lane, row in enumerate(group):
                identity = row_offset + lane
                length = len(row["input_ids"])
                real_hidden = hidden["values"][lane, :length]
                if capture:
                    captured[f"real_hidden/{identity}"] = real_hidden.cpu().clone()
                    mask = batch["labels"][lane, 1:length] != -100
                    captured[f"answer_logits/{identity}"] = model.lm_head(real_hidden[:-1][mask]).cpu().clone()
            for layer_index, state in output.state.memory_states.items():
                values = {f"{kind}/{name}": tensor for kind in ("weights", "momentum")
                          for name, tensor in getattr(state, kind).items()}
                for name in ("query_conv_history", "key_conv_history", "value_conv_history"):
                    tensor = getattr(state, name)
                    if tensor is not None:
                        values[name] = tensor
                for name, tensor in values.items():
                    if not bool(torch.isfinite(tensor).all()):
                        raise ValueError(f"Non-finite terminal memory, including padded lanes: {layer_index}/{name}")
                    if capture:
                        for lane, row in enumerate(group):
                            # Padded rows intentionally have later forget/conv transitions.
                            # Only an unpadded lane's terminal state is comparable to B1.
                            if len(row["input_ids"]) == longest:
                                captured[f"memory/{row_offset + lane}/{layer_index}/{name}"] = tensor[lane].cpu().clone()
        del hidden
        backward_started = time.perf_counter()
        with precision_context(device, "fp32"):
            loss.backward()
        synchronize(device)
        backward_seconds += time.perf_counter() - backward_started
        del output, loss, batch
        row_offset += len(group)
    captured["loss"] = torch.tensor(loss_value, dtype=torch.float64)
    nonzero = 0
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        if not parameter.requires_grad:
            raise ValueError(f"Frozen Qwen parameter received a gradient: {name}")
        if not bool(torch.isfinite(parameter.grad).all()):
            raise ValueError(f"Non-finite raw outer gradient: {name}")
        nonzero += int(bool(parameter.grad.count_nonzero()))
        if capture:
            captured[f"parameter_gradients/{name}"] = parameter.grad.detach().cpu().clone()
    if not nonzero:
        raise ValueError("All trainable gradients are zero")
    synchronize(device)
    optimizer_started = time.perf_counter()
    clipping = clip_training_gradients(model, config)
    if not math.isfinite(clipping.total_norm):
        raise ValueError("Non-finite outer gradient norm")
    optimizer.step()
    synchronize(device)
    optimizer_seconds = time.perf_counter() - optimizer_started
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            if not bool(torch.isfinite(parameter).all()):
                raise ValueError(f"Adam produced a non-finite parameter: {name}")
            if capture:
                after = parameter.detach().cpu().clone()
                captured[f"parameter_update/{name}"] = after - before[name]
            for field, tensor in optimizer.state[parameter].items():
                if isinstance(tensor, torch.Tensor):
                    if not bool(torch.isfinite(tensor).all()):
                        raise ValueError(f"Adam state is non-finite: {name}/{field}")
                    if capture:
                        captured[f"optimizer/{name}/{field}"] = tensor.detach().cpu().clone()
    training_seconds = forward_seconds + backward_seconds + optimizer_seconds
    useful = sum(len(row["input_ids"]) for row in rows)
    processed = sum(max(len(row["input_ids"]) for row in group) * len(group) for group in groups)
    return {"tensors": captured, "loss": loss_value, "outer_norm_before_clip": clipping.total_norm,
            "nonzero_gradient_tensors": nonzero, "independent_B1": independent,
            "B": 1 if independent else len(rows), "examples": len(rows),
            "example_ids": [row["example_id"] for row in rows],
            "lengths": [len(row["input_ids"]) for row in rows],
            "useful_tokens": useful, "processed_tokens": processed,
            "timing": {"forward_seconds": forward_seconds, "backward_seconds": backward_seconds,
                       "optimizer_seconds": optimizer_seconds, "training_seconds": training_seconds,
                       "diagnostic_wall_seconds": time.perf_counter() - started,
                       "examples_per_second": len(rows) / training_seconds,
                       "useful_tokens_per_second": useful / training_seconds,
                       "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None,
                       "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30 if device.type == "cuda" else None}}


def run_smoke(model, rows, config, pad_token_id, output, deadline, persist=lambda: None, source_sha256=None):
    selected = smoke_rows(rows)
    initial = snapshot_trainable(model)
    summary = {"complete": False, "status": "running", "measurements": [], "comparison": None,
               "source_sha256": source_sha256, "parity_passed": False, "accepted_batch_sizes": [],
               "tolerance": TOLERANCE, "recipe": config.to_dict(),
               "scope": "Fresh-example teacher-forced training; terminal padded state is discarded. No compiler or scientific checkpoint mutation."}

    def save():
        atomic_json(output / "summary.json", summary)
        persist()

    def measure(name, batch_rows, optimizer, independent=False, capture=False):
        if time.monotonic() >= deadline:
            raise TimeoutError("Internal start-work deadline reached; preserve partial results")
        summary["active_case"] = name
        save()
        measured = measure_update(model, batch_rows, config, pad_token_id, optimizer, independent, capture)
        tensors = measured.pop("tensors")
        summary["measurements"].append({"case": name, **measured})
        save()
        print(json.dumps({"kind": "batching_smoke", "case": name, **measured}), flush=True)
        return tensors

    output.mkdir(parents=True, exist_ok=True)
    try:
        set_checkpointing(model, True)
        optimizer = build_optimizer(model, config)
        expected = measure("independent-B1-padded-pair-reference", selected["parity"], optimizer, True, True)
        del optimizer
        restore_trainable(model, initial)
        optimizer = build_optimizer(model, config)
        actual = measure("true-B2-padded-pair", selected["parity"], optimizer, capture=True)
        summary["comparison"] = compare_updates(expected, actual, **TOLERANCE)
        summary["comparison"]["whole_trainable_update"] = update_error_summary(expected, actual)
        torch.save({"independent_B1": expected, "true_B2": actual}, output / "parity-tensors.pt")
        del expected, actual, optimizer
        save()
        checkpoint_reference = None
        for checkpointed in (False, True):
            restore_trainable(model, initial)
            set_checkpointing(model, checkpointed)
            optimizer = build_optimizer(model, config)
            tensors = measure(f"B1-median-checkpointed-{checkpointed}", selected["median"], optimizer, capture=True)
            if checkpoint_reference is None:
                checkpoint_reference = tensors
            else:
                summary["checkpoint_comparison"] = compare_updates(checkpoint_reference, tensors, **TOLERANCE)
                save()
            del optimizer
        del checkpoint_reference, tensors
        restore_trainable(model, initial)
        set_checkpointing(model, True)
        optimizer = build_optimizer(model, config)
        for step, name in enumerate(("mixed_four", "longest_four"), 1):
            measure(f"B4-retained-Adam-step-{step}-{name}", selected[name], optimizer)
        del optimizer
        passed = summary["comparison"]["passed"] and summary["checkpoint_comparison"]["passed"]
        summary.update(complete=True, status="complete", parity_passed=passed,
                       accepted_batch_sizes=[1, 2, 4] if passed else [1])
    except torch.cuda.OutOfMemoryError as error:
        summary.update(status="oom", error=str(error))
    except TimeoutError as error:
        summary.update(status="deadline", error=str(error))
    except Exception as error:
        summary.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        restore_trainable(model, initial)
        set_checkpointing(model, True)
        gc.collect()
        save()
    return summary


@app.function(image=image, gpu="A100-40GB", cpu=2, memory=32768, volumes=volumes,
              timeout=HARD_SECONDS, retries=0, single_use_containers=True)
def smoke(request, slot: int = 1):
    if type(slot) is not int or not 1 <= slot <= MAX_SMOKE_CALLS:
        raise ValueError("Only smoke slots 1 and 2 are allowed")
    budget = modal.Dict.from_name("taal-batching-smoke-budget-20261130", create_if_missing=True)
    if not budget.put(str(slot), request, skip_if_exists=True):
        raise ValueError(f"Smoke slot {slot} was already used; no automatic retry")
    started = time.monotonic()
    run = CloudRun(**request)
    prepare_workspace(run)
    output = Path("output") / run.name
    output.mkdir(parents=True, exist_ok=True)
    config = load_config("training/configs/taal/varied_retrieval_answer_only.yaml")
    config.training.gradient_checkpointing = True
    config.loss.reduction = "example_mean"
    device = torch.device("cuda", 0)
    total = torch.cuda.get_device_properties(device).total_memory
    fraction = memory_fraction(total)
    torch.cuda.set_per_process_memory_fraction(fraction, device)
    provenance = {"request": request, "slot": slot, "requested_gpu": "A100-40GB",
                  "actual_gpu": torch.cuda.get_device_name(device), "actual_gpu_gib": total / 2**30,
                  "allocator_cap_gib": total * fraction / 2**30,
                  "torch": torch.__version__, "cuda": torch.version.cuda,
                  "hard_seconds": HARD_SECONDS, "start_work_seconds": START_WORK_SECONDS,
                  "maximum_campaign_smoke_calls": MAX_SMOKE_CALLS}
    atomic_json(output / "request.json", provenance)
    atomic_json(output / "summary.json", {"complete": False, "status": "initializing",
                                          "source_sha256": run.source_sha256, "parity_passed": False,
                                          "accepted_batch_sizes": []})
    artifacts.commit()
    try:
        seed_everything(config.training.seed)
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
        return run_smoke(model, rows, config, pad_id, output, started + START_WORK_SECONDS,
                         artifacts.commit, run.source_sha256)
    except Exception as error:
        summary = json.loads((output / "summary.json").read_text())
        summary.update(complete=False, status="failed", error=f"{type(error).__name__}: {error}")
        atomic_json(output / "summary.json", summary)
        raise
    finally:
        artifacts.commit()
        cache.commit()


@app.local_entrypoint()
def main(slot: int = 1, launch: bool = False):
    if type(slot) is not int or not 1 <= slot <= MAX_SMOKE_CALLS:
        raise ValueError("Only smoke slots 1 and 2 are allowed")
    run = CloudRun(f"varied-true-batch-fit-parity-smoke-{slot}-20261130",
                   file_sha256(ROOT / "data/varied_retrieval/manifest.json"), source_fingerprint(ROOT),
                   "varied-answer-only", HARD_SECONDS / 3600, 1)
    if not launch:
        print(json.dumps({"request": asdict(run), "slot": slot, "gpu": "A100-40GB",
                          "allocator_cap_gib": MEMORY_CAP_GIB, "maximum_gpu_hours": HARD_SECONDS / 3600,
                          "maximum_campaign_calls": MAX_SMOKE_CALLS, "B": [1, 2, 4],
                          "checkpointing": [False, True], "tolerance": TOLERANCE}, indent=2))
        return
    call = smoke.spawn(asdict(run), slot)
    print(f"BATCHING_SMOKE_CALL {call.object_id}", flush=True)
    print(json.dumps(call.get(), indent=2))
