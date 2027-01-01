"""Bounded eager/Inductor memory-step parity and speed diagnostic; no Qwen training."""

from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import statistics
import time

import modal
from jaxtyping import Bool, Float
import torch
from typing import TypedDict
from torch.nn import functional as F

from architectures.titans.configuration import NeuralMemoryConfig
from architectures.titans.neural_memory import NeuralMemory
from evaluation.storage import append_result, atomic_json, file_sha256
from scripts.cloud_training import source_fingerprint
from scripts.modal_training import ROOT, artifacts, cache, image, volumes
from utils.precision import precision_context


app = modal.App("taal-memory-step-compile-diagnostic", include_source=False)
CASES = ("initial-controls", "learned-controls-active-clip", "masked-writes")
RECIPE = "training/configs/taal/varied_retrieval_answer_only.yaml"


def benchmark_config():
    return {
        "memory": asdict(NeuralMemoryConfig(dim=128, depth=2, chunk_size=1, conv_kernel_size=4,
                                          max_write_grad_norm=1.0)),
        "B": 1, "precision": "fp32", "tf32": False, "seed": 42,
        "initializer_std": 0.02, "lr": 3e-4, "betas": [0.9, 0.95],
        "eps": 1e-8, "weight_decay": 0.0, "outer_clip": 1.0,
        "cases": list(CASES), "updates": 3, "lengths": [16, 64],
        "warmup_trials": 2, "measured_trials": 5,
        "optional_length_128_if_s64_pair_under_seconds": 1.0,
        "scope": "one memory layer with preprojected Q/K/V; no Qwen, convolution or evaluation IO",
        "compiler": {"backend": "inductor", "fullgraph": True, "dynamic": False,
                     "cuda_graphs": False},
        "parity_atol": 2e-6, "parity_rtol": 2e-4,
        "relative_update_error_limit": 0.002,
    }


def make_memory(case, device):
    if case not in CASES:
        raise ValueError("Unknown memory benchmark case")
    torch.manual_seed(42)
    memory = NeuralMemory(NeuralMemoryConfig(**benchmark_config()["memory"])).train()
    with torch.no_grad():
        for layer in memory.memory_mlp.layers:
            layer.weight.normal_(std=0.02)
        memory.reset_update_controls()
        if case != "initial-controls":
            for projection in (memory.write_strength_projection, memory.forget_projection,
                               memory.momentum_projection):
                projection.weight.normal_(std=0.02)
    return memory.to(device)


class BenchmarkInputs(TypedDict):
    queries: Float[torch.Tensor, "1 S D"]
    keys: Float[torch.Tensor, "1 S D"]
    values: Float[torch.Tensor, "1 S D"]
    inputs: Float[torch.Tensor, "1 S D"]
    target: Float[torch.Tensor, "1 D"]
    mask: Bool[torch.Tensor, "1 S"]


def make_inputs(case, length, device, seed) -> BenchmarkInputs:
    generator = torch.Generator().manual_seed(seed)
    shape = (1, length, 128)
    tensors = {}
    for name in ("queries", "keys", "values", "inputs"):
        tensor: Float[torch.Tensor, "1 S D"] = torch.randn(shape, generator=generator)
        if name in ("queries", "keys"):
            tensor = F.normalize(tensor, dim=-1)
        if name == "values" and case == "learned-controls-active-clip":
            tensor = tensor * 1024
        tensors[name] = tensor.to(device)
    tensors["target"] = torch.randn((1, 128), generator=generator).to(device)
    tensors["mask"] = torch.ones((1, length), dtype=torch.bool, device=device)
    if case == "masked-writes":
        tensors["mask"].zero_()
    return tensors


def optimizer_for(memory):
    return torch.optim.AdamW(memory.parameters(), lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0)


def measure_update(memory, step, tensors: BenchmarkInputs, optimizer, capture=False):
    device = tensors["inputs"].device
    leaves = {name: value.detach().clone().requires_grad_(True)
              for name, value in tensors.items() if name not in ("target", "mask")}
    parts = {name: value.unsqueeze(2).unbind(1) for name, value in leaves.items()}
    masks = tensors["mask"].unsqueeze(2).unbind(1)
    optimizer.zero_grad(set_to_none=True)
    before = {name: value.detach().clone() for name, value in memory.named_parameters()} if capture else {}
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    state = memory.initial_state(1)
    step_outputs: list[Float[torch.Tensor, "1 1 D"]] = []
    for index in range(tensors["inputs"].shape[1]):
        output, state = step(state, parts["queries"][index], parts["keys"][index],
                             parts["values"][index], parts["inputs"][index], masks[index], torch.float32)
        step_outputs.append(output)
    outputs: Float[torch.Tensor, "1 S D"] = torch.cat(step_outputs, dim=1)
    loss: Float[torch.Tensor, ""] = (outputs[:, -1] - tensors["target"]).square().mean()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    forward_done = time.perf_counter()
    loss.backward()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    backward_done = time.perf_counter()
    captured = {}
    if capture:
        captured["outputs"] = outputs.detach().cpu().clone()
        captured["loss"] = loss.detach().cpu().clone()
        for name, value in state.weights.items():
            captured[f"fast_weights/{name}"] = value.detach().cpu().clone()
            captured[f"momentum/{name}"] = state.momentum[name].detach().cpu().clone()
        for name, value in leaves.items():
            if value.grad is not None:
                captured[f"input_gradients/{name}"] = value.grad.detach().cpu().clone()
        for name, parameter in memory.named_parameters():
            if parameter.grad is not None:
                captured[f"parameter_gradients/{name}"] = parameter.grad.detach().cpu().clone()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    optimizer_started = time.perf_counter()
    outer_norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
        memory.parameters(), 1.0, error_if_nonfinite=True
    )
    optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    finished = time.perf_counter()
    if capture:
        for name, parameter in memory.named_parameters():
            captured[f"parameters/{name}"] = parameter.detach().cpu().clone()
            captured[f"parameter_update/{name}"] = (parameter.detach() - before[name]).cpu().clone()
            for field, value in optimizer.state[parameter].items():
                if isinstance(value, torch.Tensor):
                    captured[f"optimizer/{name}/{field}"] = value.detach().cpu().clone()
    return {
        "timing": {"forward_seconds": forward_done - started,
                   "backward_seconds": backward_done - forward_done,
                   "optimizer_seconds": finished - optimizer_started,
                   "training_seconds": backward_done - started + finished - optimizer_started,
                   "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None},
        "loss": float(loss.detach()), "outer_norm_before_clip": float(outer_norm),
        "tensors": captured,
    }


def compare_updates(
    eager: dict[str, Float[torch.Tensor, "*param"]],
    compiled: dict[str, Float[torch.Tensor, "*param"]],
    atol=2e-6,
    rtol=2e-4,
    update_limit=0.002,
):
    if eager.keys() != compiled.keys():
        raise ValueError("Compiled execution changed the gradient or optimizer tensor set")
    records = []
    for name, expected in eager.items():
        actual = compiled[name]
        if actual.shape != expected.shape:
            raise ValueError(f"Compiled execution changed shape: {name}")
        finite = bool(torch.isfinite(actual).all() and torch.isfinite(expected).all())
        error: Float[torch.Tensor, "P"] = (actual.double() - expected.double()).flatten()
        reference: Float[torch.Tensor, "P"] = expected.double().flatten()
        norm = float(reference.norm())
        actual_norm = float(actual.double().flatten().norm())
        relative = float(error.norm()) / max(norm, 1e-30)
        close = finite and torch.allclose(actual, expected, atol=atol, rtol=rtol)
        if name.startswith("parameter_update/") and norm > 1e-10:
            close = close and relative <= update_limit
        records.append({"tensor": name, "finite": finite, "passed": bool(close),
                        "maximum_absolute_error": float(error.abs().max()),
                        "relative_l2_error": relative, "reference_l2_norm": norm,
                        "compiled_l2_norm": actual_norm})
    return {"passed": all(row["passed"] for row in records), "tensors": records,
            "maximum_absolute_error": max(row["maximum_absolute_error"] for row in records),
            "failed_tensors": [row["tensor"] for row in records if not row["passed"]]}


def initial_write_norm(memory, tensors):
    state = memory.initial_state(1)
    strength = memory.write_strength_projection(tensors["inputs"][:, :1]).sigmoid().reshape(1, 1)
    strength = torch.where(tensors["mask"][:, :1], strength, 0.0)
    gradients = memory._chunk_gradient(state.weights, tensors["keys"][:, :1], tensors["values"][:, :1], strength)
    flattened = torch.cat([value.detach().flatten() for value in gradients.chunk_gradients.values()])
    return float(flattened.double().norm())


def compilation_counts():
    # Diagnostic counters from the pinned PyTorch version, not application state.
    from torch._dynamo.utils import counters
    return {"unique_graphs": counters["stats"]["unique_graphs"],
            "captured_calls": counters["stats"]["calls_captured"],
            "frames": counters["frames"]["total"]}


def run_benchmark(device, output, backend="inductor", lengths=(16, 64), updates=3, repeats=5, warmup=2):
    if not lengths or any(type(length) is not int or length < 1 for length in lengths):
        raise ValueError("Benchmark sequence lengths must be positive integers")
    if min(updates, repeats, warmup) < 1:
        raise ValueError("Benchmark needs repeated updates, warmup and measured trials")
    if backend not in ("inductor", "aot_eager"):
        raise ValueError("Use Inductor for speed or aot_eager for CPU capture validation")
    output.mkdir(parents=True, exist_ok=True)
    config = benchmark_config()
    config.update(lengths=list(lengths), updates=updates, measured_trials=repeats, warmup_trials=warmup)
    config["compiler"]["backend"] = backend
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    summary = {"configuration": config, "configuration_sha256": config_hash,
               "torch": torch.__version__, "cuda": torch.version.cuda, "device": str(device),
               "parity": [], "performance": [], "complete": False,
               "compile_counters_initial": compilation_counts(),
               "parameter_gradient_scope": "raw outer gradients before global clipping; Adam deltas and moments are also compared",
               "speed_claim": "memory-only; aot_eager results establish capture/parity, not compiler speed"}
    evaluated_lengths = list(lengths)
    summary["evaluated_lengths"] = evaluated_lengths
    if device.type == "cuda":
        summary["gpu"] = torch.cuda.get_device_name(device)
    atomic_json(output / "summary.json", summary)
    with precision_context(device, "fp32"):
        for case in CASES:
            eager = make_memory(case, device)
            compiled = deepcopy(eager)
            options = {"triton.cudagraphs": False} if backend == "inductor" and device.type == "cuda" else None
            step = torch.compile(compiled._process_chunk, backend=backend, fullgraph=True, dynamic=False, options=options)
            eager_optimizer, compiled_optimizer = optimizer_for(eager), optimizer_for(compiled)
            for length in evaluated_lengths:
                first_compiled_seconds = None
                first_eager_seconds = None
                for update in range(updates):
                    tensors = make_inputs(case, length, device, 100 + update)
                    raw_norm = initial_write_norm(eager, tensors)
                    if update == 0 and case == "learned-controls-active-clip" and raw_norm <= 1.0:
                        raise ValueError("Stress fixture failed to activate write clipping")
                    if case == "masked-writes" and raw_norm != 0.0:
                        raise ValueError("Masked fixture has a nonzero fresh write")
                    before_compile = compilation_counts()
                    expected = measure_update(eager, eager._process_chunk, tensors, eager_optimizer, True)
                    actual = measure_update(compiled, step, tensors, compiled_optimizer, True)
                    if update == 0:
                        first_eager_seconds = expected["timing"]["training_seconds"]
                        first_compiled_seconds = actual["timing"]["training_seconds"]
                    comparison = compare_updates(expected["tensors"], actual["tensors"])
                    record = {"case": case, "update": update + 1, "sequence_tokens": length,
                              "input_seed": 100 + update,
                              "input_shape": list(tensors["inputs"].shape),
                              "input_stride": list(tensors["inputs"].stride()),
                              "step_input_stride": list(tensors["inputs"].unsqueeze(2).unbind(1)[0].stride()),
                              "compile_counters_before": before_compile, "compile_counters_after": compilation_counts(),
                              "unclipped_initial_write_norm": raw_norm, "eager_loss": expected["loss"],
                              "compiled_loss": actual["loss"], "eager_timing": expected["timing"],
                              "compiled_timing": actual["timing"],
                              "eager_outer_norm_before_clip": expected["outer_norm_before_clip"],
                              "compiled_outer_norm_before_clip": actual["outer_norm_before_clip"], **comparison}
                    summary["parity"].append(record)
                    append_result(output / "parity.jsonl", record)
                    atomic_json(output / "summary.json", summary)
                    print(json.dumps({"kind": "memory_compile_parity", "case": case,
                                      "sequence_tokens": length, "update": update + 1,
                                      "passed": comparison["passed"],
                                      "compiled_training_seconds": actual["timing"]["training_seconds"],
                                      "compile_counters": record["compile_counters_after"]}), flush=True)
                    if not comparison["passed"]:
                        torch.save({"inputs": tensors, "eager": expected["tensors"], "compiled": actual["tensors"]},
                                   output / f"failed-{case}-s{length}-update-{update + 1}.pt")
                        print(f"PARITY_DIFFERENCE case={case} S={length} update={update + 1} tensors={comparison['failed_tensors']}", flush=True)
                # Timing is done only after parity, with observation/copy costs excluded.
                if case != "initial-controls":
                    continue
                samples = {"eager": [], "compiled": []}
                for trial in range(warmup + repeats):
                    tensors = make_inputs(case, length, device, 1000 + trial)
                    # Alternate order to reduce a systematic warmup/ordering advantage.
                    modes = ("eager", "compiled") if trial % 2 == 0 else ("compiled", "eager")
                    for mode in modes:
                        memory, operation, optimizer = (eager, eager._process_chunk, eager_optimizer) if mode == "eager" else (compiled, step, compiled_optimizer)
                        measured = measure_update(memory, operation, tensors, optimizer)
                        if trial >= warmup:
                            samples[mode].append(measured["timing"])
                medians = {mode: {field: statistics.median(row[field] for row in rows)
                                  for field in rows[0] if rows[0][field] is not None}
                           for mode, rows in samples.items()}
                savings = medians["eager"]["training_seconds"] - medians["compiled"]["training_seconds"]
                overhead = max(0.0, first_compiled_seconds - first_eager_seconds)
                record = {"sequence_tokens": length, "B": 1, "D": 128, "case": case,
                          "median": medians, "samples": samples,
                          "parity_passed_for_case_and_length": all(row["passed"] for row in summary["parity"]
                                                                   if row["case"] == case and row["sequence_tokens"] == length),
                          "compile_counters_after_warmup_and_timing": compilation_counts(),
                          "speedup": medians["eager"]["training_seconds"] / medians["compiled"]["training_seconds"],
                          "first_compiled_forward_backward_optimizer_seconds": first_compiled_seconds,
                          "estimated_cold_overhead_seconds": overhead,
                          "break_even_sequences": overhead / savings if savings > 0 else None}
                summary["performance"].append(record)
                append_result(output / "performance.jsonl", record)
                atomic_json(output / "summary.json", summary)
                print(json.dumps({"kind": "memory_compile_speed", "sequence_tokens": length,
                                  "speedup": record["speedup"],
                                  "parity_passed": record["parity_passed_for_case_and_length"],
                                  "estimated_cold_overhead_seconds": overhead,
                                  "break_even_sequences": record["break_even_sequences"]}), flush=True)
                if (length == 64 and 128 not in evaluated_lengths
                        and medians["eager"]["training_seconds"] + medians["compiled"]["training_seconds"] < 1.0):
                    evaluated_lengths.append(128)
            del eager, compiled, eager_optimizer, compiled_optimizer, step
    summary["complete"] = True
    summary["all_parity_passed"] = all(record["passed"] for record in summary["parity"])
    atomic_json(output / "summary.json", summary)
    return summary


@app.function(image=image, gpu="A100-40GB", cpu=2, memory=32768, volumes=volumes,
              timeout=1200, retries=0, single_use_containers=True)
def diagnose(request):
    if source_fingerprint(ROOT) != request["source_sha256"] or file_sha256(ROOT / RECIPE) != request["recipe_sha256"]:
        raise ValueError("Uploaded diagnostic source or scientific reference recipe changed")
    output = Path("/artifacts/output/varied-memory-compile-benchmark-20261130") / request["source_sha256"][:12]
    atomic_json(output / "request.json", request)
    try:
        summary = run_benchmark(torch.device("cuda"), output)
    except BaseException as error:
        atomic_json(output / "failure.json", {"error_type": type(error).__name__, "error": str(error)})
        raise
    finally:
        artifacts.commit()
        cache.commit()
    return {"complete": summary["complete"], "all_parity_passed": summary["all_parity_passed"],
            "output": str(output), "performance": summary["performance"]}


@app.local_entrypoint()
def main(launch: bool = False):
    request = {"name": "varied-memory-compile-benchmark-20261130", "source_sha256": source_fingerprint(ROOT),
               "recipe_sha256": file_sha256(ROOT / RECIPE), "configuration": benchmark_config()}
    if not launch:
        print(json.dumps(request, indent=2))
        return
    call = diagnose.spawn(request)
    print(f"MEMORY_COMPILE_DIAGNOSTIC_CALL {call.object_id}", flush=True)
    print(json.dumps(call.get(), indent=2))
