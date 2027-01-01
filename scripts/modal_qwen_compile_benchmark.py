"""Replay one real TaaL/Qwen training example eagerly and with compiled memory steps."""

from contextlib import contextmanager, nullcontext
from dataclasses import asdict
import gc
import json
import math
from pathlib import Path
import statistics
import time

import modal
from jaxtyping import Bool, Float
import torch

import architectures.titans.neural_memory as memory_module
from evaluation.storage import atomic_json, file_sha256
from evaluation.taal.prefix_store import checkpoint_fingerprint
from scripts.cloud_training import CloudRun, source_fingerprint
from scripts.modal_memory_benchmark import RECIPE, compare_updates, compilation_counts
from scripts.modal_training import ROOT, artifacts, cache, image, prepare_workspace, volumes
from training.config import load_config
from training.engine import forward_batch
from training.optimization import build_optimizer, clip_training_gradients
from training.retrieval_validation import trainable_fingerprint
from training.train import configure_trainable_parameters, initialize_taal_gates, load_initial_checkpoint, load_model
from utils.precision import precision_context
from utils.seed import seed_everything


app = modal.App("taal-qwen-memory-compile-parity", include_source=False)


@contextmanager
def compiled_memory_steps(model, backend="inductor", clip_policy="compiled", dynamic=False):
    if clip_policy not in ("compiled", "eager"):
        raise ValueError("clip_policy must be compiled or eager")
    originals = []
    original_clip = memory_module.clip_write_gradient
    try:
        if clip_policy == "eager":
            # A diagnostic graph boundary only; the clipping equation and its
            # autograd remain exactly the existing eager implementation.
            memory_module.clip_write_gradient = torch.compiler.disable(original_clip)
        for layer in model.model.layers:
            memory = layer.taal.neural_memory
            if memory.trace_observer is not None or memory.timing_observer is not None:
                raise ValueError("Compile parity requires uninstrumented memory steps")
            originals.append((memory, memory._process_chunk))
            options = {"triton.cudagraphs": False} if backend == "inductor" and next(memory.parameters()).is_cuda else None
            memory._process_chunk = torch.compile(memory._process_chunk, backend=backend,
                                                   fullgraph=clip_policy == "compiled", dynamic=dynamic, options=options)
        yield
    finally:
        for memory, original in originals:
            memory._process_chunk = original
        memory_module.clip_write_gradient = original_clip


def snapshot_trainable(model):
    return {name: parameter.detach().cpu().clone() for name, parameter in model.named_parameters() if parameter.requires_grad}


def restore_trainable(model, snapshot):
    current = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    if current.keys() != snapshot.keys():
        raise ValueError("Trainable parameter set changed between parity replays")
    with torch.no_grad():
        for name, parameter in current.items():
            parameter.copy_(snapshot[name])
    model.zero_grad(set_to_none=True)


def measure_qwen_update(model, row, config, snapshot, optimizer=None, scheduler=None):
    restore_trainable(model, snapshot)
    device = next(model.parameters()).device
    batch = {name: torch.tensor([row[name]], device=device) for name in ("input_ids", "labels")}
    optimizer = build_optimizer(model, config) if optimizer is None else optimizer
    learning_rates = [group["lr"] for group in optimizer.param_groups]
    normalized = {}

    def capture_hidden(module, arguments, result: Float[torch.Tensor, "B S D_model"]):
        normalized["hidden"] = result.detach()

    handle = model.model.norm.register_forward_hook(capture_hidden)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    with precision_context(device, "fp32"):
        try:
            output = forward_batch(model, batch, config.loss)
        finally:
            handle.remove()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        forward_done = time.perf_counter()
        output.loss.backward()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        backward_done = time.perf_counter()
        captured = {"loss": output.loss.detach().cpu().clone()}
        # CUDA training uses fused loss without materializing logits. Reconstruct
        # only supervised-position logits after timing, preserving that real path.
        prediction_mask: Bool[torch.Tensor, "B S-1"] = batch["labels"][:, 1:] != -100
        with torch.no_grad():
            answer_hidden: Float[torch.Tensor, "N_supervised D_model"] = normalized["hidden"][:, :-1][
                prediction_mask
            ]
            captured["answer_logits"] = model.lm_head(answer_hidden).detach().cpu().clone()
        state_metadata = {}
        for index, state in output.state.memory_states.items():
            state_metadata[str(index)] = {"pending_count": state.pending_count}
            for collection in ("weights", "momentum", "pending_gradient"):
                values = getattr(state, collection)
                if values is not None:
                    for name, value in values.items():
                        captured[f"memory/{index}/{collection}/{name}"] = value.detach().cpu().clone()
            for name in ("query_conv_history", "key_conv_history", "value_conv_history", "pending_input_sum"):
                value = getattr(state, name)
                if value is not None:
                    captured[f"memory/{index}/{name}"] = value.detach().cpu().clone()
        for name, parameter in model.named_parameters():
            if parameter.grad is not None:
                if not parameter.requires_grad:
                    raise ValueError(f"Frozen parameter received a gradient: {name}")
                captured[f"parameter_gradients/{name}"] = parameter.grad.detach().cpu().clone()
        del output
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        optimizer_started = time.perf_counter()
        clipping = clip_training_gradients(model, config)
        if not math.isfinite(clipping.total_norm):
            raise ValueError("Full-Qwen parity produced a nonfinite outer gradient norm")
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        finished = time.perf_counter()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            after = parameter.detach().cpu().clone()
            captured[f"parameters/{name}"] = after
            captured[f"parameter_update/{name}"] = after - snapshot[name]
            for field, value in optimizer.state[parameter].items():
                if isinstance(value, torch.Tensor):
                    captured[f"optimizer/{name}/{field}"] = value.detach().cpu().clone()
    return {
        "tensors": captured, "state_metadata": state_metadata,
        "loss": float(captured["loss"]), "outer_norm_before_clip": clipping.total_norm,
        "learning_rates": learning_rates,
        "timing": {"forward_seconds": forward_done - started,
                   "backward_seconds": backward_done - forward_done,
                   "optimizer_seconds": finished - optimizer_started,
                   "training_seconds": backward_done - started + finished - optimizer_started,
                   "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None},
        "compile_counters": compilation_counts(),
    }


def run_qwen_comparison(model, row, config, output, backend="inductor", clip_policy="compiled", repetitions=2):
    if repetitions < 2:
        raise ValueError("Need a cold and a warmed replay from the identical initial checkpoint")
    output.mkdir(parents=True, exist_ok=True)
    model.train()
    snapshot = snapshot_trainable(model)
    fingerprint = trainable_fingerprint(model)
    torch.save(snapshot, output / "initial-trainable.pt")
    atomic_json(output / "input.json", row)
    summary = {"scope": "full Qwen/TaaL teacher-forced training, identical example and starting parameters; no training checkpoint updated",
               "example_id": row["example_id"], "input_tokens": len(row["input_ids"]),
               "initial_trainable_sha256": fingerprint, "recipe": config.to_dict(),
               "backend": backend, "clip_policy": clip_policy, "repetitions": repetitions,
               "optimizer_state": "fresh AdamW state for every matched one-step replay",
               "tolerance": {"atol": 2e-6, "rtol": 2e-4, "relative_adam_update_limit": 0.002},
               "measurements": [], "comparisons": [], "complete": False,
               "compile_counters_initial": compilation_counts()}
    atomic_json(output / "summary.json", summary)
    reference = None
    try:
        for mode in ("eager", "compiled"):
            context = compiled_memory_steps(model, backend, clip_policy) if mode == "compiled" else nullcontext()
            with context:
                for repeat in range(repetitions):
                    measured = measure_qwen_update(model, row, config, snapshot)
                    if reference is None:
                        reference = measured["tensors"]
                        torch.save(reference, output / "eager-reference.pt")
                        reference_state = measured["state_metadata"]
                    comparison = compare_updates(reference, measured["tensors"])
                    if measured["state_metadata"] != reference_state:
                        raise ValueError("Memory-state metadata changed across training replays")
                    receipt = {"mode": mode, "repeat": repeat, "cold": repeat == 0,
                               "loss": measured["loss"], "outer_norm_before_clip": measured["outer_norm_before_clip"],
                               "timing": measured["timing"], "compile_counters": measured["compile_counters"]}
                    summary["measurements"].append(receipt)
                    summary["comparisons"].append({"mode": mode, "repeat": repeat, **comparison})
                    if not comparison["passed"]:
                        torch.save(measured["tensors"], output / f"failed-{mode}-repeat-{repeat}.pt")
                    atomic_json(output / "summary.json", summary)
                    print(json.dumps({"kind": "full_qwen_compile_parity", **receipt,
                                      "passed": comparison["passed"], "failed_tensors": comparison["failed_tensors"]}), flush=True)
                    del measured
                    gc.collect()
        medians = {}
        for mode in ("eager", "compiled"):
            warmed = [row["timing"]["training_seconds"] for row in summary["measurements"]
                      if row["mode"] == mode and not row["cold"]]
            medians[mode] = statistics.median(warmed)
        summary.update(complete=True, all_parity_passed=all(row["passed"] for row in summary["comparisons"]),
                       warmed_training_seconds=medians, speedup=medians["eager"] / medians["compiled"])
        atomic_json(output / "summary.json", summary)
        return summary
    finally:
        restore_trainable(model, snapshot)
        if trainable_fingerprint(model) != fingerprint:
            raise RuntimeError("Diagnostic did not restore its initial trainable parameters")


@app.function(image=image, gpu="A100-40GB", cpu=2, memory=32768, volumes=volumes,
              timeout=1800, retries=0, single_use_containers=True)
def diagnose(request):
    run = CloudRun(**request["run"])
    prepare_workspace(run)
    if file_sha256(ROOT / RECIPE) != request["recipe_sha256"]:
        raise ValueError("Reference recipe changed")
    config = load_config(RECIPE)
    seed_everything(config.training.seed)
    device = torch.device("cuda")
    checkpoint = request.get("checkpoint")
    if checkpoint:
        model = load_initial_checkpoint(config, checkpoint).to(device)
    else:
        model = load_model(config).to(device)
        initialize_taal_gates(model, config.training.initial_taal_gate)
    configure_trainable_parameters(model, config.training.trainable_parameters)
    if model.config.memory_dim != 128 or model.config.memory_chunk_size != 1 or model.config.num_hidden_layers != 28:
        raise ValueError("Expected the actual 28-layer D128/C1 campaign model")
    rows = [json.loads(line) for line in Path("data/varied_retrieval/train.jsonl").read_text().splitlines()]
    rows.sort(key=lambda row: len(row["input_ids"]))
    row = rows[len(rows) // 2]
    output = Path("output") / run.name / run.source_sha256[:12] / request["clip_policy"]
    provenance = {"request": request, "gpu": torch.cuda.get_device_name(device), "torch": torch.__version__,
                  "cuda": torch.version.cuda, "checkpoint_sha256": checkpoint_fingerprint(Path(checkpoint)) if checkpoint else None,
                  "initialization": "checkpoint weights, fresh AdamW" if checkpoint else "pinned pretrained Qwen and fresh seed42 TaaL, fresh AdamW"}
    atomic_json(output / "provenance.json", provenance)
    try:
        summary = run_qwen_comparison(model, row, config, output, clip_policy=request["clip_policy"])
    except BaseException as error:
        atomic_json(output / "failure.json", {"error_type": type(error).__name__, "error": str(error)})
        raise
    finally:
        artifacts.commit()
        cache.commit()
    return {"complete": summary["complete"], "all_parity_passed": summary["all_parity_passed"],
            "warmed_training_seconds": summary["warmed_training_seconds"], "speedup": summary["speedup"], "output": str(output)}


@app.local_entrypoint()
def main(launch: bool = False, clip_policy: str = "compiled", checkpoint: str = ""):
    if clip_policy not in ("compiled", "eager"):
        raise ValueError("clip_policy must be compiled or eager")
    run = CloudRun("varied-qwen-compile-parity-20261130", file_sha256(ROOT / "data/varied_retrieval/manifest.json"),
                   source_fingerprint(ROOT), "varied-answer-only", 0.5, 1)
    request = {"run": asdict(run), "recipe_sha256": file_sha256(ROOT / RECIPE),
               "clip_policy": clip_policy, "checkpoint": checkpoint or None}
    if not launch:
        print(json.dumps(request, indent=2))
        return
    call = diagnose.spawn(request)
    print(f"QWEN_COMPILE_PARITY_CALL {call.object_id}", flush=True)
    print(json.dumps(call.get(), indent=2))
