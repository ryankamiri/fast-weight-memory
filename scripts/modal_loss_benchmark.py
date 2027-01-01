"""Replay actual Qwen hidden states through alternative EOS-weighted losses.

This diagnostic does not change the training loss or update model parameters.
Use `modal run --detach -m scripts.modal_loss_benchmark --launch`; without
--launch, the command only prints its request. A checkpoint is optional.
"""

from dataclasses import asdict, replace
import gc
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import math
from pathlib import Path
import statistics
import time

from jaxtyping import Bool, Float, Int, UInt8
import modal
import torch
from torch import nn
from torch.nn import functional as F

from architectures.shared.qwen.causal_lm import LigerFusedLinearCrossEntropyLoss
import architectures.taal.qwen.retrieval_loss as loss_module
from data.dataloader import create_dataloader
from evaluation.storage import append_result, atomic_json, file_sha256
from evaluation.taal.prefix_store import checkpoint_fingerprint
from scripts.cloud_training import CloudRun, source_fingerprint
from scripts.modal_memory_benchmark import compare_updates
from scripts.modal_qwen_compile_benchmark import measure_qwen_update, restore_trainable, snapshot_trainable
from scripts.modal_qwen_sequence_benchmark import rng_fingerprint, update_error_summary
from scripts.modal_training import ROOT, artifacts, cache, image, prepare_workspace, volumes
from training.checkpoints import ModelCheckpoints
from training.config import load_config
from training.engine import Progress, build_scheduler
from training.optimization import build_optimizer
from training.resume import TrainingState, rng_state
from training.retrieval_validation import trainable_fingerprint
from training.train import configure_trainable_parameters, initialize_taal_gates, load_model
from utils.precision import precision_context
from utils.seed import seed_everything


app = modal.App("taal-eos-loss-replay", include_source=False)
PATHS = ("current_subtractive", "dense_supervised", "single_fused", "supervised_fused")
RECIPE = "training/configs/taal/varied_retrieval_answer_only.yaml"
# These are torch.testing.assert_close's FP32 defaults, also used by the existing
# EOS-weight loss test. Exact zero-gradient checks below have no tolerance.
ATOL = 1e-5
RTOL = 1.3e-6


def validate_inputs(
    head, hidden: Float[torch.Tensor, "N D_model"], labels: Int[torch.Tensor, "B S"], eos_token_id, eos_weight
) -> tuple[Int[torch.Tensor, "N"], int]:
    if not math.isfinite(eos_weight) or eos_weight < 0:
        raise ValueError("EOS weight must be finite and nonnegative")
    if head.bias is not None:
        raise ValueError("The production Qwen LM head has no bias")
    if labels.ndim != 2 or hidden.ndim != 2 or labels[:, 1:].numel() != hidden.shape[0]:
        raise ValueError("Hidden rows must match shifted labels")
    if hidden.shape[1] != head.in_features or not 0 <= eos_token_id < head.out_features:
        raise ValueError("Hidden width or EOS ID differs from the LM head")
    targets: Int[torch.Tensor, "N"] = labels[:, 1:].reshape(-1).to(hidden.device)
    count = int((targets != -100).sum())
    if count == 0:
        raise ValueError("At least one supervised target is required")
    return targets, count


def supervised_row_loss(
    lm_head: nn.Linear,
    hidden_states: Float[torch.Tensor, "N D_model"],
    labels: Int[torch.Tensor, "B S"],
    eos_token_id: int | None = None,
    eos_weight: float = 1.0,
) -> Float[torch.Tensor, ""]:
    """Compute weighted next-token loss over supervised prediction positions."""
    # N = B * (S - 1): every next-token prediction flattened across batch and sequence.
    targets: Int[torch.Tensor, "N"] = labels[:, 1:].reshape(-1).to(
        hidden_states.device
    )
    if not math.isfinite(eos_weight) or eos_weight < 0:
        raise ValueError("eos_weight must be finite and nonnegative")
    if eos_weight != 1.0 and eos_token_id is None:
        raise ValueError("EOS weighting requires an EOS token ID")
    supervised: Bool[torch.Tensor, "N"] = targets != -100
    original_count: Int[torch.Tensor, ""] = supervised.sum()
    if not bool(original_count):
        raise ValueError("Next-token loss requires at least one supervised target")

    # Keep the original answer+EOS denominator, including EOS at weight zero.
    # Excluding zero-weight EOS directly also avoids subtracting two large losses.
    if eos_weight == 0:
        supervised = supervised & (targets != eos_token_id)
    if not bool(supervised.any()):
        zero: Float[torch.Tensor, ""] = hidden_states.sum() * 0 + lm_head.weight[0, 0] * 0
        if lm_head.bias is not None:
            zero = zero + lm_head.bias[0] * 0
        return zero

    # Liger projects every supplied row before applying ignore_index. Selecting
    # supervised rows first avoids vocabulary projections for the prompt.
    predicted_states: Float[torch.Tensor, "N_supervised D_model"] = hidden_states[supervised]
    predicted_targets: Int[torch.Tensor, "N_supervised"] = targets[supervised]
    class_weights: Float[torch.Tensor, "vocab_size"] | None = None
    if eos_weight not in (0.0, 1.0) and bool((predicted_targets == eos_token_id).any()):
        class_weights = torch.ones(lm_head.out_features, device=hidden_states.device, dtype=torch.float32)
        class_weights[eos_token_id] = eos_weight
    if hidden_states.is_cuda:
        if LigerFusedLinearCrossEntropyLoss is None:
            raise ImportError("CUDA loss requires Liger.")
        summed_loss: Float[torch.Tensor, ""] = LigerFusedLinearCrossEntropyLoss(
            ce_weight=class_weights, reduction="sum", accum_dtype=torch.float32,
        )(
            lm_head.weight,
            predicted_states,
            predicted_targets,
            bias=lm_head.bias,
        )
    else:
        summed_loss = F.cross_entropy(
            lm_head(predicted_states).float(), predicted_targets, weight=class_weights, reduction="sum",
        )
    return summed_loss / original_count



def legacy_subtractive_loss(
    lm_head,
    hidden_states: Float[torch.Tensor, "N D_model"],
    labels: Int[torch.Tensor, "B S"],
    eos_token_id=None,
    eos_weight=1.0,
) -> Float[torch.Tensor, ""]:
    """Frozen pre-optimization implementation for historical A/B replay only."""
    targets: Int[torch.Tensor, "N"] = labels[:, 1:].reshape(-1).to(hidden_states.device)
    if not math.isfinite(eos_weight) or eos_weight < 0:
        raise ValueError("eos_weight must be finite and nonnegative")
    if eos_weight != 1.0:
        if eos_token_id is None:
            raise ValueError("EOS weighting requires an EOS token ID")
        base_loss: Float[torch.Tensor, ""] = legacy_subtractive_loss(lm_head, hidden_states, labels)
        eos_mask: Bool[torch.Tensor, "B S"] = labels == eos_token_id
        eos_count: Int[torch.Tensor, ""] = (targets == eos_token_id).sum()
        if not bool(eos_count):
            return base_loss
        eos_labels: Int[torch.Tensor, "B S"] = labels.masked_fill(~eos_mask, -100)
        eos_loss: Float[torch.Tensor, ""] = legacy_subtractive_loss(lm_head, hidden_states, eos_labels)
        return base_loss + (eos_weight - 1.0) * eos_loss * eos_count / (targets != -100).sum()
    if hidden_states.is_cuda:
        if LigerFusedLinearCrossEntropyLoss is None:
            raise ImportError("CUDA loss requires Liger.")
        return LigerFusedLinearCrossEntropyLoss(accum_dtype=torch.float32)(lm_head.weight, hidden_states, targets)
    return F.cross_entropy(lm_head(hidden_states).float(), targets)


def replay_loss(
    path: str,
    head: nn.Linear,
    hidden: Float[torch.Tensor, "N D_model"],
    labels: Int[torch.Tensor, "B S"],
    eos_token_id: int,
    eos_weight: float,
) -> Float[torch.Tensor, ""]:
    if path not in PATHS:
        raise ValueError(f"Unknown loss path: {path}")
    targets: Int[torch.Tensor, "N"]
    targets, original_count = validate_inputs(head, hidden, labels, eos_token_id, eos_weight)
    if path == "current_subtractive":
        return legacy_subtractive_loss(head, hidden, labels, eos_token_id, eos_weight)

    if path == "dense_supervised":
        supervised: Bool[torch.Tensor, "N"] = targets != -100
        logits: Float[torch.Tensor, "N_supervised V"] = head(hidden[supervised]).float()
        losses: Float[torch.Tensor, "N_supervised"] = F.cross_entropy(
            logits, targets[supervised], reduction="none"
        )
        coefficients: Float[torch.Tensor, "N_supervised"] = torch.where(
            targets[supervised] == eos_token_id, eos_weight, 1.0
        )
        return (losses * coefficients).sum() / original_count

    # Masking EOS removes its gradient directly; dividing by the original count
    # preserves (sum(answer losses) + w * sum(EOS losses)) / (answers + EOS).
    fused_targets: Int[torch.Tensor, "N_fused"] = (
        targets.masked_fill(targets == eos_token_id, -100) if eos_weight == 0 else targets
    )
    active: Bool[torch.Tensor, "N"] = fused_targets != -100
    if not bool(active.any()):
        # An all-EOS, weight-zero objective is identically zero. Keep both
        # gradient paths connected without calling an all-ignored CE kernel.
        return hidden.reshape(-1)[0] * 0 + head.weight.reshape(-1)[0] * 0
    fused_hidden: Float[torch.Tensor, "N_fused D_model"] = hidden
    if path == "supervised_fused":
        fused_hidden = hidden[active]
        fused_targets = fused_targets[active]
    class_weights: Float[torch.Tensor, "vocab_size"] | None = None
    if eos_weight not in (0.0, 1.0) and bool((fused_targets == eos_token_id).any()):
        class_weights = torch.ones(head.out_features, dtype=hidden.dtype, device=hidden.device)
        class_weights[eos_token_id] = eos_weight
    if hidden.is_cuda:
        if LigerFusedLinearCrossEntropyLoss is None:
            raise ImportError("CUDA replay requires the pinned Liger package")
        summed: Float[torch.Tensor, ""] = LigerFusedLinearCrossEntropyLoss(
            ce_weight=class_weights, reduction="sum", accum_dtype=torch.float32,
        )(head.weight, fused_hidden, fused_targets)
    else:
        summed = F.cross_entropy(head(fused_hidden).float(), fused_targets,
                                 weight=class_weights, reduction="sum")
    return summed / original_count


def label_cases(labels: Int[torch.Tensor, "B S"], eos_token_id):
    supervised: Bool[torch.Tensor, "B S"] = labels != -100
    shifted: Int[torch.Tensor, "B S-1"] = labels[:, 1:]
    answer_ids: Int[torch.Tensor, "N_answer"] = shifted[(shifted != -100) & (shifted != eos_token_id)]
    if answer_ids.numel() == 0:
        raise ValueError("The actual replay example needs an answer as well as EOS")
    if not bool((labels[:, 1:] == eos_token_id).any()):
        raise ValueError("The actual replay example needs EOS supervision")
    return {
        "actual": labels.clone(),
        "all_eos": labels.masked_fill(supervised, eos_token_id),
        "no_eos": torch.where(labels == eos_token_id, answer_ids[0], labels),
    }


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def finite_number(value):
    number = float(value)
    return number if math.isfinite(number) else None


def measure_loss(
    path,
    head,
    hidden: Float[torch.Tensor, "N D_model"],
    labels: Int[torch.Tensor, "B S"],
    eos_token_id,
    eos_weight,
    capture=True,
):
    values: Float[torch.Tensor, "N D_model"] = hidden.detach().clone().requires_grad_(True)
    head.zero_grad(set_to_none=True)
    parameters = (values, head.weight) if head.weight.requires_grad else (values,)
    synchronize(values.device)
    if values.is_cuda:
        torch.cuda.reset_peak_memory_stats(values.device)
    started = time.perf_counter()
    loss: Float[torch.Tensor, ""] = replay_loss(path, head, values, labels, eos_token_id, eos_weight)
    synchronize(values.device)
    forward_done = time.perf_counter()
    gradients: tuple[Float[torch.Tensor, "*param"], ...] = torch.autograd.grad(loss, parameters)
    synchronize(values.device)
    finished = time.perf_counter()
    record = {
        "path": path, "loss": finite_number(loss.detach()),
        "forward_seconds": forward_done - started,
        "backward_seconds": finished - forward_done,
        "total_seconds": finished - started,
        "peak_allocated_gib": torch.cuda.max_memory_allocated(values.device) / 2**30 if values.is_cuda else None,
    }
    captured = {}
    if capture:
        captured = {"loss": loss.detach().cpu(), "hidden_gradient": gradients[0].detach().cpu()}
        if len(gradients) == 2:
            captured["head_gradient"] = gradients[1].detach().cpu()
        targets: Int[torch.Tensor, "N"] = labels[:, 1:].reshape(-1).cpu()
        for name, mask in (("eos", targets == eos_token_id), ("ignored", targets == -100)):
            selected: Float[torch.Tensor, "N_selected D_model"] = captured["hidden_gradient"][mask]
            record[f"{name}_gradient_nonzero_elements"] = int(selected.count_nonzero())
            record[f"{name}_gradient_max_absolute"] = finite_number(selected.abs().max()) if selected.numel() else 0.0
        record["exact_zero_gradient_passed"] = (
            record["ignored_gradient_nonzero_elements"] == 0
            and (eos_weight != 0 or record["eos_gradient_nonzero_elements"] == 0)
        )
        if eos_weight == 0 and bool((targets[targets != -100] == eos_token_id).all()):
            for name, tensor in captured.items():
                record[f"all_zero_{name}_nonzero_elements"] = int(tensor.count_nonzero())
                record["exact_zero_gradient_passed"] = record["exact_zero_gradient_passed"] and not bool(tensor.count_nonzero())
    return record, captured


def compare_tensors(
    actual: dict[str, Float[torch.Tensor, "*axes"]],
    expected: dict[str, Float[torch.Tensor, "*axes"]],
):
    comparisons = {}
    for name, reference in expected.items():
        candidate = actual[name]
        # The head is large; accumulate norms in FP64 without storing two full
        # FP64 copies of its vocabulary-by-hidden gradient simultaneously.
        difference: Float[torch.Tensor, "*axes"] = candidate - reference
        finite = bool(torch.isfinite(candidate).all() and torch.isfinite(reference).all())
        reference_norm = float(torch.linalg.vector_norm(reference, dtype=torch.float64))
        comparisons[name] = {
            "passed": finite and torch.allclose(candidate, reference, atol=ATOL, rtol=RTOL),
            "finite": finite,
            "maximum_absolute_error": finite_number(difference.abs().max()),
            "relative_l2_error": finite_number(torch.linalg.vector_norm(difference, dtype=torch.float64) / max(reference_norm, 1e-30)),
            "reference_l2_norm": finite_number(reference_norm),
        }
    return {"passed": all(row["passed"] for row in comparisons.values()), "tensors": comparisons}


def replay_benchmark(
    head,
    hidden: Float[torch.Tensor, "N D_model"],
    labels: Int[torch.Tensor, "B S"],
    eos_token_id,
    output,
    repeats=3,
    warmup=1,
    commit=None,
):
    if repeats < 1 or warmup < 0:
        raise ValueError("Need measured trials and a nonnegative warmup count")
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "shape": {"hidden": list(hidden.shape), "head": list(head.weight.shape), "labels": list(labels.shape)},
        "atol": ATOL, "rtol": RTOL, "exact_zero_tolerance": 0,
        "weights": [0.0, 0.1, 1.0], "paths": list(PATHS), "repeats": repeats, "warmup": warmup,
        "scope": "loss-only forward and backward; identical detached actual hidden states, no optimizer or Qwen recurrence",
        "denominator": "original count of nonignored shifted targets, including EOS even at weight zero",
        "timing_note": "Liger computes parameter gradients in its forward; compare forward plus backward totals",
        "parity": [], "performance": [], "complete": False,
    }
    original_trainable = head.weight.requires_grad
    try:
        for trainable in (False, True):
            head.weight.requires_grad_(trainable)
            for case, case_labels in label_cases(labels, eos_token_id).items():
                for eos_weight in summary["weights"]:
                    targets: Int[torch.Tensor, "B S-1"] = case_labels[:, 1:]
                    group = {"case": case, "eos_weight": eos_weight, "head_trainable": trainable,
                             "supervised_tokens": int((targets != -100).sum()),
                             "eos_tokens": int((targets == eos_token_id).sum())}
                    reference_record, reference = measure_loss(
                        "dense_supervised", head, hidden, case_labels, eos_token_id, eos_weight,
                    )
                    for path in PATHS:
                        if path == "dense_supervised":
                            record, captured = reference_record, reference
                        else:
                            record, captured = measure_loss(path, head, hidden, case_labels, eos_token_id, eos_weight)
                        parity = compare_tensors(captured, reference)
                        result = {**group, **record, "comparison": parity,
                                  "passed": parity["passed"] and record["exact_zero_gradient_passed"]}
                        summary["parity"].append(result)
                        append_result(output / "parity.jsonl", result)
                        if path != "dense_supervised":
                            del captured
                    del reference
                    trials = {path: [] for path in PATHS}
                    for trial in range(warmup + repeats):
                        # Rotate order so one implementation is not always cold or last.
                        ordered = PATHS[trial % len(PATHS):] + PATHS[:trial % len(PATHS)]
                        for path in ordered:
                            record, _ = measure_loss(path, head, hidden, case_labels, eos_token_id, eos_weight, False)
                            result = {**group, **record, "trial": trial, "warmup": trial < warmup}
                            append_result(output / "timings.jsonl", result)
                            if trial >= warmup:
                                trials[path].append(record)
                    for path, records in trials.items():
                        result = {**group, "path": path, "median_seconds": statistics.median(
                            row["total_seconds"] for row in records), "trials": records}
                        summary["performance"].append(result)
                    atomic_json(output / "summary.json", summary)
                    if commit is not None:
                        commit()
                    print(json.dumps({**group, "parity_passed": all(row["passed"] for row in summary["parity"][-4:]),
                                      "median_seconds": {row["path"]: row["median_seconds"] for row in summary["performance"][-4:]}}), flush=True)
        summary["complete"] = True
        summary["all_parity_passed"] = all(row["passed"] for row in summary["parity"])
    finally:
        head.weight.requires_grad_(original_trainable)
        atomic_json(output / "summary.json", summary)
        if commit is not None:
            commit()
    return summary


def capture_fixture(model, row, output):
    device = model.lm_head.weight.device
    inputs: Int[torch.Tensor, "1 S"] = torch.tensor([row["input_ids"]], device=device)
    labels: Int[torch.Tensor, "B S"] = torch.tensor([row["labels"]], device=device)
    model.train()
    with torch.no_grad():
        result = model.model(input_ids=inputs, use_cache=False)
        hidden: Float[torch.Tensor, "S-1 D_model"] = (
            result.last_hidden_state[:, :-1].reshape(-1, model.config.hidden_size).detach().clone()
        )
    if not bool(torch.isfinite(hidden).all()):
        raise ValueError("Actual Qwen hidden fixture is non-finite")
    head = model.lm_head
    weight_bytes = head.weight.detach().cpu().contiguous().numpy()
    metadata = {"example_id": row["example_id"], "head_sha256": hashlib.sha256(weight_bytes).hexdigest(),
                "hidden_shape": list(hidden.shape), "head_shape": list(head.weight.shape),
                "capture": "one training-mode, no-grad backbone forward; no cache or optimizer update"}
    torch.save({"hidden": hidden.cpu(), "labels": labels.cpu(), "input_ids": inputs.cpu(), "metadata": metadata},
               output / "hidden-replay.pt")
    return head, hidden, labels, metadata


def run_model_loss_comparison(model, config, loader, checkpoint, output, repetitions=2, commit=None):
    if repetitions < 2:
        raise ValueError("Use a cold and warmed matched replay")
    if config.data.batch_size != 1 or config.training.gradient_accumulation_steps != 1:
        raise ValueError("Full-model loss replay requires the matched B1/GA1 reference")
    if config.model.execution_precision != "fp32" or loader.dataset.shuffle or loader.num_workers:
        raise ValueError("Full-model loss replay requires FP32 and the ordered single-worker loader")
    checkpoint = Path(checkpoint)
    if checkpoint.name in {"final", "best", "recovery"}:
        raise ValueError("Use an immutable diagnostic checkpoint copy")
    output.mkdir(parents=True, exist_ok=True)
    snapshot = snapshot_trainable(model)
    fingerprint = trainable_fingerprint(model)
    source_hash = checkpoint_fingerprint(checkpoint)
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    training_state = TrainingState(optimizer, scheduler, loader)
    checkpoints = ModelCheckpoints(config, "loss-diagnostic-only", training_state)
    progress = Progress()
    production_loss = loss_module.weighted_token_loss
    summary = {
        "scope": "full learned Qwen/TaaL replay from identical weights, Adam moments, scheduler, RNG and next dataset row",
        "checkpoint": str(checkpoint), "checkpoint_sha256": source_hash,
        "trainer_state_sha256": file_sha256(checkpoint / "trainer_state.pt"),
        "initial_trainable_sha256": fingerprint, "recipe": config.to_dict(),
        "repetitions": repetitions, "eos_weights": [0.0, 0.1, 1.0],
        "strict_tolerance": {"atol": ATOL, "rtol": RTOL},
        "existing_full_model_tolerance": {"atol": 2e-6, "rtol": 2e-4, "relative_adam_update_limit": 0.002},
        "initial_state": None, "measurements": [], "comparisons": [], "complete": False,
    }
    model.train()
    try:
        for eos_weight in summary["eos_weights"]:
            weighted_config = replace(config, loss=replace(config.loss, eos_weight=eos_weight))
            reference = None
            for mode, loss_function in (("legacy_subtractive", legacy_subtractive_loss),
                                        ("candidate_supervised_fused", supervised_row_loss)):
                for repeat in range(repetitions):
                    restore_trainable(model, snapshot)
                    training_state.restore(checkpoint, config, model, progress, checkpoints)
                    initial = {"progress": asdict(progress), "data": loader.dataset.state_dict(),
                               "rng_sha256": rng_fingerprint(rng_state()), "scheduler": scheduler.state_dict()}
                    if summary["initial_state"] is None:
                        summary["initial_state"] = initial
                    if initial != summary["initial_state"]:
                        raise ValueError("Loss branches did not restore identical training state")
                    if loader.dataset.cursor >= len(loader.dataset.rows):
                        raise ValueError("Select a checkpoint whose next row is inside its epoch")
                    row = loader.dataset.rows[loader.dataset.cursor]
                    loader_rng: UInt8[torch.Tensor, "N_rng"] = loader.generator.get_state()
                    batch = next(iter(loader))
                    loader.generator.set_state(loader_rng)
                    if any(not torch.equal(batch[name], torch.tensor([row[name]])) for name in ("input_ids", "labels")):
                        raise ValueError("Diagnostic row differs from the actual resumed batch")
                    loss_module.weighted_token_loss = loss_function
                    measured = measure_qwen_update(model, row, weighted_config, snapshot, optimizer, scheduler)
                    if reference is None:
                        reference = measured["tensors"]
                        reference_state = measured["state_metadata"]
                        torch.save(reference, output / f"legacy-reference-eos-{eos_weight}.pt")
                        atomic_json(output / "input.json", row)
                    strict = compare_tensors(measured["tensors"], reference)
                    full_model = compare_updates(reference, measured["tensors"])
                    state_equal = measured["state_metadata"] == reference_state
                    passed = strict["passed"] and full_model["passed"] and state_equal
                    comparison = {"mode": mode, "repeat": repeat, "eos_weight": eos_weight,
                                  "passed": passed, "strict": strict, "full_model": full_model,
                                  "memory_state_metadata_equal": state_equal,
                                  "whole_trainable_update": update_error_summary(reference, measured["tensors"])}
                    summary["comparisons"].append(comparison)
                    record = {"mode": mode, "repeat": repeat, "cold": repeat == 0,
                              "eos_weight": eos_weight, "example_id": row["example_id"],
                              "optimizer_step": progress.step + 1,
                              "input_tokens": len(row["input_ids"]), "loss": measured["loss"],
                              "outer_norm_before_clip": measured["outer_norm_before_clip"],
                              "learning_rates": measured["learning_rates"], "timing": measured["timing"]}
                    summary["measurements"].append(record)
                    if not passed:
                        torch.save(measured["tensors"], output / f"failed-{mode}-eos-{eos_weight}-repeat-{repeat}.pt")
                    atomic_json(output / "summary.json", summary)
                    if commit is not None:
                        commit()
                    print(json.dumps({**record, "passed": passed,
                                      "whole_trainable_update": comparison["whole_trainable_update"],
                                      "failed_tensors": full_model["failed_tensors"]}), flush=True)
                    del measured
                    gc.collect()
            del reference
        summary.update(complete=True, all_parity_passed=all(row["passed"] for row in summary["comparisons"]))
    finally:
        loss_module.weighted_token_loss = production_loss
        restore_trainable(model, snapshot)
        training_state.restore(checkpoint, config, model, progress, checkpoints)
        if trainable_fingerprint(model) != fingerprint or checkpoint_fingerprint(checkpoint) != source_hash:
            raise RuntimeError("Loss diagnostic changed its initial model or checkpoint")
        atomic_json(output / "summary.json", summary)
        if commit is not None:
            commit()
    return summary


@app.function(image=image, gpu="A100-40GB", cpu=2, memory=32768,
              volumes=volumes, timeout=3600, retries=0, single_use_containers=True)
def full_model_benchmark(request, checkpoint: str):
    run = CloudRun(**request)
    prepare_workspace(run)
    checkpoint_path = Path(checkpoint)
    if not checkpoint_path.is_absolute() or checkpoint_path.name in {"final", "recovery", "best"}:
        raise ValueError("An absolute immutable checkpoint-copy path is required")
    output = Path("output") / run.name / run.source_sha256[:12]
    receipt = {"request": request, "checkpoint": checkpoint, "complete": False,
               "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda}
    atomic_json(output / "request.json", receipt)
    try:
        config = load_config(RECIPE)
        model = load_model(config, checkpoint_path).cuda()
        configure_trainable_parameters(model, config.training.trainable_parameters)
        loader = create_dataloader(config.data, config.data.train, config.loss, shuffle=True, seed=config.training.seed)
        summary = run_model_loss_comparison(model, config, loader, checkpoint_path, output, commit=artifacts.commit)
        receipt.update(complete=True, all_parity_passed=summary["all_parity_passed"])
        return {**receipt, "output": str(output)}
    except Exception as error:
        receipt["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        atomic_json(output / "request.json", receipt)
        artifacts.commit()
        cache.commit()


@app.function(image=image, gpu="A100-40GB", cpu=2, memory=32768,
              volumes=volumes, timeout=3600, retries=0, single_use_containers=True)
def benchmark(request, checkpoint: str = "", repeats: int = 3):
    run = CloudRun(**request)
    prepare_workspace(run)
    output = Path("output") / run.name
    output.mkdir(parents=True, exist_ok=True)
    receipt = {"request": request, "checkpoint": checkpoint or None, "complete": False,
               "torch": torch.__version__, "cuda": torch.version.cuda,
               "gpu": torch.cuda.get_device_name(), "liger": importlib.metadata.version("liger-kernel")}
    atomic_json(output / "request.json", receipt)
    try:
        config = load_config(RECIPE)
        seed_everything(config.training.seed)
        model = load_model(config, checkpoint or None).cuda()
        if not checkpoint:
            initialize_taal_gates(model, config.training.initial_taal_gate)
        rows = [json.loads(line) for line in Path("data/varied_retrieval/train.jsonl").read_text().splitlines()]
        row = sorted(rows, key=lambda item: len(item["input_ids"]))[len(rows) // 2]
        with precision_context(torch.device("cuda"), "fp32") as precision:
            head, hidden, labels, metadata = capture_fixture(model, row, output)
            eos_token_id = model.config.eos_token_id
            receipt.update(fixture=metadata, precision=precision,
                           liger_wrapper_sha256=file_sha256(Path(inspect.getfile(LigerFusedLinearCrossEntropyLoss))))
            receipt["liger_kernel_sources"] = {
                name: file_sha256(Path(inspect.getfile(importlib.import_module(name))))
                for name in ("liger_kernel.ops.fused_linear_cross_entropy", "liger_kernel.ops.cross_entropy")
            }
            del model
            artifacts.commit()
            summary = replay_benchmark(head, hidden, labels, eos_token_id, output, repeats, commit=artifacts.commit)
        receipt.update(complete=True, all_parity_passed=summary["all_parity_passed"])
        return summary
    except Exception as error:
        receipt["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        atomic_json(output / "request.json", receipt)
        artifacts.commit()
        cache.commit()


@app.local_entrypoint()
def main(run_name: str = "varied-eos-weight-loss-replay-20261130", checkpoint: str = "", repeats: int = 3,
         launch: bool = False, full_model: bool = False):
    if full_model:
        if not Path(checkpoint).is_absolute() or Path(checkpoint).name in {"final", "recovery", "best"}:
            raise ValueError("Full-model replay needs an absolute immutable checkpoint-copy path")
        if run_name == "varied-eos-weight-loss-replay-20261130":
            run_name = "varied-learned-loss-gradient-parity-20261130"
    run = CloudRun(run_name, file_sha256(ROOT / "data/varied_retrieval/manifest.json"),
                   source_fingerprint(ROOT), "varied-answer-only", 1.0, 1)
    if not launch:
        print(json.dumps({**run.plan(), "checkpoint": checkpoint or None, "repeats": repeats,
                          "paths": list(PATHS), "atol": ATOL, "rtol": RTOL, "full_model": full_model}, indent=2))
        return
    if full_model:
        call = full_model_benchmark.spawn(asdict(run), checkpoint)
    else:
        call = benchmark.spawn(asdict(run), checkpoint, repeats)
    print(f"LOSS_REPLAY_CALL {call.object_id}", flush=True)
    print(json.dumps(call.get(), indent=2))
