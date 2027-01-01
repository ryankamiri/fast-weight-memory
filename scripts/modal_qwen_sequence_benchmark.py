"""Compare six resumed Qwen updates eagerly and with dynamic compiled memory.

Supply an immutable copy of a complete checkpoint, never an active recovery/final
directory. This diagnostic writes its own artifacts and never advances training.
"""

from contextlib import nullcontext
from dataclasses import asdict
import gc
import hashlib
import json
from pathlib import Path
import pickle
import statistics
import time

import modal
import torch

from data.dataloader import create_dataloader
from evaluation.storage import atomic_json, file_sha256
from evaluation.taal.prefix_store import checkpoint_fingerprint
from scripts.cloud_training import CloudRun, source_fingerprint
from scripts.modal_memory_benchmark import RECIPE, compare_updates, compilation_counts
from scripts.modal_qwen_compile_benchmark import (
    compiled_memory_steps, measure_qwen_update, restore_trainable, snapshot_trainable,
)
from scripts.modal_training import ROOT, artifacts, cache, image, prepare_workspace, volumes
from training.checkpoints import ModelCheckpoints
from training.config import load_config
from training.engine import Progress, build_scheduler
from training.optimization import build_optimizer
from training.resume import TrainingState, rng_state
from training.retrieval_validation import trainable_fingerprint
from training.train import configure_trainable_parameters, load_initial_checkpoint


app = modal.App("taal-learned-qwen-variable-length-compile-parity", include_source=False)


def rng_fingerprint(state):
    digest = hashlib.sha256(pickle.dumps((state["python"], state["numpy"]), protocol=5))
    for value in [state["torch"], *(state["cuda"] or [])]:
        digest.update(value.cpu().numpy().tobytes())
    return digest.hexdigest()


def update_error_summary(reference, candidate):
    # Pool squared errors across all trainable coordinates, without averaging
    # per-tensor ratios that would overweight almost-zero updates.
    error_squared = reference_squared = 0.0
    for name, expected in reference.items():
        if name.startswith("parameter_update/"):
            expected = expected.double()
            error_squared += float((candidate[name].double() - expected).square().sum())
            reference_squared += float(expected.square().sum())
    reference_norm = reference_squared ** 0.5
    error_norm = error_squared ** 0.5
    return {"absolute_l2_error": error_norm, "reference_l2_norm": reference_norm,
            "relative_l2_error": error_norm / max(reference_norm, 1e-30)}


def run_sequence_comparison(model, config, loader, checkpoint, output, updates=6, backend="inductor"):
    if not 1 <= updates <= 6:
        raise ValueError("The diagnostic permits one to six successive updates")
    if (config.training.gradient_accumulation_steps != 1 or config.data.batch_size != 1
            or config.model.execution_precision != "fp32" or config.loss.all_tokens_weight != 1.0):
        raise ValueError("This replay requires the reference FP32/B1/GA1 unit-weight objective")
    if loader.dataset.shuffle or loader.num_workers != 0:
        raise ValueError("The reference loader must preserve adjacent dataset rows without workers")
    checkpoint = Path(checkpoint)
    if checkpoint.name in {"recovery", "final", "best"}:
        raise ValueError("Copy the checkpoint to an immutable diagnostic directory first")
    output.mkdir(parents=True, exist_ok=True)
    initial_model = snapshot_trainable(model)
    initial_fingerprint = trainable_fingerprint(model)
    source_hash = checkpoint_fingerprint(checkpoint)
    resume_hash = file_sha256(checkpoint / "trainer_state.pt")
    metadata_hash = file_sha256(checkpoint / "training_metadata.json")
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    training_state = TrainingState(optimizer, scheduler, loader)
    checkpoints = ModelCheckpoints(config, "diagnostic-only", training_state)
    progress = Progress()
    summary = {
        "scope": "successive actual training examples, restored model/Adam/scheduler/RNG/data cursor; no scientific checkpoint updated",
        "checkpoint": str(checkpoint), "checkpoint_sha256": source_hash,
        "trainer_state_sha256": resume_hash, "training_metadata_sha256": metadata_hash,
        "initial_trainable_sha256": initial_fingerprint,
        "recipe": config.to_dict(), "backend": backend, "dynamic": True,
        "updates_per_branch": updates, "optimizer_state": "restored checkpoint AdamW moments and step counters",
        "tolerance": {"atol": 2e-6, "rtol": 2e-4, "relative_adam_update_limit": 0.002},
        "initial_states": {}, "measurements": [], "comparisons": [], "complete": False,
        "compile_counters_initial": compilation_counts(),
    }
    atomic_json(output / "summary.json", summary)
    model.train()
    started = time.perf_counter()
    try:
        for mode in ("eager", "compiled"):
            if (file_sha256(checkpoint / "trainer_state.pt") != resume_hash
                    or file_sha256(checkpoint / "training_metadata.json") != metadata_hash):
                raise ValueError("Source checkpoint changed between diagnostic branches")
            restore_trainable(model, initial_model)
            training_state.restore(checkpoint, config, model, progress, checkpoints)
            initial = {"progress": asdict(progress), "data": loader.dataset.state_dict(),
                       "rng_sha256": rng_fingerprint(rng_state()),
                       "loader_rng_sha256": hashlib.sha256(loader.generator.get_state().numpy().tobytes()).hexdigest(),
                       "scheduler": scheduler.state_dict(),
                       "learning_rates": [group["lr"] for group in optimizer.param_groups]}
            summary["initial_states"][mode] = initial
            if mode == "compiled" and initial != summary["initial_states"]["eager"]:
                raise ValueError("Branches did not restore identical training state")
            context = compiled_memory_steps(model, backend, dynamic=True) if mode == "compiled" else nullcontext()
            batches = None
            with context:
                for offset in range(updates):
                    if loader.dataset.cursor == len(loader.dataset.rows):
                        loader.dataset.set_epoch(loader.dataset.epoch + 1)
                        batches = None
                    progress.epoch = loader.dataset.epoch
                    if batches is None:
                        loader_rng = loader.generator.get_state()
                        batches = iter(loader)
                        loader.generator.set_state(loader_rng)
                    data_before = loader.dataset.state_dict()
                    row = loader.dataset.rows[loader.dataset.cursor]
                    batch = next(batches)
                    for name in ("input_ids", "labels"):
                        if not torch.equal(batch[name], torch.tensor([row[name]])):
                            raise ValueError("Replay row differs from the actual resumed loader batch")
                    before = snapshot_trainable(model)
                    measured = measure_qwen_update(model, row, config, before, optimizer, scheduler)
                    progress.step += 1
                    progress.examples_seen += 1
                    progress.tokens_seen += len(row["input_ids"])
                    progress.supervised_tokens_seen += int((batch["labels"][:, 1:] != -100).sum())
                    tensors = measured.pop("tensors")
                    prediction = tensors["answer_logits"].argmax(-1).tolist()
                    expected = [value for value in row["labels"][1:] if value != -100]
                    receipt = {"mode": mode, "offset": offset, "step": progress.step,
                               "example_id": row["example_id"], "input_tokens": len(row["input_ids"]),
                               "data_before": data_before, "data_after": loader.dataset.state_dict(),
                               "progress_after": asdict(progress), "rng_after_sha256": rng_fingerprint(rng_state()),
                               "supervised_token_ids": expected,
                               "supervised_argmax_ids": prediction, "eos_loss_weight": config.loss.eos_weight,
                               "scheduler_after": scheduler.state_dict(), **measured}
                    reference_path = output / f"eager-update-{offset}.pt"
                    if mode == "eager":
                        torch.save(tensors, reference_path)
                        atomic_json(output / f"input-{offset}.json", row)
                        reference = tensors
                    else:
                        eager_receipt = summary["measurements"][offset]
                        for field in ("example_id", "input_tokens", "data_before", "data_after", "progress_after", "scheduler_after", "learning_rates"):
                            if receipt[field] != eager_receipt[field]:
                                raise ValueError(f"Training replay changed {field}")
                        reference = torch.load(reference_path, map_location="cpu", weights_only=True)
                    comparison = compare_updates(reference, tensors)
                    comparison["whole_trainable_update"] = update_error_summary(reference, tensors)
                    comparison["supervised_argmax_changed"] = int((reference["answer_logits"].argmax(-1) != tensors["answer_logits"].argmax(-1)).sum())
                    comparison["supervised_positions"] = len(expected)
                    if mode == "compiled" and not comparison["passed"]:
                        torch.save(tensors, output / f"failed-compiled-update-{offset}.pt")
                    summary["measurements"].append(receipt)
                    summary["comparisons"].append({"mode": mode, "offset": offset, "step": progress.step, **comparison})
                    summary["elapsed_seconds"] = time.perf_counter() - started
                    atomic_json(output / "summary.json", summary)
                    print(json.dumps({"kind": "resumed_qwen_compile_parity", **receipt,
                                      "passed": comparison["passed"], "failed_tensors": comparison["failed_tensors"],
                                      "whole_trainable_update": comparison["whole_trainable_update"],
                                      "supervised_argmax_changed": comparison["supervised_argmax_changed"]}), flush=True)
                    del tensors, reference, before, batch
                    gc.collect()
            torch.save(training_state.capture(config, model, progress, checkpoints), output / f"final-{mode}-trainer-state.pt")
        medians = {mode: statistics.median(row["timing"]["training_seconds"] for row in summary["measurements"]
                                          if row["mode"] == mode and row["offset"] > 0)
                   for mode in ("eager", "compiled")} if updates > 1 else {}
        summary.update(complete=True, all_parity_passed=all(row["passed"] for row in summary["comparisons"]),
                       median_excluding_first_seconds=medians,
                       speedup=medians["eager"] / medians["compiled"] if medians else None,
                       elapsed_seconds=time.perf_counter() - started)
        atomic_json(output / "summary.json", summary)
        return summary
    finally:
        restore_trainable(model, initial_model)
        training_state.restore(checkpoint, config, model, progress, checkpoints)
        if (trainable_fingerprint(model) != initial_fingerprint
                or checkpoint_fingerprint(checkpoint) != source_hash
                or file_sha256(checkpoint / "trainer_state.pt") != resume_hash
                or file_sha256(checkpoint / "training_metadata.json") != metadata_hash):
            raise RuntimeError("Diagnostic changed its initial model or source checkpoint")


@app.function(image=image, gpu="A100-40GB", cpu=2, memory=32768, volumes=volumes,
              timeout=1200, retries=0, single_use_containers=True)
def diagnose(request):
    run = CloudRun(**request["run"])
    prepare_workspace(run)
    checkpoint = Path(request["checkpoint"])
    if not checkpoint.is_absolute() or checkpoint.name in {"final", "recovery", "best"}:
        raise ValueError("An absolute immutable checkpoint-copy path is required")
    if file_sha256(ROOT / RECIPE) != request["recipe_sha256"]:
        raise ValueError("Reference recipe changed")
    config = load_config(RECIPE)
    model = load_initial_checkpoint(config, checkpoint).to("cuda")
    configure_trainable_parameters(model, config.training.trainable_parameters)
    if model.config.memory_dim != 128 or model.config.memory_chunk_size != 1 or model.config.num_hidden_layers != 28:
        raise ValueError("Expected the actual 28-layer D128/C1 campaign model")
    loader = create_dataloader(config.data, config.data.train, config.loss, shuffle=True, seed=config.training.seed)
    output = Path("output") / run.name / run.source_sha256[:12]
    atomic_json(output / "provenance.json", {"request": request, "gpu": torch.cuda.get_device_name(),
               "torch": torch.__version__, "cuda": torch.version.cuda,
               "checkpoint_sha256": checkpoint_fingerprint(checkpoint)})
    try:
        summary = run_sequence_comparison(model, config, loader, checkpoint, output, request["updates"])
    except BaseException as error:
        atomic_json(output / "failure.json", {"error_type": type(error).__name__, "error": str(error)})
        raise
    finally:
        artifacts.commit()
        cache.commit()
    return {"complete": summary["complete"], "all_parity_passed": summary["all_parity_passed"],
            "speedup": summary["speedup"], "output": str(output)}


@app.local_entrypoint()
def main(checkpoint: str, launch: bool = False, updates: int = 6):
    if not 4 <= updates <= 6:
        raise ValueError("Run four to six successive updates on the GPU")
    if not Path(checkpoint).is_absolute() or Path(checkpoint).name in {"final", "recovery", "best"}:
        raise ValueError("Supply the absolute path of an immutable checkpoint copy")
    run = CloudRun("varied-learned-qwen-dynamic-compile-parity-20261130",
                   file_sha256(ROOT / "data/varied_retrieval/manifest.json"), source_fingerprint(ROOT),
                   "varied-answer-only", 1 / 3, 1)
    request = {"run": asdict(run), "recipe_sha256": file_sha256(ROOT / RECIPE),
               "checkpoint": checkpoint, "updates": updates}
    if not launch:
        print(json.dumps(request, indent=2))
        return
    call = diagnose.spawn(request)
    print(f"RESUMED_QWEN_COMPILE_PARITY_CALL {call.object_id}", flush=True)
    print(json.dumps(call.get(), indent=2))
