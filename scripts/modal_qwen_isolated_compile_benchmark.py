"""Isolate compiler arithmetic from accumulated training-trajectory drift.

An eager-only trajectory advances from the immutable learned checkpoint. Selected
updates are also replayed with compiled memory from that exact eager prestate.
Both branches use the historical subtractive EOS loss used by the original test.
"""

from dataclasses import asdict
import gc
import json
from pathlib import Path

import modal
import torch

import architectures.taal.qwen.retrieval_loss as loss_module
from data.dataloader import create_dataloader
from evaluation.storage import atomic_json, file_sha256
from evaluation.taal.prefix_store import checkpoint_fingerprint
from scripts.cloud_training import CloudRun, source_fingerprint
from scripts.modal_loss_benchmark import legacy_subtractive_loss
from scripts.modal_memory_benchmark import RECIPE, compare_updates
from scripts.modal_qwen_compile_benchmark import (
    compiled_memory_steps, measure_qwen_update, restore_trainable, snapshot_trainable,
)
from scripts.modal_qwen_sequence_benchmark import rng_fingerprint, update_error_summary
from scripts.modal_training import ROOT, artifacts, cache, image, prepare_workspace, volumes
from training.checkpoints import ModelCheckpoints
from training.config import load_config
from training.engine import Progress, build_scheduler
from training.optimization import build_optimizer
from training.resume import TrainingState, rng_state
from training.retrieval_validation import trainable_fingerprint
from training.train import configure_trainable_parameters, load_initial_checkpoint


app = modal.App("taal-identical-prestate-compile-parity", include_source=False)


def save_replay_state(model, state, config, progress, checkpoints, directory, base_checkpoint):
    directory.mkdir(parents=True, exist_ok=True)
    # Frozen Qwen weights are supplied by the immutable base checkpoint. Save
    # every changing weight, buffer, Adam moment, schedule, RNG and data cursor.
    torch.save({"trainable": snapshot_trainable(model),
                "buffers": {name: value.detach().cpu().clone() for name, value in model.named_buffers()}},
               directory / "model_state.pt")
    torch.save(state.capture(config, model, progress, checkpoints), directory / "trainer_state.pt")
    atomic_json(directory / "training_metadata.json", {
        "kind": "diagnostic replay state; frozen weights come from base_checkpoint",
        "base_checkpoint": str(base_checkpoint), "progress": asdict(progress),
        "files": {name: file_sha256(directory / name) for name in ("model_state.pt", "trainer_state.pt")},
    })


def restore_replay_state(model, state, config, progress, checkpoints, directory):
    state.restore(directory, config, model, progress, checkpoints)
    model_state = torch.load(directory / "model_state.pt", map_location="cpu", weights_only=True)
    restore_trainable(model, model_state["trainable"])
    buffers = dict(model.named_buffers())
    if buffers.keys() != model_state["buffers"].keys():
        raise ValueError("Replay model buffer set changed")
    with torch.no_grad():
        for name, value in model_state["buffers"].items():
            buffers[name].copy_(value)


def measure_next_update(model, config, loader, progress, optimizer, scheduler):
    if loader.dataset.cursor == len(loader.dataset.rows):
        loader.dataset.set_epoch(loader.dataset.epoch + 1)
    progress.epoch = loader.dataset.epoch
    initial = {"data": loader.dataset.state_dict(), "progress": asdict(progress),
               "rng_sha256": rng_fingerprint(rng_state()), "scheduler": scheduler.state_dict()}
    row = loader.dataset.rows[loader.dataset.cursor]
    loader_rng = loader.generator.get_state()
    batch = next(iter(loader))
    loader.generator.set_state(loader_rng)
    if any(not torch.equal(batch[name], torch.tensor([row[name]])) for name in ("input_ids", "labels")):
        raise ValueError("Resumed row differs from the actual loader batch")
    measured = measure_qwen_update(model, row, config, snapshot_trainable(model), optimizer, scheduler)
    progress.step += 1
    progress.examples_seen += 1
    progress.tokens_seen += len(row["input_ids"])
    progress.supervised_tokens_seen += int((batch["labels"][:, 1:] != -100).sum())
    measured.update(initial_state=initial, step=progress.step, example_id=row["example_id"],
                    input_tokens=len(row["input_ids"]), progress_after=asdict(progress),
                    data_after=loader.dataset.state_dict(), rng_after_sha256=rng_fingerprint(rng_state()),
                    scheduler_after=scheduler.state_dict())
    return measured


def run_isolated_comparison(model, config, loader, checkpoint, output, updates=6,
                            selected_offsets=(3, 4, 5), backend="inductor"):
    if not 1 <= updates <= 6 or not selected_offsets or any(i < 0 or i >= updates for i in selected_offsets):
        raise ValueError("Select updates inside a bounded one-to-six-step eager trajectory")
    if len(set(selected_offsets)) != len(selected_offsets):
        raise ValueError("Each selected update must appear once")
    if (config.data.batch_size != 1 or config.training.gradient_accumulation_steps != 1
            or config.model.execution_precision != "fp32" or config.loss.all_tokens_weight != 1.0
            or loader.dataset.shuffle or loader.num_workers != 0):
        raise ValueError("Requires the reference FP32/B1/GA1 ordered-loader recipe")
    checkpoint = Path(checkpoint)
    if checkpoint.name in {"final", "best", "recovery"}:
        raise ValueError("Use an immutable checkpoint copy")
    output.mkdir(parents=True, exist_ok=True)
    source_hash = checkpoint_fingerprint(checkpoint)
    resume_hash = file_sha256(checkpoint / "trainer_state.pt")
    metadata_hash = file_sha256(checkpoint / "training_metadata.json")
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    state = TrainingState(optimizer, scheduler, loader)
    checkpoints = ModelCheckpoints(config, "isolated-compile-diagnostic", state)
    progress = Progress()
    state.restore(checkpoint, config, model, progress, checkpoints)
    initial_fingerprint = trainable_fingerprint(model)
    initial_path = output / "initial-replay-state"
    save_replay_state(model, state, config, progress, checkpoints, initial_path, checkpoint)
    production_loss = loss_module.weighted_token_loss
    summary = {"scope": "eager canonical trajectory; compiled selected steps reset to identical eager model/Adam/scheduler/RNG/data state",
               "loss_implementation": "literal historical legacy_subtractive_loss for every branch",
               "checkpoint": str(checkpoint), "checkpoint_sha256": source_hash,
               "trainer_state_sha256": resume_hash, "training_metadata_sha256": metadata_hash,
               "initial_trainable_sha256": initial_fingerprint, "recipe": config.to_dict(),
               "dynamic": True, "backend": backend, "updates": updates, "selected_offsets": list(selected_offsets),
               "tolerance": {"atol": 2e-6, "rtol": 2e-4, "relative_adam_update_limit": 0.002},
               "canonical": [], "comparisons": [], "complete": False}
    atomic_json(output / "summary.json", summary)
    model.train()
    try:
        loss_module.weighted_token_loss = legacy_subtractive_loss
        for offset in range(updates):
            selected = offset in selected_offsets
            before_path, after_path = output / f"offset-{offset}-before", output / f"offset-{offset}-eager-after"
            if selected:
                save_replay_state(model, state, config, progress, checkpoints, before_path, checkpoint)
            eager = measure_next_update(model, config, loader, progress, optimizer, scheduler)
            eager_tensors = eager.pop("tensors")
            summary["canonical"].append({"offset": offset, **eager})
            if selected:
                torch.save(eager_tensors, output / f"eager-update-{offset}.pt")
                save_replay_state(model, state, config, progress, checkpoints, after_path, checkpoint)
                canonical_fingerprint = trainable_fingerprint(model)
                restore_replay_state(model, state, config, progress, checkpoints, before_path)
                with compiled_memory_steps(model, backend, dynamic=True):
                    compiled = measure_next_update(model, config, loader, progress, optimizer, scheduler)
                compiled_tensors = compiled.pop("tensors")
                for name in ("initial_state", "example_id", "step", "data_after", "scheduler_after", "progress_after", "learning_rates", "state_metadata"):
                    if compiled[name] != eager[name]:
                        raise ValueError(f"Identical-prestate replay changed {name}")
                comparison = compare_updates(eager_tensors, compiled_tensors)
                comparison.update(offset=offset, step=eager["step"], eager=eager, compiled=compiled,
                                  whole_trainable_update=update_error_summary(eager_tensors, compiled_tensors),
                                  supervised_argmax_changed=int((eager_tensors["answer_logits"].argmax(-1)
                                                                 != compiled_tensors["answer_logits"].argmax(-1)).sum()),
                                  supervised_argmax_eager=eager_tensors["answer_logits"].argmax(-1).tolist(),
                                  supervised_argmax_compiled=compiled_tensors["answer_logits"].argmax(-1).tolist())
                torch.save(compiled_tensors, output / f"compiled-update-{offset}.pt")
                summary["comparisons"].append(comparison)
                restore_replay_state(model, state, config, progress, checkpoints, after_path)
                if trainable_fingerprint(model) != canonical_fingerprint:
                    raise ValueError("Compiled trial changed the canonical eager model")
                print(json.dumps({"kind": "identical_prestate_compile_parity", "step": eager["step"],
                                  "loss_eager": eager["loss"], "loss_compiled": compiled["loss"],
                                  "passed": comparison["passed"], "failed_tensor_count": len(comparison["failed_tensors"]),
                                  "whole_trainable_update": comparison["whole_trainable_update"],
                                  "supervised_argmax_changed": comparison["supervised_argmax_changed"],
                                  "timing_eager": eager["timing"], "timing_compiled": compiled["timing"],
                                  "compile_counters": compiled["compile_counters"]}), flush=True)
                del compiled_tensors
            atomic_json(output / "summary.json", summary)
            del eager_tensors
            gc.collect()
        save_replay_state(model, state, config, progress, checkpoints, output / "final-eager-replay-state", checkpoint)
        summary.update(complete=True, all_parity_passed=all(row["passed"] for row in summary["comparisons"]))
        atomic_json(output / "summary.json", summary)
        return summary
    finally:
        loss_module.weighted_token_loss = production_loss
        restore_replay_state(model, state, config, progress, checkpoints, initial_path)
        if (trainable_fingerprint(model) != initial_fingerprint or checkpoint_fingerprint(checkpoint) != source_hash
                or file_sha256(checkpoint / "trainer_state.pt") != resume_hash
                or file_sha256(checkpoint / "training_metadata.json") != metadata_hash):
            raise RuntimeError("Diagnostic changed its initial model or immutable checkpoint")


@app.function(image=image, gpu="A100-40GB", cpu=2, memory=32768, volumes=volumes,
              timeout=1200, retries=0, single_use_containers=True)
def diagnose(request):
    run = CloudRun(**request["run"])
    prepare_workspace(run)
    checkpoint = Path(request["checkpoint"])
    if not checkpoint.is_absolute() or checkpoint.name in {"final", "best", "recovery"}:
        raise ValueError("Provide the absolute immutable checkpoint copy")
    if file_sha256(ROOT / RECIPE) != request["recipe_sha256"]:
        raise ValueError("Reference recipe changed")
    config = load_config(RECIPE)
    model = load_initial_checkpoint(config, checkpoint).to("cuda")
    configure_trainable_parameters(model, config.training.trainable_parameters)
    loader = create_dataloader(config.data, config.data.train, config.loss, shuffle=True, seed=config.training.seed)
    output = Path("output") / run.name / run.source_sha256[:12]
    atomic_json(output / "provenance.json", {"request": request, "gpu": torch.cuda.get_device_name(),
               "torch": torch.__version__, "cuda": torch.version.cuda})
    try:
        summary = run_isolated_comparison(model, config, loader, checkpoint, output)
    except BaseException as error:
        atomic_json(output / "failure.json", {"error_type": type(error).__name__, "error": str(error)})
        raise
    finally:
        artifacts.commit()
        cache.commit()
    return {"complete": summary["complete"], "all_parity_passed": summary["all_parity_passed"], "output": str(output)}


@app.local_entrypoint()
def main(checkpoint: str, launch: bool = False):
    if not Path(checkpoint).is_absolute() or Path(checkpoint).name in {"final", "best", "recovery"}:
        raise ValueError("Provide the absolute immutable checkpoint copy")
    run = CloudRun("varied-learned-qwen-identical-prestate-compile-20261130",
                   file_sha256(ROOT / "data/varied_retrieval/manifest.json"), source_fingerprint(ROOT),
                   "varied-answer-only", 1 / 3, 1)
    request = {"run": asdict(run), "checkpoint": checkpoint, "recipe_sha256": file_sha256(ROOT / RECIPE)}
    if not launch:
        print(json.dumps(request, indent=2))
        return
    call = diagnose.spawn(request)
    print(f"ISOLATED_QWEN_COMPILE_PARITY_CALL {call.object_id}", flush=True)
    print(json.dumps(call.get(), indent=2))
