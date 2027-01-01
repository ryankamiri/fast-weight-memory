"""Train the matched varied-retrieval arms and run resumable traced audits."""

import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time

import torch
from transformers import AutoTokenizer
import wandb

from architectures.taal.qwen.configuration import TaalQwen3Config
from data.legacy.varied_retrieval import ROOT
from evaluation.models import load_model
from evaluation.shared.__main__ import load_rows, source_fingerprint, tokenizer_fingerprint
from evaluation.shared.backends import QwenBackend
from evaluation.shared.runner import run
from evaluation.storage import append_result, atomic_json, ensure_manifest, file_sha256, read_results
from evaluation.taal.prefix_store import checkpoint_fingerprint
from scripts.retrieval_acquisition import validate_checkpoint
from scripts.retrieval_exposure_audit import Allocation, token_diagnostics
from scripts.retrieval_parallel_audit import load_baseline, release
from scripts.retrieval_training_segment import run_segment
from scripts.varied_retrieval_preflight import ARMS, CAMPAIGN_ARMS, EPOCH_PHASES, RECIPE_ROOT, check_inputs, check_recipes, epoch_steps
from scripts.varied_retrieval_scoring import VariedRetrievalBenchmark, accuracy_summary, gap_summary, intervention_summary, paired_comparison
from training.config import load_config
from training.execution import Execution, allocation_metadata
from utils.precision import precision_context
from utils.seed import seed_everything
from training.checkpoint_storage import copy_checkpoint


PHASES = (*EPOCH_PHASES, "baselines")
MAX_ALLOCATIONS = 8


def epoch_checkpoint_ready(checkpoint, step, retention):
    if not checkpoint.exists():
        return False
    if retention != "rolling":
        return True
    metadata = json.loads((checkpoint / "training_metadata.json").read_text())
    saved_step = metadata["progress"]["step"]
    if saved_step > step:
        raise ValueError("Rolling final checkpoint passed an unfinished epoch audit")
    # A signal can arrive after the optimizer update but before its probe.
    # Only this reason certifies that the epoch's required probe completed.
    return saved_step == step and metadata.get("reason") == "epoch_boundary"


def retain_best_epoch(checkpoint, summary, sync_directory=None):
    best = checkpoint.parent / "best"
    previous = None
    if (best / "training_metadata.json").exists():
        previous = json.loads((best / "training_metadata.json").read_text())
    score = summary["validation"]["exact_correct"]
    if previous and previous.get("selection_scope") == "full_epoch_validation":
        if previous["full_validation"]["total"] != summary["validation"]["total"]:
            raise ValueError("Best epoch comparison changed validation population")
        if score <= previous["full_validation"]["exact_correct"]:
            return
    copy_checkpoint(checkpoint, best, {
        "selection_scope": "full_epoch_validation",
        "selection_metric": "validation/exact_accuracy",
        "selection_value": summary["validation"]["exact_accuracy"],
        "full_validation": summary["validation"],
        "selected_epoch": summary["phase"],
        "reason": "best complete validation exact match; earliest epoch wins ties",
    }, sync_directory)


@contextmanager
def timed_operation(output, operation):
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    record = {"operation": operation, "started_unix": time.time(), "status": "failed"}
    try:
        yield record
        record["status"] = "completed"
    except SystemExit as error:
        record["status"] = "interrupted" if error.code == 75 else "failed"
        raise
    except BaseException as error:
        record["error_type"] = type(error).__name__
        record["error"] = str(error)
        raise
    finally:
        record["wall_seconds"] = time.perf_counter() - started
        rss_bytes = 1 if sys.platform == "darwin" else 1024
        record["host_peak_rss_process_lifetime_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * rss_bytes
        record["host_peak_rss_finished_children_bytes"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * rss_bytes
        append_result(output / "timings.jsonl", record)


def compare_epochs(output):
    records = []
    comparisons = []
    previous = None
    rows = load_rows(ROOT / "val.jsonl")
    for phase in EPOCH_PHASES:
        path = output / "jobs" / phase / "summary.json"
        if not path.exists():
            continue
        records.append(json.loads(path.read_text()))
        current = read_results(output / "audits" / phase / "val/predictions.jsonl", "example_id")
        if previous is not None:
            comparisons.append({"current": phase, "previous": records[-2]["phase"],
                                **paired_comparison(rows, current, previous)})
        previous = current
    if records:
        best = max(records, key=lambda record: record["validation"]["exact_correct"])
        atomic_json(output / "epoch-comparison.json", {
            "epochs": records, "paired_epoch_changes": comparisons,
            "best_validation_epoch": best["phase"], "test_evaluated": False,
            "selection": "full validation exact match; ties keep the earliest epoch",
        })


def log_epoch(summary, config, output):
    atomic_json(output / "summary.json", summary)
    if os.environ.get("FWM_EXECUTION_PROVIDER") != "modal":
        return

    metrics = {"train/step": summary["step"], "epoch/evaluated_questions": summary["validation"]["total"]}
    for name in ("validation", "seen"):
        scores = summary[name]
        metrics[f"epoch/{name}_exact_accuracy"] = scores["exact_accuracy"]
        metrics[f"epoch/{name}_immediate_eos"] = scores["immediate_eos"]
    for name, losses in summary["teacher_forced"].items():
        for field in ("label_nll", "eos_nll", "combined_nll", "answer_perplexity"):
            value = losses[field]
            if value is not None:
                metrics[f"epoch/{name}_{field}"] = value
    metrics["epoch/reads_on_minus_off_accuracy"] = summary["reads_on_vs_off"]["accuracy_difference"]
    for name in ("remapping_both_correct", "filler_both_correct", "missing_correct_abstention"):
        metrics[f"epoch/{name}"] = summary["interventions"][name]
    # Resume the training run so full audits and the small probes share the same step axis.
    with wandb.init(project=config.wandb.project, entity=config.wandb.entity,
                    id=os.environ["WANDB_RUN_ID"], resume="allow") as run_log:
        run_log.define_metric("train/step")
        run_log.define_metric("epoch/*", step_metric="train/step")
        run_log.log(metrics)


def generation(model, tokenizer, provenance, rows, output, allocation, read_scale=1.0, dataset_manifest=None, max_new_tokens=16, generation_batch_size=1):
    benchmark = VariedRetrievalBenchmark()
    examples = [benchmark.prepare(row, tokenizer) for row in rows]
    backend = QwenBackend(model, tokenizer, provenance,
                         {"do_sample": False, "max_new_tokens": max_new_tokens, "eos_token_id": tokenizer.eos_token_id},
                         memory_read_scale=read_scale)
    device = next(model.parameters()).device
    previous = read_results(output / "predictions.jsonl", "example_id")
    with timed_operation(output, "generation_with_trace_export") as timing:
        timing["already_completed"] = len(previous)
        timing["planned_questions"] = len(rows)
        with precision_context(device, "fp32"):
            summary = run(backend, benchmark, examples, output,
                          {"manifest_sha256": file_sha256(dataset_manifest or ROOT / "manifest.json")},
                          seed=42, save_traces=True, should_stop=allocation.stopped,
                          generation_batch_size=generation_batch_size)
        timing["cohort_complete"] = summary is not None
    if summary is None:
        return False

    predictions = read_results(output / "predictions.jsonl", "example_id")
    atomic_json(output / "accuracy.json", accuracy_summary(rows, predictions))
    atomic_json(output / "gap-analysis.json", gap_summary(rows, predictions))
    if {row["metadata"]["variant"] for row in rows} == {"original", "remapped", "changed_filler", "missing"}:
        atomic_json(output / "interventions.json", intervention_summary(rows, predictions))
    return True


def audit(model, tokenizer, provenance, output, allocation, trained):
    manifest = json.loads((ROOT / "manifest.json").read_text())
    if json.loads(tokenizer.backend_tokenizer.to_str()) != manifest["tokenizer_backend"]:
        raise ValueError("Evaluation tokenizer differs from dataset generation")

    if tokenizer.special_tokens_map != manifest["special_tokens"]:
        raise ValueError("Evaluation special tokens differ from dataset generation")

    if provenance["precision"] != "fp32" or model.config.execution_precision != "fp32":
        raise ValueError("Varied retrieval requires matched FP32 training and evaluation")

    ensure_manifest(output / "checkpoint.json", provenance)
    cohorts = {name: load_rows(ROOT / f"{name}.jsonl") for name in ("val", "val_diagnostics")}
    if trained:
        cohorts["seen64"] = load_rows(ROOT / "train.jsonl")[:64]
    for name, rows in cohorts.items():
        if not generation(model, tokenizer, provenance, rows, output / name, allocation):
            return False

    if trained:
        for name, rows in (("seen64", cohorts["seen64"]), ("val64", cohorts["val"][:64])):
            if not token_diagnostics(model, rows, output / f"{name}-loss", "loss", allocation):
                return False

        rows = cohorts["val"][:64]
        if not generation(model, tokenizer, provenance, rows, output / "val64-reads-off", allocation, 0.0):
            return False

        full = read_results(output / "val/predictions.jsonl", "example_id")
        enabled = {row["example_id"]: full[row["example_id"]] for row in rows}
        disabled = read_results(output / "val64-reads-off/predictions.jsonl", "example_id")
        atomic_json(output / "reads-on-vs-off.json", paired_comparison(rows, enabled, disabled) | {
            "intervention": "whole-episode memory reads disabled; normal write rules remain enabled"})
    return True


def pipeline(output, phase, arm, job_id, restart, device):
    manifest = check_inputs()
    match = check_recipes() if arm in ARMS else check_recipes(arm)
    recipe = RECIPE_ROOT / f"varied_retrieval_{arm}.yaml"
    config = load_config(recipe)
    train_examples = manifest["files"]["train"]["rows"]
    if phase not in PHASES or train_examples != 2048:
        raise ValueError("Epoch schedule requires the verified 2048-example training split")

    steps = epoch_steps(config, train_examples)
    output.mkdir(parents=True, exist_ok=True)
    ensure_manifest(output / "dataset.json", {"sha256": file_sha256(ROOT / "manifest.json")})
    ensure_manifest(output / "recipe.json", config.to_dict())
    ensure_manifest(output / "match.json", match)
    max_allocations = int(os.environ.get("FWM_MAX_ATTEMPTS", str(MAX_ALLOCATIONS)))
    job_output = output / "jobs" / phase
    job_metadata = allocation_metadata({
        "job_id": job_id, "phase": phase, "max_allocations": max_allocations,
        "allocation_hours": 2, "save_traces": True,
    })
    allocation_id = os.environ.get("FWM_ALLOCATION_ID", str(restart))
    if not allocation_id or any(character not in "abcdefghijklmnopqrstuvwxyz0123456789-" for character in allocation_id):
        raise ValueError("Allocation identity must be a safe lowercase filename component")

    previous_source = os.environ.get("FWM_CONTINUATION_FROM_SOURCE")
    job_path = job_output / "job.json"
    if previous_source and os.environ.get("FWM_EXECUTION_PROVIDER") == "modal" and job_path.exists():
        prior_metadata = json.loads(job_path.read_text())
        scheduling_fields = {"job_id", "max_allocations", "allocation_hours"}
        prior_contract = {key: value for key, value in prior_metadata.items() if key not in scheduling_fields}
        current_contract = {key: value for key, value in job_metadata.items() if key not in scheduling_fields}
        if prior_contract != current_contract:
            raise ValueError("Cloud continuation changed the audit contract")
        ensure_manifest(job_output / f"continuation-{allocation_id}.json", {
            "from_source_sha256": previous_source,
            "previous_allocation": prior_metadata, "current_allocation": job_metadata,
        })
    else:
        ensure_manifest(job_path, job_metadata)
    hardware = {"device": str(device), "torch_version": torch.__version__, "cuda_version": torch.version.cuda}
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        hardware["gpu"] = properties.name
        hardware["total_memory_bytes"] = properties.total_memory
    atomic_json(job_output / f"runtime-attempt-{allocation_id}.json", hardware)
    run_id = f"{output.name}-train"
    checkpoint_root = Path(config.checkpoints.output_dir) / run_id
    retention = os.environ.get("FWM_CHECKPOINT_RETENTION", "snapshots")
    if retention not in ("snapshots", "rolling"):
        raise ValueError("Unknown checkpoint retention policy")
    allocation = Allocation(max_allocations)
    previous = {signum: signal.signal(signum, allocation.signal) for signum in (signal.SIGUSR1, signal.SIGTERM)}
    try:
        if allocation.stopped():
            allocation.finish(False)
        if phase in EPOCH_PHASES:
            epoch = EPOCH_PHASES.index(phase) + 1
            step = steps[epoch - 1]
            checkpoint = checkpoint_root / ("final" if retention == "rolling" else f"step-{step}")
            if epoch > 1:
                prior = json.loads((output / "jobs" / EPOCH_PHASES[epoch - 2] / "complete.json").read_text())
                if not prior.get("complete") or not prior.get("save_traces") or prior.get("step") != steps[epoch - 2]:
                    raise ValueError("Finish the preceding epoch's traced audit before continuing training")

            # Training pauses at the epoch boundary throughout its audit. Under
            # rolling retention, final is stable until that audit has completed.
            if not epoch_checkpoint_ready(checkpoint, step, retention):
                with timed_operation(job_output, "training"):
                    timed_out = run_segment(recipe, run_id, job_id, restart, max_allocations, stop_after_step=step)
                validate_checkpoint(recipe, checkpoint_root / "final", expected_step=step)
                # The trainer temporarily owns SIGUSR1. It can reach the epoch
                # checkpoint during that warning, leaving this outer handler
                # unaware that the allocation has no time for the audit.
                if timed_out:
                    allocation.timed_out = True
            # Reaching the target update can precede its completed validation.
            # Resume that probe before requiring the immutable epoch snapshot.
            if allocation.stopped() and not epoch_checkpoint_ready(checkpoint, step, retention):
                allocation.finish(False)
            if not epoch_checkpoint_ready(checkpoint, step, retention):
                raise ValueError("Epoch checkpoint is missing its completed validation boundary")
            metadata = validate_checkpoint(recipe, checkpoint, expected_step=step)
            atomic_json(job_output / "training.json", {
                "complete": True, "checkpoint": str(checkpoint), "step": step,
                "progress": metadata["progress"],
                "actual_dataset_passes": metadata["progress"]["examples_seen"] / train_examples,
                "successful_examples_per_epoch": train_examples,
                "updates_per_epoch": steps[0],
                "gradient_accumulation_steps": config.training.gradient_accumulation_steps,
                "epoch_basis": "2048 examples in successful updates; skipped updates increase actual data exposure",
            })
            allocation.finish(not allocation.stopped())
            with timed_operation(job_output, "load_checkpoint"):
                tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
                model_config = TaalQwen3Config.from_pretrained(checkpoint)
                model = load_model(str(checkpoint), model_config, dtype=torch.float32).to(device)
            provenance = {
                "checkpoint": str(checkpoint), "checkpoint_sha256": checkpoint_fingerprint(checkpoint),
                "tokenizer": str(checkpoint), "tokenizer_sha256": tokenizer_fingerprint(tokenizer),
                "source_sha256": source_fingerprint(), "precision": model_config.execution_precision,
                "progress": metadata["progress"],
            }
            audit_output = output / "audits" / phase
            try:
                with timed_operation(job_output, "full_epoch_audit") as timing:
                    complete = audit(model, tokenizer, provenance, audit_output, allocation, True)
                    timing["audit_complete"] = complete
            finally:
                del model
                release()
            allocation.finish(complete)
            validation = json.loads((audit_output / "val/accuracy.json").read_text())["strata"]["all"]
            summary = {
                "phase": phase, "checkpoint": str(checkpoint), "step": step,
                "progress": metadata["progress"], "validation": validation,
                "seen": json.loads((audit_output / "seen64/accuracy.json").read_text())["strata"]["all"],
                "interventions": json.loads((audit_output / "val_diagnostics/interventions.json").read_text()),
                "reads_on_vs_off": json.loads((audit_output / "reads-on-vs-off.json").read_text()),
                "test_evaluated": False,
            }
            summary["teacher_forced"] = {}
            for cohort in ("seen64", "val64"):
                losses = json.loads((audit_output / f"{cohort}-loss/summary.json").read_text())
                nll = losses["label_nll"]
                losses["answer_perplexity"] = math.exp(nll) if nll < 700 else None
                summary["teacher_forced"][cohort] = losses
            log_epoch(summary, config, job_output)
            if retention == "rolling":
                retain_best_epoch(checkpoint, summary, os.environ.get("FWM_CHECKPOINT_SYNC_DIR"))
            compare_epochs(output)
        else:
            parity_row = load_rows(ROOT / "val.jsonl")[0]
            for name in ("u_full", "u_sw128"):
                if allocation.stopped():
                    allocation.finish(False)
                model, tokenizer, provenance = load_baseline(name, device, output / name, parity_row, "fp32")
                try:
                    complete = audit(model, tokenizer, provenance, output / name, allocation, False)
                finally:
                    del model
                    release()
                allocation.finish(complete)
        atomic_json(job_output / "complete.json", {
            "complete": True, "save_traces": True, "validation_questions": 512,
            "diagnostic_families": 32, "diagnostic_questions": 128, "test_evaluated": False,
            "step": steps[EPOCH_PHASES.index(phase)] if phase in EPOCH_PHASES else None,
            "generations": 768 if phase in EPOCH_PHASES else 1280,
        })
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--phase", choices=PHASES, required=True)
    parser.add_argument("--arm", choices=CAMPAIGN_ARMS, default="answer_only")
    args = parser.parse_args()
    execution = Execution.current()
    if not torch.cuda.is_available():
        raise ValueError("Expected a CUDA allocation")

    seed_everything(42)
    pipeline(args.output_dir, args.phase, args.arm, execution.job_id, execution.attempt, torch.device("cuda"))


if __name__ == "__main__":
    main()
