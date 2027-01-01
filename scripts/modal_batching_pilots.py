"""Run one detached, two-hour-capped true-minibatch retrieval pilot, including its audit.

Launch only after the exact uploaded source passes the CUDA batching smoke test.
There is no automatic epoch chaining or promotion to a longer training budget.
"""

from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import modal
import torch
from transformers import AutoTokenizer
import yaml

from architectures.taal.qwen.configuration import TaalQwen3Config
from evaluation.models import load_model as load_evaluation_model
from evaluation.shared.__main__ import tokenizer_fingerprint
from evaluation.storage import atomic_json, ensure_manifest, file_sha256
from scripts.cloud_training import CloudRun, source_fingerprint
from scripts.modal_training import ROOT, artifacts, cache, executions, image, prepare_workspace, volumes
from scripts.modal_run_monitor import last_complete_record
from scripts.retrieval_acquisition import validate_checkpoint
from scripts.retrieval_exposure_audit import Allocation
from scripts.varied_retrieval import timed_operation
from scripts.varied_retrieval_early_audit import early_cohorts, evaluate_cohorts
from scripts.varied_retrieval_preflight import RECIPE_ROOT
from training.checkpoint_storage import checkpoint_metadata, copy_checkpoint, resume_checkpoint
from training.config import load_config
from utils.seed import seed_everything


ARMS = ("slow_cosine", "paired_ga2", "input_rmsnorm")
BATCH_SIZES = (1, 2, 4, 8, 16, 32)
MAX_SECONDS = 2 * 3600
# The observed 24-generation/24-likelihood probe took 18.2 minutes.
# Final audit adds 16 reads-off generations plus model loading/export; reserve
# 40 minutes rather than assuming the old 25-minute allowance is sufficient.
AUDIT_RESERVE_SECONDS = 40 * 60
SAVE_RESERVE_SECONDS = 5 * 60
PREEMPTION_SAVE_SECONDS = 20
app = modal.App(os.environ.get("FWM_BATCH_PILOT_APP", "taal-batched-retrieval-pilots"), include_source=False)


def pilot_recipe(arm, B):
    if arm not in ARMS or type(B) is not int or B not in BATCH_SIZES:
        raise ValueError("Use a selected low-loss arm and a smoke-tested physical batch size")
    recipe = yaml.safe_load((RECIPE_ROOT / f"varied_retrieval_{arm}.yaml").read_text())
    recipe["data"]["batch_size"] = B
    recipe["loss"]["reduction"] = "example_mean"
    recipe["training"]["gradient_checkpointing"] = True
    # Match the planned examples under the LR curve, not optimizer update count.
    # Only LR follows the requested sqrt(batch) heuristic; Adam betas/eps stay fixed.
    recipe["optimizer"]["lr"] *= math.sqrt(B)
    recipe["scheduler"]["final_lr"] *= math.sqrt(B)
    recipe["scheduler"]["warmup_steps"] = max(1, math.ceil(recipe["scheduler"]["warmup_steps"] / B))
    recipe["scheduler"]["schedule_steps"] //= B
    recipe["training"]["max_steps"] //= B
    recipe["training"]["eval_every_steps"] //= B
    recipe["training"]["eval_at_end"] = False
    recipe["checkpoints"]["save_steps"] = [step // B for step in recipe["checkpoints"]["save_steps"]]
    recipe["wandb"]["name"] = f"varied-{arm.replace('_', '-')}-physical-b{B}-two-hour-pilot"
    return recipe


def check_smoke(summary, source_sha256, B):
    if summary.get("source_sha256") != source_sha256 or not summary.get("complete"):
        raise ValueError("Completed smoke acceptance for this launch source is required")
    measured_source = summary.get("measured_source_sha256", summary.get("source_sha256"))
    if measured_source != source_sha256:
        review = summary.get("source_compatibility_review", {})
        reviewed_recipe_change = (review.get("objective_configuration_changed") is True
                                  and review.get("objective_numerical_equivalence_claimed") is False
                                  and review.get("objective_cpu_integration_passed") is True)
        if (summary.get("evidence_kind") != "large_batch_fit_with_inherited_review"
                or review.get("measured_source_sha256") != measured_source
                or review.get("launch_source_sha256") != source_sha256
                or (review.get("controls_only") is not True and not reviewed_recipe_change)
                or review.get("arithmetic_files_unchanged") is not True
                or not review.get("changed_files")
                or set(review["changed_files"]) - {"scripts/modal_binding_learnability.py",
                                                   "scripts/modal_batching_pilots.py", "training/train.py",
                                                   "scripts/modal_checkpoint_snapshot.py"}
                or len(review.get("evidence_sha256", "")) != 64):
            raise ValueError("Different measured source requires reviewed fit compatibility evidence")
    if B >= 8 or summary.get("evidence_kind") == "large_batch_fit_with_inherited_review":
        # Physical-B fit is separate from the reviewed B2 numerical comparison.
        # Do not relabel finite updates as independent B-to-B1 parity evidence.
        if (summary.get("evidence_kind") != "large_batch_fit_with_inherited_review"
                or not summary.get("fit_passed")
                or not summary.get("base_numerical_review_accepted")
                or not summary.get("numerical_files_unchanged")
                or summary.get("completed_required_updates", 0) < 2
                or summary.get("mixed_length_status") != "passed"
                or B not in summary.get("accepted_batch_sizes", [])):
            raise ValueError("Large batch requires finite-update fit, padding coverage and unchanged reviewed numerical code")
        return
    if not summary.get("parity_passed") or B not in summary.get("accepted_batch_sizes", []):
        raise ValueError("This physical batch size has not passed CUDA parity and memory-fit checks")


def materialize_pilot_recipe(output, arm, B):
    settings = pilot_recipe(arm, B)
    recipe = output / "recipe.yaml"
    output.mkdir(parents=True, exist_ok=True)
    if recipe.exists() and yaml.safe_load(recipe.read_text()) != settings:
        raise ValueError(f"Pilot recipe changed: {recipe}")
    # PyYAML reads JSON's 1e-06 as a string; YAML emits 1.0e-06 as a float.
    recipe.write_text(yaml.safe_dump(settings, sort_keys=False))
    load_config(recipe)
    return recipe


def pilot_deadlines(started_unix):
    final = started_unix + MAX_SECONDS
    training = final - AUDIT_RESERVE_SECONDS - SAVE_RESERVE_SECONDS
    return training, final - 60


class TimedAudit(Allocation):
    def __init__(self, deadline):
        super().__init__(max_allocations=1)
        self.deadline = deadline

    def stopped(self):
        return super().stopped() or time.time() >= self.deadline


def stop_training_child(process, grace_seconds):
    """Forward a soft stop, then bound cleanup without swallowing interruption."""
    if process.poll() is not None:
        return False
    process.send_signal(signal.SIGTERM)
    try:
        process.wait(timeout=grace_seconds)
        return False
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        return True


def initial_checkpoint_source(checkpoint, metadata_sha256, run_name):
    if not checkpoint and not metadata_sha256:
        return None
    if not checkpoint or len(metadata_sha256) != 64 or any(c not in "0123456789abcdef" for c in metadata_sha256):
        raise ValueError("Continuation needs an immutable checkpoint path and metadata SHA256")
    source = Path(checkpoint)
    if (not source.parts or source.is_absolute() or ".." in source.parts or source.parts[0] != "checkpoints"
            or source.name in {"current", "best", "final", "recovery"} or source.is_symlink()):
        raise ValueError("Use an immutable named snapshot under checkpoints, not a rolling checkpoint")
    if source.parent == Path("checkpoints") / run_name:
        raise ValueError("Continuation must use a new run name")
    if file_sha256(source / "training_metadata.json") != metadata_sha256:
        raise ValueError("Continuation checkpoint metadata SHA256 mismatch")
    checkpoint_metadata(source)
    return source


def train_until_deadline(recipe, run_name, output, deadline, attempt, initial_checkpoint=None, probe_policy="recipe", stop_after_step=None):
    checkpoint_root = Path("checkpoints") / run_name
    source = resume_checkpoint(checkpoint_root) or initial_checkpoint
    command = [sys.executable, "-m", "training.train", "--config", str(recipe),
               "--checkpoint-retention", "rolling", "--recovery-every-steps", "50",
               "--recovery-every-seconds", "300", "--checkpoint-modal-volume", "taal-runs",
               "--checkpoint-sync-dir", "/artifacts", "--probe-policy", probe_policy]
    if source is not None:
        command.extend(["--resume", str(source)])
    if stop_after_step is not None:
        command.extend(["--stop-after-step", str(stop_after_step)])
    environment = dict(os.environ, CHECKPOINT_RUN_ID=run_name,
                       WANDB_RUN_ID=hashlib.sha256(run_name.encode()).hexdigest()[:16],
                       WANDB_RESUME="allow", WANDB_DIR="/artifacts/wandb",
                       FWM_TRAINING_METRICS=str(output / f"training-metrics-{attempt}.jsonl"),
                       TAAL_TIMING_LOG=str(output / f"memory-timings-{attempt}.jsonl"),
                       TAAL_TIMING_FIRST_BATCH="0", TAAL_TIMING_STEPS="")
    # One child owns training and its checkpoints; the supervisor never writes a
    # checkpoint while that child is alive. TERM asks the trainer to save safely.
    with (output / f"training-{attempt}.log").open("a") as log:
        process = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
        stopped_for_budget = False
        stop_reason = None
        last_step = None
        skipped_at_last_step = 0
        next_health_check = time.time() + 60
        interrupted = None
        forced_kill = False
        try:
            while process.poll() is None:
                if time.time() >= next_health_check:
                    path = output / f"training-metrics-{attempt}.jsonl"
                    record = None
                    if path.exists():
                        with path.open("rb") as metrics_file:
                            metrics_file.seek(max(0, path.stat().st_size - 1024 * 1024))
                            record = last_complete_record(metrics_file.read())
                    metrics = record.get("metrics", {}) if record else {}
                    step = metrics.get("train/step")
                    skipped = metrics.get("train/skipped_updates", 0)
                    if step is not None:
                        if last_step is None or step > last_step:
                            last_step, skipped_at_last_step = step, skipped
                        elif skipped - skipped_at_last_step >= 5:
                            stop_reason = "At least five skipped updates without a successful optimizer update"
                    next_health_check = time.time() + 60
                if time.time() >= deadline or stop_reason:
                    stopped_for_budget = stop_reason is None
                    forced_kill = stop_training_child(process, SAVE_RESERVE_SECONDS)
                    break
                time.sleep(5)
        except BaseException as error:
            interrupted = type(error).__name__
            raise
        finally:
            # Modal preemption has a short cleanup grace period. Leave time for
            # the outer Volume commit; do not wait a minute for the child here.
            forced_kill = stop_training_child(process, PREEMPTION_SAVE_SECONDS) or forced_kill
            atomic_json(output / f"training-exit-{attempt}.json", {
                "returncode": process.returncode,
                "stopped_for_budget": stopped_for_budget,
                "technical_stop_reason": stop_reason,
                "interruption": interrupted,
                "forced_kill": forced_kill,
                "last_observed_step": last_step,
                "final_checkpoint_present": (checkpoint_root / "final" / "training_metadata.json").exists(),
                "checkpoint_note": "Presence is not freshness or validation; recovery validates checkpoint metadata.",
            })
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command)
    return {"stopped_for_budget": stopped_for_budget, "technical_stop_reason": stop_reason,
            "returncode": process.returncode}


def final_audit(recipe, run_name, output, deadline):
    checkpoint = Path("checkpoints") / run_name / "final"
    config = load_config(recipe)
    saved = json.loads((checkpoint / "training_metadata.json").read_text())
    step = saved["progress"]["step"]
    if type(step) is not int or not 0 < step <= config.training.max_steps:
        raise ValueError("Pilot final checkpoint has no valid completed optimizer update")
    metadata = validate_checkpoint(recipe, checkpoint, expected_step=step)
    if metadata["progress"]["examples_seen"] < 64:
        return {"complete": False, "reason": "Fewer than 64 training examples; fixed seen cohort is not fully seen"}
    cohorts, manifest, _ = early_cohorts(config)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    if json.loads(tokenizer.backend_tokenizer.to_str()) != manifest["tokenizer_backend"]:
        raise ValueError("Audit tokenizer differs from the frozen dataset")
    if tokenizer.special_tokens_map != manifest["special_tokens"]:
        raise ValueError("Audit special tokens differ from the frozen dataset")
    model_config = TaalQwen3Config.from_pretrained(checkpoint)
    if model_config.execution_precision != "fp32":
        raise ValueError("Batched pilots and their audits must both use FP32")
    model = load_evaluation_model(str(checkpoint), model_config, dtype=torch.float32).to("cuda")
    provenance = {"checkpoint": str(checkpoint),
                  "checkpoint_sha256": metadata["files"]["model.safetensors"],
                  "tokenizer": str(checkpoint), "tokenizer_sha256": tokenizer_fingerprint(tokenizer),
                  "source_sha256": source_fingerprint(ROOT), "precision": "fp32",
                  "progress": metadata["progress"]}
    allocation = TimedAudit(deadline)
    try:
        with timed_operation(output, "fixed_seen_validation_reads_off_audit"):
            result = evaluate_cohorts(model, tokenizer, provenance, cohorts, output, allocation)
        if result is None:
            return {"complete": False, "reason": "Audit reached its budget; saved rows are partial"}
        summary = {"complete": True, "progress": metadata["progress"], "provenance": provenance,
                   "save_traces": True, "test_evaluated": False, **result}
        atomic_json(output / "summary.json", summary)
        # This audit uses the same validation8 selection population as the
        # periodic probe. Preserve its earliest best checkpoint on tied accuracy.
        best = checkpoint.parent / "best"
        score = summary["val8"]["generation"]["exact_accuracy"]
        prior = json.loads((best / "training_metadata.json").read_text()) if best.exists() else None
        if prior is None or score > prior.get("selection_value", -1):
            copy_checkpoint(checkpoint, best, {"selection_value": score,
                            "selection_scope": "fixed_validation8_pilot_probe",
                            "reason": "best exact match on fixed validation8; earliest wins ties"}, "/artifacts")
        return summary
    finally:
        del model
        torch.cuda.empty_cache()


@app.function(image=image, gpu="A100-40GB", cpu=2, memory=32768, volumes=volumes,
              secrets=[modal.Secret.from_name("taal-wandb")], timeout=MAX_SECONDS, retries=0,
              single_use_containers=True, max_containers=9)
def pilot(request, arm, B, smoke_path, initial_checkpoint="", initial_checkpoint_sha256="", probe_policy="recipe"):
    if probe_policy not in ("recipe", "end-only"):
        raise ValueError("Probe policy must be recipe or end-only")
    run = CloudRun(**request)
    key = f"batched-pilot:{run.name}"
    call_id = modal.current_function_call_id()
    executions.put(key, {"call_id": call_id, "started_unix": time.time(),
                         "source_sha256": run.source_sha256}, skip_if_exists=True)
    owner = executions[key]
    if owner["call_id"] != call_id or owner["source_sha256"] != run.source_sha256:
        raise ValueError("This run already has an owner; refusing duplicate training")
    # Register before loading source/data: startup and preemption gaps count
    # against the same two-hour walltime allowance as the training and audit.
    training_deadline, audit_deadline = pilot_deadlines(owner["started_unix"])
    prepare_workspace(run)
    artifacts.reload()
    smoke = json.loads((Path("/artifacts") / smoke_path).read_text())
    check_smoke(smoke, run.source_sha256, B)
    output = Path("output") / run.name
    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / "summary.json"
    if summary_path.exists():
        completed = json.loads(summary_path.read_text())
        if completed.get("status") == "pilot_finished":
            return completed
    recipe = materialize_pilot_recipe(output, arm, B)
    config = load_config(recipe)
    initial_source = initial_checkpoint_source(initial_checkpoint, initial_checkpoint_sha256, run.name)
    receipt = {"run": request, "arm": arm, "physical_B": B,
               "effective_B": B * config.training.gradient_accumulation_steps,
               "maximum_seconds_including_audit": MAX_SECONDS,
               "checkpoint_slots": ["current", "best", "final"], "checkpoint_every_steps": 50,
               "smoke_path": smoke_path, "smoke_sha256": file_sha256(Path("/artifacts") / smoke_path),
               "save_traces": True, "test_evaluated": False,
               "initial_checkpoint": initial_checkpoint or None,
               "initial_checkpoint_sha256": initial_checkpoint_sha256 or None,
               "probe_policy": probe_policy}
    ensure_manifest(output / "request.json", receipt)
    checkpoint_root = Path("checkpoints") / run.name
    if initial_source is not None and resume_checkpoint(checkpoint_root) is None:
        copy_checkpoint(initial_source, checkpoint_root / "current", {
            "continuation_parent": initial_checkpoint,
            "continuation_parent_metadata_sha256": initial_checkpoint_sha256,
        }, sync_directory="/artifacts", modal_volume="taal-runs")
    # Infrastructure restarts share this original deadline instead of receiving
    # another two-hour allowance. Completed work resumes from current/best/final.
    attempt_file = output / "attempts.json"
    attempts = json.loads(attempt_file.read_text()) if attempt_file.exists() else []
    if len(attempts) >= 2 or time.time() >= audit_deadline:
        raise RuntimeError("Pilot retry or cumulative walltime budget exhausted")
    attempt = len(attempts)
    attempts.append({"attempt": attempt, "started_unix": time.time(), "call_id": call_id})
    atomic_json(attempt_file, attempts)
    artifacts.commit()
    seed_everything(config.training.seed)
    training = {"resumed_only_audit": True}
    try:
        if time.time() < training_deadline:
            training = train_until_deadline(recipe, run.name, output, training_deadline, attempt, initial_source, probe_policy)
        else:
            # A provider restart can arrive after the training deadline and
            # before a graceful final save. Preserve the newest verified state.
            checkpoint_root = Path("checkpoints") / run.name
            source = resume_checkpoint(checkpoint_root)
            if source is None:
                raise RuntimeError("No durable checkpoint survived the pilot interruption")
            if source != checkpoint_root / "final":
                copy_checkpoint(source, checkpoint_root / "final", sync_directory="/artifacts")
        artifacts.commit()
        result = final_audit(recipe, run.name, output / "audit", audit_deadline)
        summary = {"request": receipt, "training": training, "audit": result,
                   "wall_seconds": time.time() - owner["started_unix"],
                   "status": "pilot_finished" if result["complete"] else "partial_audit",
                   "automatic_continuation": False}
        atomic_json(output / "summary.json", summary)
        return summary
    finally:
        artifacts.commit()
        cache.commit()


@app.local_entrypoint()
def main(arm: str = "slow_cosine", batch_size: int = 2, run_name: str = "",
         smoke_path: str = "", launch: bool = False,
         initial_checkpoint: str = "", initial_checkpoint_sha256: str = "", probe_policy: str = "recipe"):
    recipe = pilot_recipe(arm, batch_size)
    run_name = run_name or f"varied-{arm.replace('_', '-')}-b{batch_size}-pilot-20261201"
    run = CloudRun(run_name, file_sha256(ROOT / "data/varied_retrieval/manifest.json"),
                   source_fingerprint(ROOT), "varied-answer-only", 2, 1)
    plan = {"run": asdict(run), "physical_B": batch_size,
            "effective_B": batch_size * recipe["training"]["gradient_accumulation_steps"],
            "maximum_gpu_hours": 2, "audit_included": True, "automatic_continuation": False,
            "recipe": recipe, "smoke_path": smoke_path,
            "initial_checkpoint": initial_checkpoint or None,
            "initial_checkpoint_sha256": initial_checkpoint_sha256 or None,
            "probe_policy": probe_policy}
    print(json.dumps(plan, indent=2), flush=True)
    if not launch:
        return
    if not smoke_path or Path(smoke_path).is_absolute() or ".." in Path(smoke_path).parts:
        raise ValueError("Supply the verified smoke summary path relative to the artifact Volume")
    call = pilot.spawn(asdict(run), arm, batch_size, smoke_path, initial_checkpoint, initial_checkpoint_sha256, probe_policy)
    print(f"BATCH_PILOT_CALL {call.object_id}", flush=True)
    print(json.dumps(call.get(), indent=2), flush=True)
