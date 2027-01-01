"""Portable inputs, commands and bounded execution for Modal training stages."""

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from evaluation.storage import atomic_json, ensure_manifest, file_sha256


EPOCH_STEPS = (2048, 4096, 6144)
EPOCH_PHASES = tuple(f"epoch-{epoch}" for epoch in range(1, len(EPOCH_STEPS) + 1))
SOURCE_DIRECTORIES = ("architectures", "data", "evaluation", "inference", "scripts", "training", "utils")
DATASET_VOLUME = "taal-datasets"
ARTIFACT_VOLUME = "taal-runs"
CACHE_VOLUME = "taal-model-cache"
EXECUTION_DICT = "taal-executions"
WANDB_SECRET = "taal-wandb"


@dataclass(frozen=True)
class CloudRun:
    name: str
    dataset_sha256: str
    source_sha256: str
    suite: str = "single-fact"
    hours: float = 4
    attempts: int = 2
    recipe_arm: str | None = None
    continuation_from_source: str | None = None

    def __post_init__(self):
        if not re.fullmatch(r"[a-z][a-z0-9-]{2,79}", self.name):
            raise ValueError("Use a descriptive lowercase run name with letters, digits and hyphens")
        for digest in (self.dataset_sha256, self.source_sha256):
            if not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("Run inputs require SHA256 fingerprints")
        if self.suite not in ("single-fact", "fp32", "varied-answer-only", "varied-answer-eos", "varied-baselines", "varied-campaign"):
            raise ValueError("Unknown cloud experiment suite")
        if self.suite == "varied-campaign":
            if self.recipe_arm not in ("answer_only", "answer_eos", "lr6e4", "paired_ga2", "input_rmsnorm", "slow_cosine"):
                raise ValueError("Campaign requires a named varied-retrieval recipe arm")
        elif self.recipe_arm is not None or self.continuation_from_source is not None:
            raise ValueError("Recipe selection and explicit source continuation require varied-campaign")
        if self.continuation_from_source is not None:
            if not re.fullmatch(r"[0-9a-f]{64}", self.continuation_from_source):
                raise ValueError("Continuation requires the previous source SHA256")
            if self.continuation_from_source == self.source_sha256:
                raise ValueError("Same-source retries do not need a source continuation")
        if type(self.attempts) is not int or not 1 <= self.attempts <= 2:
            raise ValueError("Cloud runs allow one or two attempts per stage")
        if not 0.25 <= self.hours <= 8:
            raise ValueError("Each cloud attempt must request between 0.25 and 8 hours")
        sequential_phases = len(self.phases)
        if self.suite == "single-fact":
            sequential_phases = 2
        if self.suite != "varied-campaign" and sequential_phases * self.hours * self.attempts > 22:
            raise ValueError("Dependent stages need a maximum of 22 hours, leaving coordinator startup headroom")

    @property
    def phases(self):
        if self.suite == "varied-baselines":
            return ("baselines",)
        if self.suite.startswith("varied-"):
            return EPOCH_PHASES
        if self.suite != "single-fact":
            return ("train", "audit")
        return ("baselines", "acquisition", "narrow", "mixed")

    @property
    def dataset_kind(self):
        return "varied-retrieval" if self.suite.startswith("varied-") else "single-fact"

    def plan(self):
        plan = asdict(self) | {
            "gpu": "A100-40GB", "physical_cpus": 2, "host_ram_gib": 32,
            "phases": list(self.phases), "save_traces": True,
            "maximum_gpu_hours": len(self.phases) * self.hours * self.attempts,
            "checkpoint_retention": "rolling",
            "checkpoint_every_optimizer_steps": 50,
            "checkpoint_slots": ["current", "best", "final"],
        }
        if self.suite == "varied-campaign":
            from training.config import load_config
            from scripts.varied_retrieval_preflight import RECIPE_ROOT, epoch_steps

            config = load_config(RECIPE_ROOT / f"varied_retrieval_{self.recipe_arm}.yaml")
            plan.update(
                maximum_gpu_hours=None,
                allocation_hours=self.hours,
                failure_attempts_per_allocation=self.attempts,
                continuation="durable asynchronous allocations until the finite recipe and epoch audits complete",
                epoch_steps=list(epoch_steps(config)),
                successful_supervised_examples=config.training.max_steps * config.training.gradient_accumulation_steps,
            )
        if self.suite in ("varied-answer-only", "varied-answer-eos"):
            plan["epoch_steps"] = list(EPOCH_STEPS)
            plan["evaluation_per_epoch"] = {
                "validation": 512, "seen": 64, "diagnostic_variants": 128, "reads_off": 64,
                "teacher_forced_loss_rows": 128, "test_evaluated": False,
            }
        return plan


def excluded_source(path, root=None):
    path = Path(path)
    if root is not None:
        path = root / path
    if path.is_symlink() or "__pycache__" in path.parts:
        return True
    return path.is_file() and path.suffix not in (".py", ".yaml", ".yml")


def source_fingerprint(root):
    root = Path(root)
    files = [root / "pyproject.toml", root / "uv.lock"]
    for directory in SOURCE_DIRECTORIES:
        for path in (root / directory).rglob("*"):
            if path.is_file() and not excluded_source(path):
                files.append(path)
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(b"\0")
        digest.update(file_sha256(path).encode())
    return digest.hexdigest()


def stage_command(run, phase):
    if phase not in run.phases:
        raise ValueError(f"Unexpected phase {phase} for {run.suite}")
    if run.suite.startswith("varied-"):
        arm = run.recipe_arm if run.suite == "varied-campaign" else "answer_eos" if run.suite == "varied-answer-eos" else "answer_only"
        return [sys.executable, "-m", "scripts.varied_retrieval", "--output-dir", f"output/{run.name}",
                "--phase", phase, "--arm", arm]

    module = "scripts.single_fact" if run.suite == "single-fact" else "scripts.single_fact_precision"
    command = [sys.executable, "-m", module, "--output-dir", f"output/{run.name}", "--phase", phase]
    if run.suite == "single-fact":
        command.append("--defer-comparison")
    return command


def stage_environment(run, phase, attempt):
    if attempt < 0 or (run.suite != "varied-campaign" and attempt >= run.attempts):
        raise ValueError("Cloud attempt budget exhausted")
    environment = dict(os.environ)
    for key in tuple(environment):
        if key.startswith("SLURM_"):
            del environment[key]
    environment.update(
        FWM_EXECUTION_PROVIDER="modal", FWM_JOB_ID=f"{run.name}-{phase}",
        FWM_ATTEMPT=str(attempt), FWM_ALLOCATION_HOURS=str(run.hours),
        FWM_MAX_ATTEMPTS="0" if run.suite == "varied-campaign" else str(run.attempts),
        FWM_CHECKPOINT_SYNC_DIR="/artifacts",
        FWM_CHECKPOINT_RETENTION="rolling",
        WANDB_RUN_ID=hashlib.sha256(f"{run.name}:{phase}".encode()).hexdigest()[:16],
        WANDB_RESUME="allow", WANDB_DIR="/artifacts/wandb",
    )
    if run.suite.startswith("varied-") and phase in EPOCH_PHASES:
        directory = f"/artifacts/output/{run.name}/jobs/{phase}"
        allocation_id = f"{run.source_sha256[:12]}-{phase}-{attempt}" if run.suite == "varied-campaign" else str(attempt)
        environment.update(
            WANDB_RUN_ID=hashlib.sha256(f"{run.name}:train".encode()).hexdigest()[:16],
            FWM_TRAINING_METRICS=f"{directory}/training-metrics-attempt-{allocation_id}.jsonl",
            TAAL_TIMING_FIRST_BATCH="1",
            TAAL_TIMING_LOG=f"{directory}/memory-timings-attempt-{allocation_id}.jsonl",
        )
        if run.suite == "varied-campaign":
            environment["FWM_ALLOCATION_ID"] = allocation_id
            environment["TAAL_TIMING_STEPS"] = "4,16"
            if run.continuation_from_source:
                environment["FWM_CONTINUATION_FROM_SOURCE"] = run.continuation_from_source
    return environment


def campaign_directory(run, phase, allocation, root=Path("output")):
    return root / run.name / "cloud" / run.source_sha256 / phase / f"allocation-{allocation}"


def reserve_campaign_attempt(directory, run, phase, allocation, call_id):
    """Bound infrastructure replays separately from productive walltime continuations."""
    ensure_manifest(directory / "request.json", asdict(run) | {"phase": phase, "allocation": allocation})
    path = directory / "attempts.json"
    attempts = json.loads(path.read_text()) if path.exists() else []
    if len(attempts) >= run.attempts:
        raise RuntimeError("Allocation failure/preemption attempts exhausted; inspect saved artifacts")
    attempts.append({"attempt": len(attempts), "call_id": call_id, "started_unix": time.time()})
    atomic_json(path, attempts)
    return len(attempts) - 1


def campaign_progress(run, phase, root=Path(".")):
    """Cheap progress markers; checkpoint integrity is checked by the training loader."""
    step = 0
    for name in ("final", "current", "recovery"):
        path = root / "checkpoints" / f"{run.name}-train" / name / "training_metadata.json"
        if path.exists():
            step = max(step, json.loads(path.read_text())["progress"]["step"])
    records = 0
    directories = (root / "output" / run.name / "audits" / phase,
                   root / "checkpoints" / f"{run.name}-train" / "probes")
    for directory in directories:
        for path in directory.rglob("*.jsonl"):
            if path.name not in ("predictions.jsonl", "records.jsonl"):
                continue
            with path.open("rb") as stream:
                records += sum(bool(line.strip()) for line in stream)
    return {"step": step, "result_rows": records}


def reserve_attempt(path, run, phase, call_id):
    path = Path(path)
    ensure_manifest(path.parent / "cloud-request.json", run.plan() | {"phase": phase})
    attempts = []
    if path.exists():
        attempts = json.loads(path.read_text())
    if len(attempts) >= run.attempts:
        raise RuntimeError("Cloud attempt budget exhausted; inspect artifacts before restarting")

    # Reserve before starting so a hard preemption also consumes an attempt.
    attempt = len(attempts)
    attempts.append({"attempt": attempt, "call_id": call_id, "status": "started"})
    atomic_json(path, attempts)
    return attempt


def execute_stage(run, phase, attempt):
    process = subprocess.Popen(stage_command(run, phase), env=stage_environment(run, phase, attempt),
                               start_new_session=True)
    try:
        try:
            code = process.wait(timeout=run.hours * 3600 - 300)
        except subprocess.TimeoutExpired:
            # Match Slurm's warning; the experiment forwards a safe stop to its trainer.
            process.send_signal(signal.SIGUSR1)
            code = process.wait(timeout=300)
        if code not in (0, 75):
            raise subprocess.CalledProcessError(code, process.args)
        return code
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def completed_stage(run, phase, root=Path("output")):
    path = root / run.name / "jobs" / phase / "complete.json"
    if not path.exists():
        return False
    receipt = json.loads(path.read_text())
    if receipt.get("complete") is not True or receipt.get("save_traces") is not True:
        raise ValueError(f"Invalid completion receipt: {path}")
    return True
