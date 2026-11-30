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

from evaluation.storage import atomic_json, ensure_manifest, file_sha256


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

    def __post_init__(self):
        if not re.fullmatch(r"[a-z][a-z0-9-]{2,79}", self.name):
            raise ValueError("Use a descriptive lowercase run name with letters, digits and hyphens")
        for digest in (self.dataset_sha256, self.source_sha256):
            if not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("Run inputs require SHA256 fingerprints")
        if self.suite not in ("single-fact", "fp32"):
            raise ValueError("Expected single-fact or fp32 suite")
        if type(self.attempts) is not int or not 1 <= self.attempts <= 2:
            raise ValueError("Cloud runs allow one or two attempts per stage")
        if not 0.25 <= self.hours <= 8:
            raise ValueError("Each cloud attempt must request between 0.25 and 8 hours")
        if self.hours * self.attempts > 11:
            raise ValueError("The two dependent stages must fit the 24-hour coordinator limit")

    @property
    def phases(self):
        if self.suite == "fp32":
            return ("train", "audit")
        return ("baselines", "acquisition", "narrow", "mixed")

    def plan(self):
        return asdict(self) | {
            "gpu": "A100-40GB", "physical_cpus": 2, "host_ram_gib": 32,
            "phases": list(self.phases), "save_traces": True,
            "maximum_gpu_hours": len(self.phases) * self.hours * self.attempts,
        }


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
    module = "scripts.single_fact" if run.suite == "single-fact" else "scripts.single_fact_precision"
    command = [sys.executable, "-m", module, "--output-dir", f"output/{run.name}", "--phase", phase]
    if run.suite == "single-fact":
        command.append("--defer-comparison")
    return command


def stage_environment(run, phase, attempt):
    if not 0 <= attempt < run.attempts:
        raise ValueError("Cloud attempt budget exhausted")
    environment = dict(os.environ)
    for key in tuple(environment):
        if key.startswith("SLURM_"):
            del environment[key]
    environment.update(
        FWM_EXECUTION_PROVIDER="modal", FWM_JOB_ID=f"{run.name}-{phase}",
        FWM_ATTEMPT=str(attempt), FWM_ALLOCATION_HOURS=str(run.hours),
        FWM_CHECKPOINT_SYNC_DIR="/artifacts",
        WANDB_RUN_ID=hashlib.sha256(f"{run.name}:{phase}".encode()).hexdigest()[:16],
        WANDB_RESUME="allow", WANDB_DIR="/artifacts/wandb",
    )
    return environment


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
