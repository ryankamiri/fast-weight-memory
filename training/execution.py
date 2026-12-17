"""Execution identity and interruption policy shared by Slurm and cloud workers."""

from dataclasses import dataclass
import os
import subprocess


@dataclass(frozen=True)
class Execution:
    provider: str
    job_id: str
    attempt: int
    hours: float

    @classmethod
    def current(cls, job_id=None, attempt=None):
        provider = os.environ.get("FWM_EXECUTION_PROVIDER", "slurm")
        if provider not in ("slurm", "modal"):
            raise ValueError(f"Unknown execution provider: {provider}")

        if job_id is None:
            name = "SLURM_JOB_ID" if provider == "slurm" else "FWM_JOB_ID"
            job_id = os.environ[name]
        if attempt is None:
            name = "SLURM_RESTART_COUNT" if provider == "slurm" else "FWM_ATTEMPT"
            attempt = int(os.environ.get(name, "0"))
        if not job_id or (provider == "slurm" and not job_id.isdigit()):
            raise ValueError("Expected a valid execution job ID")
        if attempt < 0:
            raise ValueError("Execution attempt must be nonnegative")

        hours = 2.0
        if provider == "modal":
            hours = float(os.environ["FWM_ALLOCATION_HOURS"])
        if not 0 < hours <= 24:
            raise ValueError("Execution hours must be within (0, 24]")

        return cls(provider, job_id, attempt, hours)

    def resume_later(self, max_attempts):
        # Cloud campaigns finish at their configured training/evaluation budget.
        # Zero leaves planned time slices uncapped; infrastructure retries are
        # separately bounded by the cloud supervisor. Slurm keeps its limit.
        if max_attempts < 0 or (max_attempts == 0 and self.provider != "modal"):
            raise ValueError("Only Modal campaigns support uncapped planned allocations")
        if max_attempts and self.attempt >= max_attempts - 1:
            raise RuntimeError(f"{max_attempts} allocations exhausted; inspect saved progress")

        if self.provider == "slurm":
            subprocess.run(["scontrol", "requeue", self.job_id], check=True, timeout=60)
        # The Modal supervisor handles this exit code; model failures have other codes.
        raise SystemExit(75)


def allocation_metadata(metadata):
    if os.environ.get("FWM_EXECUTION_PROVIDER") != "modal":
        return metadata

    execution = Execution.current()
    result = dict(metadata, provider="modal")
    for key in ("hours_per_allocation", "allocation_hours"):
        if key in result:
            result[key] = execution.hours
    return result
