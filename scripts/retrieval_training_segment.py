"""Run one allocation of a resumable acquisition job; release audits only at budget."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

from training.config import load_config
from training.execution import Execution
from training.checkpoint_storage import resume_checkpoint


def checkpoint_progress(checkpoint):
    metadata = json.loads((checkpoint / "training_metadata.json").read_text())
    if not (checkpoint / "trainer_state.pt").is_file():
        raise ValueError("Continuation requires a full trainer checkpoint")
    return metadata


def finish_segment(checkpoint, previous_step, target_step, timed_out, restart_count, max_allocations=6):
    metadata = checkpoint_progress(checkpoint)
    step = metadata["progress"]["step"]
    if step == target_step:
        return "complete"
    if step > target_step or step <= previous_step:
        raise ValueError("Training did not make valid forward progress")
    if not timed_out or metadata["reason"] != "signal":
        raise ValueError("Incomplete training without the allocation warning; refusing success")
    if max_allocations < 0 or (max_allocations == 0 and os.environ.get("FWM_EXECUTION_PROVIDER") != "modal"):
        raise ValueError("Only Modal campaigns support uncapped planned allocations")
    if max_allocations and restart_count >= max_allocations - 1:
        raise ValueError(f"{max_allocations} allocations exhausted; inspect progress before continuing")
    return "requeue"


def run_segment(config_path, run_id, job_id, restart_count, max_allocations=6, stop_after_step=None):
    config = load_config(config_path)
    target_step = config.training.max_steps if stop_after_step is None else stop_after_step
    if type(target_step) is not int or not 1 <= target_step <= config.training.max_steps:
        raise ValueError("Segment target must be within the training update budget")

    checkpoint = Path(config.checkpoints.output_dir) / run_id / "final"
    previous_step = 0
    command = [sys.executable, "-m", "training.train", "--config", str(config_path)]
    if stop_after_step is not None:
        command.extend(["--stop-after-step", str(stop_after_step)])
    if os.environ.get("FWM_EXECUTION_PROVIDER") == "modal":
        command.extend(["--recovery-every-steps", "50"])
    retention = os.environ.get("FWM_CHECKPOINT_RETENTION", "snapshots")
    if retention not in ("snapshots", "rolling"):
        raise ValueError("Unknown checkpoint retention policy")
    command.extend(["--checkpoint-retention", retention])
    sync_directory = os.environ.get("FWM_CHECKPOINT_SYNC_DIR")
    if sync_directory:
        command.extend(["--checkpoint-sync-dir", sync_directory])
    source = resume_checkpoint(checkpoint.parent)
    if source is not None:
        previous_step = checkpoint_progress(source)["progress"]["step"]
        command.extend(["--resume", str(source)])
    elif restart_count:
        raise ValueError("Restarted job has no final checkpoint; refusing a fresh run")

    # USR1 is the walltime warning. TERM is cancellation and must never restart a job.
    timed_out = False
    cancelled = False
    process = None

    def forward_signal(signum, frame):
        nonlocal timed_out, cancelled
        if signum == signal.SIGUSR1:
            timed_out = True
        else:
            cancelled = True
        if process is not None and process.poll() is None:
            process.send_signal(signal.SIGTERM)

    prior_usr1 = signal.signal(signal.SIGUSR1, forward_signal)
    prior_term = signal.signal(signal.SIGTERM, forward_signal)
    try:
        if cancelled or timed_out:
            raise RuntimeError("Allocation interrupted before trainer startup")
        environment = dict(os.environ, CHECKPOINT_RUN_ID=run_id)
        print(f"RETRIEVAL_SEGMENT job={job_id} restart={restart_count} resume_step={previous_step} target={target_step}", flush=True)
        process = subprocess.Popen(command, env=environment)
        if cancelled or timed_out:
            process.send_signal(signal.SIGTERM)
        returncode = process.wait()
        if returncode:
            raise subprocess.CalledProcessError(returncode, command)
        if cancelled:
            raise RuntimeError("Training cancelled; no automatic continuation")
        action = finish_segment(checkpoint, previous_step, target_step, timed_out, restart_count, max_allocations)
        print(f"RETRIEVAL_SEGMENT action={action}", flush=True)
        if action == "requeue":
            # Requeue the still-running job: afterok remains blocked on this same ID.
            # Exit nonzero if Slurm rejects it; never turn an incomplete run into success.
            Execution.current(job_id, restart_count).resume_later(max_allocations)
        return timed_out
    finally:
        signal.signal(signal.SIGUSR1, prior_usr1)
        signal.signal(signal.SIGTERM, prior_term)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    execution = Execution.current()
    run_segment(args.config, args.run_id, execution.job_id, execution.attempt)


if __name__ == "__main__":
    main()
