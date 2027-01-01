"""Read-only local Modal monitor; emits events without agents, messages or job mutations.

Run detached with ``nohup uv run --group cloud python -m scripts.modal_run_monitor
--targets targets.json --output-dir output/modal-monitor > monitor.log 2>&1 &``.
Targets are [{"name": "descriptive-run", "call_id": "fc-...", "output": "output/run"}].
Use --once for an immediate check. Only committed Volume artifacts are observable.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path, PurePosixPath
import time

import modal

from evaluation.storage import append_result, atomic_json, ensure_manifest
from scripts.cloud_training import ARTIFACT_VOLUME


STARTUP_INTERVAL = 300
STABLE_INTERVAL = 600
STALL_SECONDS = 20 * 60
TERMINAL = {"completed", "failed", "cancelled"}
METRIC_KEYS = {
    "train/step", "train/epoch", "train/examples_seen", "train/tokens_seen",
    "train/supervised_tokens_seen", "train/loss", "train/objective_nll",
    "train/backward_objective_mean", "train/answer_nll", "train/skipped_updates",
    "train/nan_losses", "train/infinite_losses", "train/nan_gradients", "train/infinite_gradients",
    "train/tokens_per_second", "train/examples_per_update", "train/padding_fraction",
    "train/prompt_loss", "train/answer_eos_loss", "train/prompt_prediction_count",
    "optimizer/lr", "optimizer/grad_norm", "optimizer/memory_grad_norm", "optimizer/gate_grad_norm",
    "gpu/peak_memory_gib", "gpu/current_allocated_gib", "gpu/peak_reserved_gib",
    "timing/update_wall_s_excluding_probes_checkpoints", "timing/probe_wall_s",
    "train/probe_greedy_accuracy", "val/probe_greedy_accuracy",
    "train/probe_answer_and_eos_nll", "val/probe_answer_and_eos_nll",
}


def load_targets(path):
    targets = json.loads(Path(path).read_text())
    if not isinstance(targets, list) or not targets:
        raise ValueError("Targets must be a nonempty JSON list")
    for target in targets:
        if not isinstance(target, dict) or set(target) != {"name", "call_id", "output"}:
            raise ValueError("Each target needs exactly name, call_id and output")
        if not all(isinstance(value, str) and value for value in target.values()):
            raise ValueError("Target values must be nonempty strings")
        output = PurePosixPath(target["output"])
        if output.is_absolute() or ".." in output.parts or output.parts[0] != "output":
            raise ValueError("Target output must be relative to the artifact Volume under output/")
        if not target["call_id"].startswith("fc-"):
            raise ValueError("Expected a Modal function call ID")
    for key in ("name", "call_id", "output"):
        if len({target[key] for target in targets}) != len(targets):
            raise ValueError(f"Targets must have unique {key}")
    return targets


def has_remote_traceback(error):
    if hasattr(error, "__line_cache__"):
        return True
    traceback = error.__traceback__
    while traceback is not None:
        if traceback.tb_frame.f_code.co_filename.startswith("<ta-"):
            return True
        traceback = traceback.tb_next
    return False


def call_status(call):
    try:
        result = call.get(timeout=0)
        return {"status": "completed", "return_status": result.get("status") if isinstance(result, dict) else None}
    except modal.exception.InputCancellation as error:
        return {"status": "cancelled", "error": str(error)[:600]}
    except modal.exception.FunctionTimeoutError as error:
        return {"status": "failed", "error_type": type(error).__name__, "error": str(error)[:600]}
    except (TimeoutError, modal.exception.TimeoutError) as error:
        if not has_remote_traceback(error):
            return {"status": "running"}
        return {"status": "failed", "error_type": type(error).__name__, "error": str(error)[:600]}
    except Exception as error:
        remote = has_remote_traceback(error) or isinstance(error, (
            modal.exception.RemoteError, modal.exception.InternalFailure,
        ))
        return {"status": "failed" if remote else "unknown", "error_type": type(error).__name__,
                "error": str(error)[:600]}


def last_complete_record(contents):
    # Ignore a partially flushed final line, NUL padding, or malformed records.
    for line in contents.split(b"\n")[:-1][::-1]:
        if not line.strip() or b"\x00" in line:
            continue
        try:
            row = json.loads(line)
            if isinstance(row, dict):
                return row
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
    return None


def read_artifact(volume, path, jsonl=False):
    contents = b""
    try:
        for block in volume.read_file(path):
            contents += block
            if jsonl:
                contents = contents[-1024 * 1024:]
            elif len(contents) > 8 * 1024 * 1024:
                raise ValueError("Monitor only reads compact JSON artifacts")
    except (FileNotFoundError, modal.exception.NotFoundError):
        return None
    if jsonl:
        return last_complete_record(contents)
    if not contents.strip() or b"\x00" in contents:
        return None
    try:
        value = json.loads(contents)
        return value if isinstance(value, dict) else None
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None


def finite_scalar(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def collect_target(target, volume, call_factory=modal.FunctionCall.from_id):
    status = dict(target)
    try:
        status.update(call_status(call_factory(target["call_id"])))
    except Exception as error:
        status.update(status="unknown", error_type=type(error).__name__, error=str(error)[:600])
    errors = []

    def read(relative, jsonl=False):
        try:
            return read_artifact(volume, f"{target['output']}/{relative}", jsonl)
        except Exception as error:
            errors.append({"path": relative, "error_type": type(error).__name__, "error": str(error)[:300]})
            return None

    records = [read(f"training-metrics-{attempt}.jsonl", True) for attempt in range(3)]
    records = [record for record in records if record and isinstance(record.get("metrics"), dict)]
    record = max(records, key=lambda row: row.get("timestamp_unix")
                 if finite_scalar(row.get("timestamp_unix")) else 0, default={})
    metrics = {key: value for key, value in record.get("metrics", {}).items()
               if key in METRIC_KEYS and finite_scalar(value)}
    status["metrics"] = metrics
    status["metric_timestamp_unix"] = record.get("timestamp_unix")
    summary = read("summary.json")
    if summary:
        status["summary"] = {key: summary[key] for key in ("status", "wall_seconds", "training") if key in summary}
        audit = summary.get("audit", {})
        status["audit_complete"] = audit.get("complete") if isinstance(audit, dict) else None
    status["audit_results"] = {}
    for cohort in ("seen16", "val8", "seen16-reads-off"):
        accuracy = read(f"audit/{cohort}/accuracy.json")
        if accuracy:
            status["audit_results"][cohort] = accuracy.get("strata", {}).get("all", accuracy)
    audit_started = bool(status["audit_results"]) or read("audit/seen16/manifest.json") is not None
    status["phase"] = "audit" if audit_started else "training" if metrics else "startup"
    status["artifact_errors"] = errors
    return status


def update_observation(current, previous, now):
    previous = previous or {}
    step = current["metrics"].get("train/step")
    previous_step = previous.get("metrics", {}).get("train/step")
    advancing = finite_scalar(step) and (not finite_scalar(previous_step) or step > previous_step)
    current["last_advance_unix"] = now if advancing else previous.get("last_advance_unix", now)
    healthy = current["status"] == "running" and not current["artifact_errors"]
    current["healthy_advancing_snapshots"] = (
        previous.get("healthy_advancing_snapshots", 0) + int(advancing) if healthy else 0
    )
    stalled = (healthy and current["phase"] == "training"
               and now - current["last_advance_unix"] >= STALL_SECONDS)
    current["stalled"] = stalled
    if stalled:
        current["healthy_advancing_snapshots"] = 0
    events = []
    if current["status"] in TERMINAL and current["status"] != previous.get("status"):
        events.append({"kind": "completion" if current["status"] == "completed" else "failure",
                       "status": current["status"], "error": current.get("error"),
                       "audit_complete": current.get("audit_complete")})
    if stalled and not previous.get("stalled"):
        events.append({"kind": "stall", "step": step,
                       "detail": "No advancing committed training metrics for at least 20 minutes; this does not prove the GPU is hung"})
    previous_audits = previous.get("audit_results", {})
    for cohort, result in current["audit_results"].items():
        if result != previous_audits.get(cohort):
            events.append({"kind": "audit_result", "cohort": cohort, "result": result})
    current["observed_unix"] = now
    return current, [{"name": current["name"], "call_id": current["call_id"], "observed_unix": now, **event}
                     for event in events]


def poll_targets(targets, volume, previous=None, now=None, call_factory=modal.FunctionCall.from_id):
    now = time.time() if now is None else now
    previous = previous or {}
    active = [target for target in targets if previous.get(target["name"], {}).get("status") not in TERMINAL]
    refreshed = {}
    with ThreadPoolExecutor(max_workers=min(6, len(targets))) as pool:
        for observation in pool.map(lambda target: collect_target(target, volume, call_factory), active):
            refreshed[observation["name"]] = observation
    observed = [refreshed.get(target["name"], dict(previous.get(target["name"], {}))) for target in targets]
    states, events = [], []
    for current in observed:
        state, new_events = update_observation(current, previous.get(current["name"]), now)
        states.append(state)
        events.extend(new_events)
    active = [state for state in states if state["status"] not in TERMINAL]
    stable = bool(active) and all(state["healthy_advancing_snapshots"] >= 2 for state in active)
    return {"observed_unix": now, "all_terminal": not active,
            "next_poll_seconds": STABLE_INTERVAL if stable else STARTUP_INTERVAL, "targets": states}, events


def monitor(targets, output_dir, once=False, max_hours=6, volume=None):
    if not 0 < max_hours <= 6:
        raise ValueError("Monitor duration must be greater than zero and no more than six hours")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("status.jsonl", "events.jsonl"):
        (output_dir / name).touch(exist_ok=True)
    ensure_manifest(output_dir / "targets.json", {"targets": targets})
    latest_path = output_dir / "latest_status.json"
    previous_snapshot = json.loads(latest_path.read_text()) if latest_path.exists() else {}
    started = previous_snapshot.get("monitor_started_unix", time.time())
    deadline = started + max_hours * 3600
    volume = modal.Volume.from_name(ARTIFACT_VOLUME) if volume is None else volume
    previous = {row["name"]: row for row in previous_snapshot.get("targets", [])}
    while once or time.time() < deadline:
        snapshot, events = poll_targets(targets, volume, previous)
        snapshot.update(monitor_started_unix=started, monitor_deadline_unix=deadline,
                        artifact_visibility="Committed Volume data only; no container input or changes")
        if snapshot["all_terminal"]:
            snapshot["monitor_exit_reason"] = "all_terminal"
        elif once:
            snapshot["monitor_exit_reason"] = "one_shot"
        atomic_json(latest_path, snapshot)
        append_result(output_dir / "status.jsonl", snapshot)
        for event in events:
            append_result(output_dir / "events.jsonl", event)
            print(json.dumps(event, allow_nan=False), flush=True)
        if once or snapshot["all_terminal"]:
            return snapshot
        previous = {row["name"]: row for row in snapshot["targets"]}
        remaining = deadline - time.time()
        if remaining > 0:
            time.sleep(min(snapshot["next_poll_seconds"], remaining))
    latest = json.loads(latest_path.read_text()) if latest_path.exists() else {}
    latest.update(monitor_exit_reason="six_hour_cap", monitor_stopped_unix=time.time())
    atomic_json(latest_path, latest)
    return latest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--max-hours", type=float, default=6)
    args = parser.parse_args()
    monitor(load_targets(args.targets), args.output_dir, args.once, args.max_hours)


if __name__ == "__main__":
    main()
