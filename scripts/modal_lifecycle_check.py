"""Small CPU-only restart/disconnection check. Never allocates a GPU."""

import json
from pathlib import Path
import re
import subprocess
import time

import modal


app = modal.App("taal-lifecycle-check", include_source=False)
artifacts = modal.Volume.from_name("taal-runs")


@app.function(cpu=0.125, memory=128, timeout=180, retries=1,
              volumes={"/artifacts": artifacts}, single_use_containers=True)
def check(name, seconds=10):
    if not re.fullmatch(r"[a-z][a-z0-9-]{2,79}", name) or not 5 <= seconds <= 60:
        raise ValueError("Use a descriptive name and 5–60 seconds")
    directory = Path("/artifacts/lifecycle-checks") / name
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "state.json"
    state = {"completed_steps": 0, "starts": 0}
    if path.exists():
        state = json.loads(path.read_text())
    state["starts"] += 1
    for step in range(state["completed_steps"] + 1, seconds + 1):
        time.sleep(1)
        state["completed_steps"] = step
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state))
        temporary.replace(path)
        subprocess.run(["sync", "/artifacts"], check=True)
        print(json.dumps(state), flush=True)
        if step == 3 and state["starts"] == 1:
            raise RuntimeError("Deliberate interruption after durable step 3; retry must resume at step 4")
    receipt = {"complete": True, "cpu_only": True, "injected_failure": True,
               "actual_platform_preemption": False, **state}
    (directory / "complete.json").write_text(json.dumps(receipt))
    artifacts.commit()
    return receipt


@app.local_entrypoint()
def main(name: str, seconds: int = 10):
    call = check.spawn(name, seconds)
    print(f"LIFECYCLE_CALL_ID={call.object_id}", flush=True)
    print(call.get())
