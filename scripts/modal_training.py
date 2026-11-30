"""Run existing single-fact experiments on Modal; launch requires --launch."""

from dataclasses import asdict
from functools import partial
import json
from pathlib import Path
import subprocess

import modal

from evaluation.storage import atomic_json, file_sha256
from scripts.cloud_training import (
    ARTIFACT_VOLUME, CACHE_VOLUME, DATASET_VOLUME, EXECUTION_DICT, SOURCE_DIRECTORIES,
    WANDB_SECRET, CloudRun, completed_stage, excluded_source, execute_stage,
    reserve_attempt, source_fingerprint,
)
from scripts.single_fact import compare
from scripts.single_fact_preflight import check_inputs, check_precision_recipe


ROOT = Path(__file__).resolve().parents[1]
app = modal.App("taal-training", include_source=False)
datasets = modal.Volume.from_name(DATASET_VOLUME)
artifacts = modal.Volume.from_name(ARTIFACT_VOLUME)
cache = modal.Volume.from_name(CACHE_VOLUME)
executions = modal.Dict.from_name(EXECUTION_DICT)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync(str(ROOT), groups=["cloud"], extra_options="--no-default-groups")
    .env({"PYTHONPATH": "/app", "HF_HOME": "/cache/huggingface",
          "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "2"})
    .workdir("/app")
)
for directory in SOURCE_DIRECTORIES:
    # Modal passes paths relative to each uploaded directory.
    ignore = partial(excluded_source, root=ROOT / directory)
    image = image.add_local_dir(ROOT / directory, f"/app/{directory}", ignore=ignore)
for filename in ("pyproject.toml", "uv.lock"):
    image = image.add_local_file(ROOT / filename, f"/app/{filename}")

volumes = {"/datasets": datasets.with_mount_options(read_only=True),
           "/artifacts": artifacts, "/cache": cache}


def prepare_workspace(run):
    if source_fingerprint(ROOT) != run.source_sha256:
        raise ValueError("Uploaded source differs from the approved run")
    dataset = Path("/datasets/single-fact") / run.dataset_sha256
    if file_sha256(dataset / "manifest.json") != run.dataset_sha256:
        raise ValueError("Dataset manifest differs from the run")
    uploaded = json.loads((dataset / "upload.json").read_text())
    if uploaded.get("verified") is not True or uploaded.get("dataset_sha256") != run.dataset_sha256:
        raise ValueError("Dataset upload is incomplete")
    for name, target in (("checkpoints", Path("/artifacts/checkpoints")),
                         ("output", Path("/artifacts/output")),
                         ("data/single_fact", dataset)):
        if name != "data/single_fact":
            target.mkdir(parents=True, exist_ok=True)
        link = ROOT / name
        if link.is_symlink() and link.resolve() == target:
            continue
        if link.exists() or link.is_symlink():
            raise ValueError(f"Unexpected existing workspace path: {link}")
        link.symlink_to(target, target_is_directory=True)
    Path("/artifacts/wandb").mkdir(exist_ok=True)
    check_inputs()
    if run.suite == "fp32":
        check_precision_recipe()


@app.function(image=image, gpu="A100-40GB", cpu=2, memory=32768,
              volumes=volumes, secrets=[modal.Secret.from_name(WANDB_SECRET)],
              timeout=24 * 3600, retries=0, single_use_containers=True)
def run_stage(request, phase):
    run = CloudRun(**request)
    if phase not in run.phases:
        raise ValueError("Unknown experiment phase")
    call_id = modal.current_function_call_id()
    key = f"owner:{run.name}:{phase}"
    executions.put(key, call_id, skip_if_exists=True)
    owner = executions[key]
    if owner != call_id:
        # A retried coordinator attaches to the original worker instead of writing twice.
        return {"existing_call": owner}

    prepare_workspace(run)
    if completed_stage(run, phase):
        return {"complete": True, "phase": phase}
    ledger = Path("output") / run.name / "jobs" / phase / "cloud-attempts.json"
    while True:
        attempt = reserve_attempt(ledger, run, phase, call_id)
        subprocess.run(["sync", "/artifacts"], check=True)
        print(f"MODAL_STAGE name={run.name} phase={phase} attempt={attempt + 1}/{run.attempts}", flush=True)
        try:
            code = execute_stage(run, phase, attempt)
            if code == 0 and not completed_stage(run, phase):
                raise RuntimeError("Stage exited without its verified completion receipt")
        except BaseException:
            artifacts.commit()
            raise
        attempts = json.loads(ledger.read_text())
        attempts[attempt]["status"] = "complete" if code == 0 else "interrupted"
        atomic_json(ledger, attempts)
        artifacts.commit()
        cache.commit()
        if code == 0:
            return {"complete": True, "phase": phase}


def stage_call(run, phase):
    key = f"call:{run.name}:{phase}"
    call_id = executions.get(key)
    if call_id is not None:
        return modal.FunctionCall.from_id(call_id)
    call = run_stage.spawn(asdict(run), phase)
    executions[key] = call.object_id
    return call


def wait_for_stage(call):
    result = call.get()
    while "existing_call" in result:
        result = modal.FunctionCall.from_id(result["existing_call"]).get()
    if result.get("complete") is not True:
        raise RuntimeError(f"Stage did not complete: {result}")


@app.function(image=image, cpu=0.25, memory=2048, volumes=volumes,
              timeout=24 * 3600, retries=0, single_use_containers=True)
def run_experiment(request):
    run = CloudRun(**request)
    key = f"request:{run.name}"
    executions.put(key, request, skip_if_exists=True)
    if executions[key] != request:
        raise ValueError("Run name already belongs to different settings; use a new name")
    owner_key = f"coordinator:{run.name}"
    call_id = modal.current_function_call_id()
    executions.put(owner_key, call_id, skip_if_exists=True)
    if executions[owner_key] != call_id:
        return modal.FunctionCall.from_id(executions[owner_key]).get()

    prepare_workspace(run)
    if run.suite == "single-fact":
        baseline = stage_call(run, "baselines")
        wait_for_stage(stage_call(run, "acquisition"))
        narrow = stage_call(run, "narrow")
        mixed = stage_call(run, "mixed")
        for call in (baseline, narrow, mixed):
            wait_for_stage(call)
    else:
        wait_for_stage(stage_call(run, "train"))
        wait_for_stage(stage_call(run, "audit"))

    artifacts.reload()
    for phase in run.phases:
        if not completed_stage(run, phase):
            raise RuntimeError(f"Missing completion receipt for {phase}")
    output = Path("output") / run.name
    if run.suite == "single-fact":
        compare(output)
    atomic_json(output / "complete.json", {"complete": True, "save_traces": True, "request": request})
    artifacts.commit()
    return {"complete": True, "output": str(output)}


@app.local_entrypoint()
def main(run_name: str, suite: str = "single-fact", hours: float = 4,
         attempts: int = 2, launch: bool = False):
    check_inputs()
    if suite == "fp32":
        check_precision_recipe()
    run = CloudRun(run_name, file_sha256(ROOT / "data/single_fact/manifest.json"),
                   source_fingerprint(ROOT), suite, hours, attempts)
    print(json.dumps(run.plan(), indent=2))
    if not launch:
        print("Plan only. Add --launch to start paid compute; use modal run --detach to survive laptop shutdown.")
        return
    print(run_experiment.remote(asdict(run)))
