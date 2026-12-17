"""Modal jobs: use `modal run --detach -m scripts.modal_training`; launch requires --launch.

Long campaigns use a separately deployed, source-versioned app. Deploy with
FWM_MODAL_APP_NAME=taal-campaign-<revision> modal deploy -m scripts.modal_training,
then supply --deployed-app with --suite varied-campaign. Each dispatcher waits
for one bounded GPU allocation and durably spawns its successor.
"""

from dataclasses import asdict
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import time

import modal

from evaluation.storage import atomic_json, file_sha256
from scripts.cloud_training import (
    ARTIFACT_VOLUME, CACHE_VOLUME, DATASET_VOLUME, EXECUTION_DICT, SOURCE_DIRECTORIES,
    WANDB_SECRET, CloudRun, completed_stage, excluded_source, execute_stage,
    campaign_directory, campaign_progress, reserve_attempt, reserve_campaign_attempt, source_fingerprint,
)
from scripts.single_fact import compare
from scripts.single_fact_preflight import check_inputs, check_precision_recipe
from scripts.varied_retrieval_preflight import check_inputs as check_varied_inputs, check_recipes


ROOT = Path(__file__).resolve().parents[1]
app = modal.App(os.environ.get("FWM_MODAL_APP_NAME", "taal-training"), include_source=False)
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
    dataset = Path("/datasets") / run.dataset_kind / run.dataset_sha256
    if file_sha256(dataset / "manifest.json") != run.dataset_sha256:
        raise ValueError("Dataset manifest differs from the run")
    uploaded = json.loads((dataset / "upload.json").read_text())
    if uploaded.get("verified") is not True or uploaded.get("dataset_sha256") != run.dataset_sha256:
        raise ValueError("Dataset upload is incomplete")
    data_path = f"data/{run.dataset_kind.replace('-', '_')}"
    for name, target in (("checkpoints", Path("/artifacts/checkpoints")),
                         ("output", Path("/artifacts/output")),
                         (data_path, dataset)):
        if name != data_path:
            target.mkdir(parents=True, exist_ok=True)
        link = ROOT / name
        if link.is_symlink() and link.resolve() == target.resolve():
            continue
        if link.exists() or link.is_symlink():
            raise ValueError(f"Unexpected existing workspace path: {link}")
        link.symlink_to(target, target_is_directory=True)
    Path("/artifacts/wandb").mkdir(exist_ok=True)
    if run.dataset_kind == "varied-retrieval":
        check_varied_inputs()
        check_recipes(run.recipe_arm) if run.suite == "varied-campaign" else check_recipes()
    else:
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
        for phase in run.phases:
            wait_for_stage(stage_call(run, phase))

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


def campaign_cancelled(run):
    return bool(executions.get(f"cancel:{run.name}"))


def require_terminal_call(call_id):
    if not call_id:
        return
    try:
        modal.FunctionCall.from_id(call_id).get(timeout=0)
    except TimeoutError:
        raise RuntimeError(f"Previous execution is still active: {call_id}") from None
    except (modal.exception.FunctionTimeoutError, modal.exception.OutputExpiredError,
            modal.exception.InternalFailure, modal.exception.RemoteError, modal.exception.InputCancellation):
        # These are returned terminal results, not transport failures.
        return
    except Exception as error:
        # Remote user exceptions carry Modal's serialized traceback. Network/auth
        # errors do not establish that an older writer has stopped.
        if hasattr(error, "__line_cache__"):
            return
        raise RuntimeError(f"Could not verify that previous execution stopped: {call_id}") from error


def register_campaign(run):
    request = asdict(run)
    key = f"campaign-request:{run.name}:{run.source_sha256}"
    receipt = Path("output") / run.name / "cloud" / run.source_sha256 / "request.json"
    existing = executions.get(key)
    if existing is not None:
        if existing != request:
            raise ValueError("This campaign revision already has different settings")
        # Recover a preemption between the dictionary reservation and volume commit.
        if not receipt.exists():
            atomic_json(receipt, {"request": request, "recovered_registration": True})
            artifacts.commit()
        active_source = executions.get(f"campaign-source:{run.name}")
        if active_source in (None, run.continuation_from_source, run.source_sha256):
            executions[f"campaign-source:{run.name}"] = run.source_sha256
        return

    previous_source = executions.get(f"campaign-source:{run.name}")
    previous_request = None
    if previous_source:
        previous_request = executions[f"campaign-request:{run.name}:{previous_source}"]
    else:
        previous_request = executions.get(f"request:{run.name}")
        if previous_request:
            previous_source = previous_request["source_sha256"]

    if previous_request is not None:
        if run.continuation_from_source != previous_source:
            raise ValueError("Existing run requires an explicit continuation from its exact source revision")
        previous_arm = previous_request.get("recipe_arm")
        if previous_arm is None:
            previous_arm = {"varied-answer-only": "answer_only", "varied-answer-eos": "answer_eos"}.get(previous_request["suite"])
        if previous_request["dataset_sha256"] != run.dataset_sha256 or previous_arm != run.recipe_arm:
            raise ValueError("Source continuation cannot change dataset or scientific recipe arm")
        active = executions.get(f"campaign-active:{run.name}") or {}
        for call_id in (active.get("worker"), active.get("dispatcher"), executions.get(f"coordinator:{run.name}")):
            require_terminal_call(call_id)
        for phase in run.phases:
            require_terminal_call(executions.get(f"call:{run.name}:{phase}"))
    elif run.continuation_from_source is not None:
        raise ValueError("No previous run matches the requested source continuation")

    executions.put(key, request, skip_if_exists=True)
    if executions[key] != request:
        raise ValueError("Campaign request raced with different settings")
    atomic_json(receipt, {"request": request, "previous_request": previous_request, "registered_unix": time.time()})
    artifacts.commit()
    executions[f"campaign-source:{run.name}"] = run.source_sha256


@app.function(image=image, gpu="A100-40GB", cpu=2, memory=32768,
              volumes=volumes, secrets=[modal.Secret.from_name(WANDB_SECRET)],
              timeout=24 * 3600, retries=0, single_use_containers=True)
def run_campaign_allocation(request, phase, allocation):
    run = CloudRun(**request)
    if run.suite != "varied-campaign" or phase not in run.phases or type(allocation) is not int or allocation < 0:
        raise ValueError("Expected a campaign phase and nonnegative allocation index")
    call_id = modal.current_function_call_id()
    identity = f"{run.name}:{run.source_sha256}:{phase}:{allocation}"
    key = f"campaign-owner:{identity}"
    executions.put(key, call_id, skip_if_exists=True)
    if executions[key] != call_id:
        return {"existing_call": executions[key]}
    if campaign_cancelled(run) or executions.get(f"campaign-source:{run.name}") != run.source_sha256:
        return {"cancelled": True}

    prepare_workspace(run)
    if campaign_cancelled(run):
        return {"cancelled": True}
    directory = campaign_directory(run, phase, allocation)
    receipt = directory / "result.json"
    if receipt.exists():
        return json.loads(receipt.read_text())
    if completed_stage(run, phase):
        result = {"complete": True, "phase": phase, "allocation": allocation}
        atomic_json(receipt, result)
        artifacts.commit()
        return result

    attempt = reserve_campaign_attempt(directory, run, phase, allocation, call_id)
    subprocess.run(["sync", "/artifacts"], check=True)
    before = campaign_progress(run, phase)
    print(f"CAMPAIGN_ALLOCATION name={run.name} phase={phase} allocation={allocation} failure_attempt={attempt} call_id={call_id}", flush=True)
    started = time.perf_counter()
    try:
        code = execute_stage(run, phase, allocation)
        after = campaign_progress(run, phase)
        complete = completed_stage(run, phase)
        if code == 0 and not complete:
            raise RuntimeError("Allocation exited without its verified completion receipt")
        if not complete and after == before:
            raise RuntimeError("Allocation made no durable training or audit progress; refusing blind continuation")
        result = {"complete": complete, "phase": phase, "allocation": allocation,
                  "before": before, "after": after, "source_sha256": run.source_sha256,
                  "wall_seconds": time.perf_counter() - started, "call_id": call_id}
        atomic_json(receipt, result)
    except BaseException as error:
        atomic_json(directory / f"failure-{attempt}.json", {"error_type": type(error).__name__, "error": str(error),
                    "call_id": call_id, "before": before, "wall_seconds": time.perf_counter() - started})
        artifacts.commit()
        raise
    artifacts.commit()
    cache.commit()
    return result


def campaign_worker_call(run, phase, allocation):
    key = f"campaign-call:{run.name}:{run.source_sha256}:{phase}:{allocation}"
    call_id = executions.get(key)
    if call_id:
        call = modal.FunctionCall.from_id(call_id)
        # Reconstructed Modal handles are lazy. A restarted dispatcher records
        # object_id before get(), so hydrate it without creating another worker.
        call.hydrate()
        return call
    call = run_campaign_allocation.spawn(asdict(run), phase, allocation)
    executions[key] = call.object_id
    return call


@app.function(image=image, cpu=0.25, memory=2048, volumes=volumes,
              timeout=24 * 3600, retries=0, single_use_containers=True)
def campaign_dispatch(request, phase="", allocation=0):
    run = CloudRun(**request)
    if run.suite != "varied-campaign":
        raise ValueError("Expected the durable campaign suite")
    call_id = modal.current_function_call_id()
    identity = f"{run.name}:{run.source_sha256}:{phase or 'start'}:{allocation}"
    owner_key = f"campaign-dispatch-owner:{identity}"
    executions.put(owner_key, call_id, skip_if_exists=True)
    if executions[owner_key] != call_id:
        return {"existing_call": executions[owner_key]}
    if campaign_cancelled(run):
        return {"cancelled": True, "run": run.name}
    prepare_workspace(run)
    register_campaign(run)
    if executions.get(f"campaign-source:{run.name}") != run.source_sha256:
        return {"superseded": True, "run": run.name}
    if not phase:
        phase = next((candidate for candidate in run.phases if not completed_stage(run, candidate)), "")
    if not phase:
        atomic_json(Path("output") / run.name / "complete.json", {"complete": True, "save_traces": True, "request": request})
        artifacts.commit()
        return {"complete": True, "run": run.name}

    if campaign_cancelled(run):
        return {"cancelled": True, "run": run.name}
    worker = campaign_worker_call(run, phase, allocation)
    executions[f"campaign-active:{run.name}"] = {"dispatcher": call_id, "worker": worker.object_id,
                                                 "phase": phase, "allocation": allocation, "source_sha256": run.source_sha256}
    print(f"CAMPAIGN_DISPATCH name={run.name} phase={phase} allocation={allocation} dispatcher={call_id} worker={worker.object_id}", flush=True)
    result = worker.get()
    while "existing_call" in result:
        result = modal.FunctionCall.from_id(result["existing_call"]).get()
    artifacts.reload()
    if result.get("cancelled") or campaign_cancelled(run):
        return {"cancelled": True, "run": run.name}
    next_phase, next_allocation = phase, allocation + 1
    if result.get("complete"):
        if not completed_stage(run, phase):
            raise RuntimeError("Worker completion is missing its durable trace receipt")
        index = run.phases.index(phase) + 1
        if index == len(run.phases):
            atomic_json(Path("output") / run.name / "complete.json", {"complete": True, "save_traces": True, "request": request})
            artifacts.commit()
            return {"complete": True, "run": run.name}
        next_phase, next_allocation = run.phases[index], 0

    # Persist the intended handoff first. A preemption can replay this dispatcher;
    # the next dispatcher's ownership key prevents duplicate training writers.
    directory = campaign_directory(run, phase, allocation)
    atomic_json(directory / "handoff.json", {"phase": next_phase, "allocation": next_allocation,
                                            "previous_worker": worker.object_id, "source_sha256": run.source_sha256})
    artifacts.commit()
    if campaign_cancelled(run):
        return {"cancelled": True, "run": run.name}
    key = f"campaign-dispatch-call:{run.name}:{run.source_sha256}:{next_phase}:{next_allocation}"
    next_id = executions.get(key)
    if not next_id:
        next_call = campaign_dispatch.spawn(request, next_phase, next_allocation)
        next_id = next_call.object_id
        executions[key] = next_id
    atomic_json(directory / "submitted.json", {"next_dispatcher": next_id, "phase": next_phase, "allocation": next_allocation})
    artifacts.commit()
    print(f"CAMPAIGN_CONTINUATION name={run.name} call_id={next_id} phase={next_phase} allocation={next_allocation}", flush=True)
    return {"continued": True, "next_dispatcher": next_id, "phase": next_phase, "allocation": next_allocation}


@app.local_entrypoint()
def main(run_name: str, suite: str = "single-fact", hours: float = 0,
         attempts: int = 2, launch: bool = False, recipe_arm: str = "", deployed_app: str = "",
         continuation_from_source: str = ""):
    dataset = "varied_retrieval" if suite.startswith("varied-") else "single_fact"
    if dataset == "varied_retrieval":
        check_varied_inputs()
        check_recipes(recipe_arm) if suite == "varied-campaign" else check_recipes()
    else:
        check_inputs()
    if suite == "fp32":
        check_precision_recipe()
    if hours == 0:
        hours = 3 if suite in ("varied-answer-only", "varied-answer-eos", "varied-campaign") else 4
    run = CloudRun(run_name, file_sha256(ROOT / f"data/{dataset}/manifest.json"),
                   source_fingerprint(ROOT), suite, hours, attempts, recipe_arm or None, continuation_from_source or None)
    print(json.dumps(run.plan(), indent=2))
    if not launch:
        print("Plan only. Add --launch to start paid compute; use modal run --detach to survive laptop shutdown.")
        return
    if suite == "varied-campaign":
        if not deployed_app:
            raise ValueError("Long campaigns require --deployed-app pointing to an immutable source-versioned deployment")
        dispatcher = modal.Function.from_name(deployed_app, "campaign_dispatch")
        call = dispatcher.spawn(asdict(run))
        print(json.dumps({"submitted": True, "detached": True, "call_id": call.object_id,
                          "deployment": deployed_app, "request": asdict(run),
                          "cancel_control": f"{EXECUTION_DICT}:cancel:{run.name}"}), flush=True)
        return
    print(run_experiment.remote(asdict(run)))
