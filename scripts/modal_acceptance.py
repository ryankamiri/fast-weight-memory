"""Measure real maximum-length FP32 backward on a selected campaign GPU.

GPU selection happens before Modal evaluates the function decorator. For an L4:
FWM_ACCEPTANCE_GPU=L4 uv run --group cloud modal run --detach -m scripts.modal_acceptance --launch
Omit the environment variable to use A100-40GB. This does not change training jobs.
"""

from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import time

import modal
import torch

from evaluation.storage import append_result, atomic_json, file_sha256
from scripts.cloud_training import CloudRun, source_fingerprint
from scripts.modal_training import ROOT, artifacts, cache, image, prepare_workspace, volumes
from training.config import load_config
from training.engine import forward_batch
from training.optimization import clip_training_gradients
from training.train import configure_trainable_parameters, initialize_taal_gates, load_model
from utils.precision import precision_context
from utils.seed import seed_everything


ACCEPTANCE_GPU = os.environ.get("FWM_ACCEPTANCE_GPU", "A100-40GB")
if ACCEPTANCE_GPU not in ("A100-40GB", "L4"):
    raise ValueError("FWM_ACCEPTANCE_GPU must be A100-40GB or L4")

app = modal.App("taal-max-length-acceptance", include_source=False)


def acceptance_rows(rows):
    ordered = sorted(rows, key=lambda row: len(row["input_ids"]))
    # The longest example checks fit; repeat the median to distinguish cold cost.
    return [ordered[-1], ordered[len(ordered) // 2], ordered[len(ordered) // 2]]


def measure_backward(model, row, config, device):
    batch = {name: torch.tensor([row[name]], device=device) for name in ("input_ids", "labels")}
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    with precision_context(device, "fp32") as precision:
        output = forward_batch(model, batch, config.loss)
        loss = output.loss
        loss_value = float(loss.detach())
        torch.cuda.synchronize(device)
        forward_seconds = time.perf_counter() - started
        if not math.isfinite(loss_value):
            raise ValueError("Acceptance loss is non-finite")
        del output
        backward_started = time.perf_counter()
        loss.backward()
        torch.cuda.synchronize(device)
        backward_seconds = time.perf_counter() - backward_started
        clipping = clip_training_gradients(model, config)
        if not math.isfinite(clipping.total_norm):
            raise ValueError("Acceptance outer gradient is non-finite")
        if any(parameter.grad is not None for parameter in model.parameters() if not parameter.requires_grad):
            raise ValueError("Frozen Qwen parameters received gradients")
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        nonzero = sum(int(parameter.grad is not None and bool(parameter.grad.count_nonzero())) for parameter in trainable)
        if nonzero == 0:
            raise ValueError("No trainable parameter received a nonzero gradient")
    return {
        "example_id": row["example_id"], "input_tokens": len(row["input_ids"]),
        "objective_loss": loss_value, "gradient_norm_before_clip": clipping.total_norm,
        "nonzero_gradient_tensors": nonzero, "trainable_tensors": len(trainable),
        "forward_seconds": forward_seconds, "backward_seconds": backward_seconds,
        "wall_seconds": time.perf_counter() - started,
        "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30,
        "precision": precision,
    }


@app.function(image=image, env={"FWM_ACCEPTANCE_GPU": ACCEPTANCE_GPU}, gpu=ACCEPTANCE_GPU, cpu=2, memory=32768,
              volumes=volumes, timeout=1800, retries=0, single_use_containers=True)
def accept(request, requested_gpu: str = ACCEPTANCE_GPU):
    if requested_gpu != ACCEPTANCE_GPU:
        raise ValueError("Acceptance request GPU differs from the deployed GPU selection")
    run = CloudRun(**request)
    prepare_workspace(run)
    output = Path("output") / run.name
    output.mkdir(parents=True, exist_ok=True)
    config = load_config("training/configs/taal/varied_retrieval_answer_only.yaml")
    device = torch.device("cuda")
    seed_everything(config.training.seed)
    model = load_model(config).to(device)
    initialize_taal_gates(model, config.training.initial_taal_gate)
    configure_trainable_parameters(model, config.training.trainable_parameters)
    model.train()
    rows = [json.loads(line) for line in Path("data/varied_retrieval/train.jsonl").read_text().splitlines()]
    summary = {"request": request, "requested_gpu": requested_gpu,
               "gpu": torch.cuda.get_device_name(device),
               "gpu_total_gib": torch.cuda.get_device_properties(device).total_memory / 2**30,
               "torch": torch.__version__, "cuda": torch.version.cuda,
               "optimizer_updates": 0, "measurements": [], "complete": False}
    try:
        for index, row in enumerate(acceptance_rows(rows)):
            measured = measure_backward(model, row, config, device)
            measured["sample"] = index
            summary["measurements"].append(measured)
            append_result(output / "measurements.jsonl", measured)
            artifacts.commit()
            print(json.dumps(measured), flush=True)
        summary["complete"] = True
    finally:
        atomic_json(output / "summary.json", summary)
        artifacts.commit()
        cache.commit()
    return summary


@app.local_entrypoint()
def main(run_name: str = "", launch: bool = False):
    if not run_name:
        run_name = f"varied-fp32-max-length-{ACCEPTANCE_GPU.lower()}-acceptance-20261130"
    run = CloudRun(run_name, file_sha256(ROOT / "data/varied_retrieval/manifest.json"),
                   source_fingerprint(ROOT), "varied-answer-only", 0.5, 1)
    if not launch:
        print(json.dumps({**asdict(run), "requested_gpu": ACCEPTANCE_GPU,
                          "physical_cpus": 2, "host_ram_gib": 32,
                          "maximum_gpu_hours": 0.5, "optimizer_updates": 0,
                          "samples": ["longest", "median", "median"]}, indent=2))
        return
    call = accept.spawn(asdict(run), ACCEPTANCE_GPU)
    print(f"ACCEPTANCE_CALL {call.object_id}", flush=True)
    print(json.dumps(call.get(), indent=2))
