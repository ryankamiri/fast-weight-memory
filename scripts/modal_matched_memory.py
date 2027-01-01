"""Bounded fresh-memory comparison and frozen presentation confirmation on Modal."""

import copy
from dataclasses import fields, is_dataclass
import gc
import json
import os
import shutil
import time
from pathlib import Path

import modal
import torch
import yaml
from transformers import AutoTokenizer

from architectures.taal.qwen.configuration import TaalQwen3Config
from architectures.taal.layer import TaalLayer
from data.dataloader import create_dataloader
from evaluation.models import load_model as load_evaluation_model
from evaluation.shared.backends import QwenBackend
from evaluation.shared.benchmarks import RulerBenchmark
from evaluation.shared.runner import run as evaluate_examples
from evaluation.storage import atomic_json, file_sha256, read_results
from scripts.cloud_training import CloudRun
from scripts.modal_batching_pilots import initial_checkpoint_source, train_until_deadline
from scripts.modal_ruler_initialization import verify_backbone
from scripts.modal_ruler_numeric import audit
from scripts.modal_training import artifacts, cache, executions, image, prepare_workspace, volumes
from scripts.retrieval_parallel_audit import load_baseline
from training.checkpoint_storage import checkpoint_metadata, copy_checkpoint
from training.checkpoints import ModelCheckpoints
from training.config import load_config
from training.engine import Progress, build_scheduler
from training.optimization import build_optimizer
from training.resume import TrainingState
from training.train import configure_trainable_parameters, initialize_taal_gates, load_model
from utils.precision import precision_context
from utils.seed import seed_everything

app = modal.App(os.environ.get("FWM_MODAL_APP_NAME", "taal-matched-memory"), include_source=False)
ARMS = {"taal": "memory", "static": "static", "gated-delta": "gated_delta"}
MODES = ("best", "best-off", "u_full", "u_sw128", *ARMS)
DESIGN = "presentation-matched-memory-v1"
HEALTH_FIELDS = ("skipped_updates", "nan_losses", "nan_gradients", "infinite_losses", "infinite_gradients")


def checked_manifest(dataset, digest, tokenizer):
    dataset = Path(dataset)
    if file_sha256(dataset / "manifest.json") != digest:
        raise ValueError("Dataset manifest changed")
    manifest = json.loads((dataset / "manifest.json").read_text())
    if manifest["design_version"] != DESIGN or manifest["config"]["kv_window"] != 128:
        raise ValueError("Wrong frozen confirmation protocol")
    if (manifest["tokenizer_backend"] != json.loads(tokenizer.backend_tokenizer.to_str())
            or manifest["special_tokens"] != tokenizer.special_tokens_map):
        raise ValueError("Tokenizer changed")
    return manifest


def checked_rows(dataset, manifest, split, expected):
    path = Path(dataset) / f"{split}.jsonl"
    if file_sha256(path) != manifest["files"][split]["sha256"]:
        raise ValueError("Dataset split changed: " + split)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != expected or len({r["example_id"] for r in rows}) != expected:
        raise ValueError("Incomplete or duplicate " + split)
    return rows


def prepare_training_data(dataset, manifest, output):
    """Do not copy or open the final test/cohorts in a training process."""
    destination = output / "dataset"
    destination.mkdir(parents=True, exist_ok=True)
    rows = {s: checked_rows(dataset, manifest, s, n) for s, n in (("train", 128), ("val", 32))}
    for name in ("manifest.json", "train.jsonl", "val.jsonl"):
        shutil.copy2(Path(dataset) / name, destination / name)
    return rows


def recipe_settings(parent, dataset, name, arm, steps=128):
    if arm not in ARMS or steps not in (2, 128):
        raise ValueError("Unknown arm or unbounded training")
    settings = copy.deepcopy(checkpoint_metadata(parent)["training_config"])
    settings["loss"].pop("objective", None)
    settings["model"].update(adapter_type=ARMS[arm], num_persistent_tokens=0,
        working_memory_size=128, memory_chunk_size=8, execution_precision="fp32")
    reference_config = TaalQwen3Config.from_pretrained(parent, local_files_only=True)
    reference_config.num_persistent_tokens = 0
    reference_layer = TaalLayer(reference_config.taal_layer_config())
    reference_count = sum(p.numel() for p in reference_layer.parameters())
    settings["model"]["static_adapter_width"] = max(1, round((reference_count - 1) / (2 * reference_config.hidden_size)))
    del reference_layer
    settings["data"].update(dataset_id=str(dataset), manifest_path=str(dataset / "manifest.json"),
        split_files={s: str(dataset / f"{s}.jsonl") for s in ("train", "val")},
        seq_len=1152, preserve_order=True, batch_size=4)
    settings["loss"].update(eos_weight=1.0, prompt_weight=0.0)
    settings["training"].update(max_steps=steps, initialize_from_checkpoint=None,
        initial_taal_gate=0.05, gradient_accumulation_steps=1, trainable_parameters="taal_only",
        early_stop_val_loss=None, early_stop_accuracy_metric=None,
        eval_every_steps=128, eval_at_end=False, save_traces=True)
    settings["optimizer"]["lr"] = 0.0003
    settings["scheduler"].update(warmup_steps=0, schedule_steps=128, final_lr=0.0003)
    settings["validation"].update(probe_families=8, probe_max_new_tokens=16, memory_read_scales=[1.0])
    settings["checkpoints"].update(output_dir="checkpoints", save_steps=[], save_best=True,
        save_final=True, save_training_state=True)
    settings["wandb"]["name"] = name
    return settings


def initialize_fresh(parent, dataset, output, name, arm, steps=128):
    recipe = output / "recipe.yaml"
    recipe.write_text(yaml.safe_dump(recipe_settings(parent, dataset, name, arm, steps), sort_keys=False))
    config = load_config(recipe)
    seed_everything(config.training.seed)
    model = load_model(config)
    initialize_taal_gates(model, config.training.initial_taal_gate)
    parameters = configure_trainable_parameters(model, "taal_only")
    backbone = verify_backbone(model, parent)
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    loader = create_dataloader(config.data, config.data.train, config.loss, True, config.training.seed)
    if len(loader.dataset.rows) != 128 or optimizer.state:
        raise ValueError("Wrong training exposure or inherited optimizer")
    tokenizer = AutoTokenizer.from_pretrained(parent, local_files_only=True)
    state = TrainingState(optimizer, scheduler, loader)
    checkpoints = ModelCheckpoints(config, name, state, tokenizer)
    checkpoints.directory = output / "initial"
    checkpoints.save(model, Progress(), "current", reason="Fresh matched branch, frozen pretrained Qwen")
    atomic_json(output / "initialization.json", {"arm": arm, "backbone": backbone,
        "trainable_parameters": sum(p.numel() for p in parameters),
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "optimizer_state_entries": len(optimizer.state), "persistent_tokens": 0,
        "starting_step": 0, "memory_width": config.model.memory_dim,
        "scope": "Same host/data/exposure; not equal parameter count or equal FLOPs."})
    initial = checkpoints.directory / "current"
    checkpoint_metadata(initial)
    del model, parameters, optimizer, scheduler, loader, state, checkpoints
    gc.collect()
    return recipe, initial


def healthy_final(path, steps=128):
    metadata = checkpoint_metadata(path)
    if metadata["progress"]["step"] != steps or any(metadata["progress"][k] for k in HEALTH_FIELDS):
        raise ValueError("Training incomplete or unhealthy; final evaluation blocked")
    return metadata


def memory_state_summary(state):
    """Snapshot statistics only, not token attribution or Titans write gradients."""
    layers = {}
    for index, memory in state.memory_states.items():
        tensors = {}
        def visit(value, name):
            if isinstance(value, torch.Tensor):
                if not torch.isfinite(value).all():
                    raise ValueError("Nonfinite episodic state")
                tensors[name] = {"shape": list(value.shape), "bytes": value.numel() * value.element_size(),
                    "norm": value.detach().float().norm().item()}
            elif is_dataclass(value):
                for field in fields(value):
                    visit(getattr(value, field.name), name + "." + field.name)
            elif isinstance(value, dict):
                for key, child in value.items():
                    visit(child, name + "." + str(key))
            elif isinstance(value, (list, tuple)):
                for key, child in enumerate(value):
                    visit(child, name + "." + str(key))
        visit(memory, "memory")
        layers[str(index)] = tensors
    return {"scope": "One prompt-end memory snapshot; excludes attention KV and parameters",
        "layers": layers, "memory_tensor_bytes": sum(v["bytes"] for layer in layers.values() for v in layer.values())}


def claim(request, role, hours):
    allocation = CloudRun(**request)
    if allocation.hours != hours or allocation.attempts != 1:
        raise ValueError("Unexpected allocation cap")
    if not executions.put("matched-memory:" + role + ":" + allocation.name,
            modal.current_function_call_id(), skip_if_exists=True):
        raise ValueError("Already attempted; no automatic retries")
    prepare_workspace(allocation)
    output = Path("output") / allocation.name
    output.mkdir(parents=True, exist_ok=True)
    return allocation, output


def persist_summary(output, summary, started):
    summary["wall_seconds"] = time.time() - started
    atomic_json(output / "summary.json", summary)
    artifacts.commit()


@app.function(image=image, gpu="A100-40GB", cpu=2, memory=32768, volumes=volumes,
    env={"WANDB_MODE": "offline"}, secrets=[modal.Secret.from_name("taal-wandb")],
    timeout=7200, retries=0, max_containers=3, single_use_containers=True)
def learn(request, checkpoint, metadata_sha256, dataset, manifest_sha256, arm, device="cuda"):
    started = time.time()
    allocation, output = claim(request, "train", 2)
    summary = {"complete": False, "arm": arm, "automatic_extension": False, "reservation_usd": 6}
    try:
        parent = initial_checkpoint_source(checkpoint, metadata_sha256, allocation.name)
        tokenizer = AutoTokenizer.from_pretrained(parent, local_files_only=True)
        manifest = checked_manifest(dataset, manifest_sha256, tokenizer)
        rows = prepare_training_data(dataset, manifest, output)
        recipe, initial = initialize_fresh(parent, output / "dataset", output, allocation.name, arm)
        atomic_json(output / "request.json", {"run": request, "arm": arm,
            "manifest_sha256": manifest_sha256, "steps": 128, "presentations": 512,
            "checkpoint_selection": "fixed final128; no test-based selection", "save_traces": True})
        artifacts.commit()
        summary["training"] = train_until_deadline(recipe, allocation.name, output,
            started + 6000, 0, initial_checkpoint=initial, probe_policy="end-only")
        final = Path("checkpoints") / allocation.name / "final"
        metadata = healthy_final(final)
        immutable = final.parent / "step-128-immutable"
        copy_checkpoint(final, immutable, sync_directory="/artifacts", modal_volume="taal-runs")
        final = immutable
        metadata = healthy_final(final)
        summary.update(checkpoint=str(final), metadata_sha256=file_sha256(final / "training_metadata.json"),
            checkpoint_sha256=metadata["files"]["model.safetensors"], progress=metadata["progress"])
        summary["development"] = audit(final, {"val": rows["val"]}, output / "development",
            started + 7140, allocation.source_sha256, device, [("trained", "val", 1.0, 16)], ())
        summary["complete"] = summary["development"]["complete"]
        return summary
    finally:
        persist_summary(output, summary, started)
        cache.commit()


def evaluation_limits(mode):
    if mode not in MODES:
        raise ValueError("Unknown frozen evaluation condition")
    slow = mode in ("best", "best-off", "taal")
    return {"rows": 64 if slow else 128, "shards": 8 if slow else 4,
        "hard_seconds": 900 if slow else 450, "reservation_usd": .75 if slow else .375}


def run_evaluation(request, checkpoint, metadata_sha256, dataset, manifest_sha256, mode, shard, device, expected_steps=128):
    limits = evaluation_limits(mode)
    if type(shard) is not int or not 0 <= shard < limits["shards"]:
        raise ValueError("Unknown frozen evaluation shard")
    started = time.time()
    allocation, output = claim(request, "eval", 0.25)
    summary = {"complete": False, "mode": mode, "shard": shard, "planned": limits["rows"], **limits}
    try:
        source = initial_checkpoint_source(checkpoint, metadata_sha256, allocation.name)
        metadata = healthy_final(source, expected_steps)
        tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
        manifest = checked_manifest(dataset, manifest_sha256, tokenizer)
        rows = checked_rows(dataset, manifest, "test", 512)[limits["rows"] * shard:limits["rows"] * (shard + 1)]
        if mode in ("u_full", "u_sw128"):
            model, tokenizer, provenance = load_baseline(mode, torch.device(device), output / "baseline",
                parity_row=rows[0], precision="fp32")
        else:
            config = TaalQwen3Config.from_pretrained(source, local_files_only=True)
            expected_adapter = ARMS.get(mode, "memory")
            if config.adapter_type != expected_adapter or config.execution_precision != "fp32" or config.working_memory_size != 128:
                raise ValueError("Wrong evaluated architecture/precision/KV")
            model = load_evaluation_model(str(source), config, dtype=torch.float32).to(device).eval()
            provenance = {"checkpoint": str(source), "checkpoint_sha256": metadata["files"]["model.safetensors"],
                "source_sha256": allocation.source_sha256, "precision": "fp32", "tokenizer": str(source)}
        if mode not in ("u_full", "u_sw128"):
            with torch.inference_mode(), precision_context(torch.device(device), "fp32"):
                probe = model.prefill(torch.tensor([rows[0]["prompt_input_ids"]], device=device),
                    execution_block_size=128, memory_read_scale=0.0 if mode == "best-off" else 1.0)
                atomic_json(output / "memory-state-summary.json", memory_state_summary(probe.state))
                del probe
        backend = QwenBackend(model, tokenizer, provenance,
            {"max_new_tokens": 16, "do_sample": False, "execution_block_size": 128},
            memory_read_scale=0.0 if mode == "best-off" else 1.0)
        benchmark = RulerBenchmark("niah_single_1")
        examples = [benchmark.prepare(row, tokenizer) for row in rows]
        if any(list(e.prompt.token_ids) != r["prompt_input_ids"] for e, r in zip(examples, rows)):
            raise ValueError("Evaluation renderer changed prompt IDs")
        atomic_json(output / "request.json", {"run": request, "mode": mode, "shard": shard,
            "manifest_sha256": manifest_sha256, "metadata_sha256": metadata_sha256,
            "max_new_tokens": 16, "save_traces": True, "native_memory_traces": backend.is_taal})
        destination = output / "evaluation"
        def publish():
            path = destination / "predictions.jsonl"
            summary["completed"] = len(read_results(path, "example_id")) if path.exists() else 0
            persist_summary(output, summary, started)
            return time.time() >= started + limits["hard_seconds"] - 60
        generation_started = time.time()
        with precision_context(torch.device(device), "fp32"):
            scores = evaluate_examples(backend, benchmark, examples, destination,
                {"manifest_sha256": manifest_sha256, "split": "test", "shard": shard},
                seed=42, save_traces=True, generation_batch_size=4, should_stop=publish)
        summary["generation_and_export_seconds"] = time.time() - generation_started
        publish()
        summary["complete"] = summary["completed"] == limits["rows"] and scores is not None
        summary["scores"] = scores if summary["complete"] else None
        if device != "cpu":
            summary["peak_gpu_allocated_bytes"] = torch.cuda.max_memory_allocated()
            summary["peak_gpu_reserved_bytes"] = torch.cuda.max_memory_reserved()
        return summary
    finally:
        persist_summary(output, summary, started)


@app.function(image=image, gpu="A100-40GB", cpu=2, memory=32768, volumes=volumes,
    timeout=900, retries=0, max_containers=3, single_use_containers=True)
def evaluate(request, checkpoint, metadata_sha256, dataset, manifest_sha256, mode, shard, device="cuda", expected_steps=128):
    if evaluation_limits(mode)["hard_seconds"] != 900:
        raise ValueError("This condition uses the fast allocation")
    return run_evaluation(request, checkpoint, metadata_sha256, dataset, manifest_sha256, mode, shard, device, expected_steps)


@app.function(image=image, gpu="A100-40GB", cpu=2, memory=32768, volumes=volumes,
    timeout=450, retries=0, max_containers=2, single_use_containers=True)
def evaluate_fast(request, checkpoint, metadata_sha256, dataset, manifest_sha256, mode, shard, device="cuda"):
    if evaluation_limits(mode)["hard_seconds"] != 450:
        raise ValueError("This condition needs the traced-memory allocation")
    return run_evaluation(request, checkpoint, metadata_sha256, dataset, manifest_sha256, mode, shard, device)


@app.function(image=image, cpu=.125, memory=512, volumes=volumes, timeout=14400, retries=0,
    max_containers=16, single_use_containers=True)
def dependent_evaluate(request, training_call_id, dataset, manifest_sha256, arm, shard):
    """Wait on CPU; an incomplete training run never allocates an evaluation GPU."""
    allocation = CloudRun(**request)
    if arm not in ARMS or type(shard) is not int or not 0 <= shard < evaluation_limits(arm)["shards"]:
        raise ValueError("Unknown dependent arm/shard")
    output = Path("/artifacts/output") / allocation.name
    output.mkdir(parents=True, exist_ok=True)
    receipt = {"complete": False, "training_call_id": training_call_id, "arm": arm, "shard": shard}
    atomic_json(output / "dependency.json", receipt)
    artifacts.commit()
    try:
        result = modal.FunctionCall.from_id(training_call_id).get()
    except Exception as error:
        receipt.update(blocked_by_training=training_call_id, reason=repr(error))
        atomic_json(output / "dependency.json", receipt)
        artifacts.commit()
        return receipt
    if result.get("complete") is not True:
        receipt.update(blocked_by_training=training_call_id, reason="Training/development incomplete")
        atomic_json(output / "dependency.json", receipt)
        artifacts.commit()
        return receipt
    worker = evaluate if evaluation_limits(arm)["hard_seconds"] == 900 else evaluate_fast
    call = worker.spawn(request, result["checkpoint"], result["metadata_sha256"],
        dataset, manifest_sha256, arm, shard)
    receipt["evaluation_call_id"] = call.object_id
    atomic_json(output / "dependency.json", receipt)
    artifacts.commit()
    return call.get()



@app.function(image=image, gpu="A100-40GB", cpu=2, memory=32768, volumes=volumes,
    env={"WANDB_MODE": "offline"}, secrets=[modal.Secret.from_name("taal-wandb")],
    timeout=1800, retries=0, max_containers=1, single_use_containers=True)
def smoke(request, checkpoint, metadata_sha256, dataset, manifest_sha256, device="cuda"):
    started = time.time()
    allocation, output = claim(request, "smoke", .5)
    summary = {"complete": False, "arms": {}, "reservation_usd": 1.5}
    try:
        parent = initial_checkpoint_source(checkpoint, metadata_sha256, allocation.name)
        tokenizer = AutoTokenizer.from_pretrained(parent, local_files_only=True)
        manifest = checked_manifest(dataset, manifest_sha256, tokenizer)
        rows = prepare_training_data(dataset, manifest, output)
        families = {}
        for row in rows["train"]:
            families.setdefault(row["group_id"], []).append(row)
        if any(len(family) != 4 for family in families.values()):
            raise ValueError("Smoke requires complete B4 families")
        ordered = sorted(families.values(), key=lambda family: max(len(r["input_ids"]) for r in family), reverse=True)
        train_path = output / "dataset/train.jsonl"
        train_path.write_text("".join(json.dumps(row) + "\n" for family in ordered for row in family))
        smoke_manifest = copy.deepcopy(manifest)
        smoke_manifest["files"]["train"]["sha256"] = file_sha256(train_path)
        smoke_manifest["smoke_order"] = "Longest complete training families first; no final test accessed"
        atomic_json(output / "dataset/manifest.json", smoke_manifest)
        for arm in ARMS:
            if time.time() >= started + 1500:
                break
            name = allocation.name + "-" + arm
            destination = output / arm
            destination.mkdir()
            recipe, initial = initialize_fresh(parent, output / "dataset", destination, name, arm, 2)
            training = train_until_deadline(recipe, name, destination, started + 1500, 0,
                initial_checkpoint=initial, probe_policy="end-only")
            final = Path("checkpoints") / name / "final"
            metadata = healthy_final(final, 2)
            config = TaalQwen3Config.from_pretrained(final, local_files_only=True)
            model = load_evaluation_model(str(final), config, dtype=torch.float32).to(device).eval()
            selected = sorted(rows["val"], key=lambda r: len(r["prompt_input_ids"]), reverse=True)[:8]
            ids = torch.tensor([selected[0]["prompt_input_ids"]], device=device)
            with torch.inference_mode(), precision_context(torch.device(device), "fp32"):
                full = model(input_ids=ids, logits_to_keep=1).logits[:, -1]
                cached_output = model.prefill(ids, execution_block_size=128)
                cached = cached_output.logits[:, -1]
                atomic_json(destination / "memory-state-summary.json", memory_state_summary(cached_output.state))
            max_error = (full - cached).abs().max().item()
            torch.testing.assert_close(full, cached, atol=0.002, rtol=0.002)
            if not torch.equal(full.argmax(-1), cached.argmax(-1)):
                raise ValueError("Full/cached top1 differs")
            del model, full, cached, cached_output
            gc.collect()
            if device != "cpu":
                torch.cuda.empty_cache()
            result = audit(final, {"long8": selected}, destination / "evaluation", started + 1740,
                allocation.source_sha256, device, [("trained", "long8", 1.0, 16)], ())
            summary["arms"][arm] = {"complete": result["complete"], "training": training,
                "progress": metadata["progress"], "full_cached_max_error": max_error,
                "evaluation": result, "forecast_128_seconds": result["wall_seconds"] * 16}
            persist_summary(output, summary, started)
        summary["complete"] = len(summary["arms"]) == 3 and all(x["complete"] for x in summary["arms"].values())
        return summary
    finally:
        persist_summary(output, summary, started)
        cache.commit()
