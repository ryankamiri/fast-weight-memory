"""Bounded matched continuations: direct exposure, curriculum and auxiliary NTP."""

from collections import defaultdict
import copy
from dataclasses import asdict
import json
import os
from pathlib import Path
import random
import time

import modal
from transformers import AutoTokenizer
import yaml

from data.dataloader import create_dataloader
from data.retrieval import load_retrieval_splits
from evaluation.storage import atomic_json, ensure_manifest, file_sha256
from scripts.cloud_training import CloudRun, source_fingerprint
from scripts.modal_batching_pilots import initial_checkpoint_source, train_until_deadline
from scripts.modal_training import ROOT, artifacts, cache, executions, image, prepare_workspace, volumes
from training.checkpoint_storage import checkpoint_metadata
from training.config import load_config
from training.retrieval_validation import RetrievalValidation


ARMS = ("direct", "curriculum", "curriculum-ntp")
app = modal.App(os.environ.get("TAAL_MULTIEPOCH_APP_NAME", "taal-multiepoch-retrieval"), include_source=False)


def select_pairs(rows, pairs_per_kind=64, max_tokens=320, seed=42):
    families = defaultdict(list)
    for row in rows:
        families[row["group_id"]].append(row)
    selected = []
    rng = random.Random(seed)
    for kind in ("words", "number"):
        candidates = [pair for _, pair in sorted(families.items())
                      if len(pair) == 2 and all(row["metadata"]["answer_kind"] == kind
                          and len(row["input_ids"]) <= max_tokens
                          and row["metadata"]["verified_gap_tokens"] > 128 for row in pair)]
        rng.shuffle(candidates)
        if len(candidates) < pairs_per_kind:
            raise ValueError(f"Not enough complete {kind} pairs")
        selected.extend(sorted(pair, key=lambda row: row["example_id"]) for pair in candidates[:pairs_per_kind])
    rng.shuffle(selected)
    return selected


def exposure_rows(pairs, arm, seed=42):
    if arm not in ARMS:
        raise ValueError("Unknown multi-epoch arm")
    rng = random.Random(seed)
    if arm == "direct":
        passes = [pairs] * 4
    else:
        small = []
        for kind in ("words", "number"):
            small.extend([pair for pair in pairs if pair[0]["metadata"]["answer_kind"] == kind][:8])
        passes = [small] * 8 + [pairs] * 3
    result = []
    for pass_index, pool in enumerate(passes):
        anchors = [next(pair for pair in pool if pair[0]["metadata"]["answer_kind"] == kind)
                   for kind in ("words", "number")]
        order = [pair for pair in pool if pair not in anchors]
        rng.shuffle(order)
        order = anchors + order
        for pair in order:
            for original in pair:
                row = copy.deepcopy(original)
                row["metadata"]["source_example_id"] = row["example_id"]
                row["metadata"]["source_family_id"] = row["metadata"]["family_id"]
                row["metadata"]["exposure_pass"] = pass_index
                row["example_id"] += f"-pass{pass_index}"
                row["group_id"] += f"-pass{pass_index}"
                row["metadata"]["family_id"] += f"-pass{pass_index}"
                result.append(row)
    return result


def make_dataset(source, output, arm):
    source, output = Path(source), Path(output)
    rows = [json.loads(line) for line in (source / "train.jsonl").read_text().splitlines()]
    pairs = select_pairs(rows)
    val = [json.loads(line) for line in (source / "val.jsonl").read_text().splitlines()]
    # Fixed disjoint validation rows, never selected by model outcomes; these are not counterfactual pairs.
    val_selected = []
    rng = random.Random(91)
    for kind in ("words", "number"):
        candidates = [row for row in val if row["metadata"]["answer_kind"] == kind
                      and len(row["input_ids"]) <= 512 and row["metadata"]["verified_gap_tokens"] > 128]
        rng.shuffle(candidates)
        if len(candidates) < 64:
            raise ValueError("Not enough held-out rows")
        val_selected.extend(candidates[:64])
    rng.shuffle(val_selected)
    anchors = [next(row for row in val_selected if row["metadata"]["answer_kind"] == kind)
               for kind in ("words", "number")]
    val_selected = anchors + [row for row in val_selected if row not in anchors]
    training = exposure_rows(pairs, arm)
    manifest = copy.deepcopy(json.loads((source / "manifest.json").read_text()))
    manifest["files"] = {}
    manifest["continuation_design"] = {
        "arm": arm, "unique_training_rows": 256, "unique_training_families": 128,
        "presentations": 1024, "logical_epoch_presentations": 256,
        "source_manifest_sha256": file_sha256(source / "manifest.json"),
        "schedule_note": "One explicit resumable 1024-row exposure schedule; source IDs distinguish repeated presentations.",
        "selected_source_ids": [row["example_id"] for pair in pairs for row in pair],
    }
    output.mkdir(parents=True, exist_ok=True)
    for split, selected in (("train", training), ("val", val_selected)):
        path = output / f"{split}.jsonl"
        content = "".join(json.dumps(row) + "\n" for row in selected)
        if path.exists() and path.read_text() != content:
            raise ValueError("Existing exposure schedule differs")
        path.write_text(content)
        manifest["files"][split] = {"rows": len(selected), "sha256": file_sha256(path)}
    ensure_manifest(output / "manifest.json", manifest)
    return manifest


def continuation_recipe(metadata, parent, dataset, arm, B=16, chunk_size=1):
    if arm not in ARMS or B not in (16, 32) or chunk_size != 1:
        raise ValueError("Unregistered matched condition")
    settings = copy.deepcopy(metadata["training_config"])
    settings["loss"].pop("objective", None)
    if (settings["model"]["execution_precision"] != "fp32"
            or not settings["model"]["memory_pre_rmsnorm"]
            or settings["model"]["working_memory_size"] != 128
            or settings["loss"].get("eos_weight", 1.0) != 1):
        raise ValueError("Expected successful EOS1 FP32 RMS KV128 parent")
    settings["model"]["memory_chunk_size"] = chunk_size
    settings["data"].update(dataset_id=str(dataset), manifest_path=str(dataset / "manifest.json"),
        split_files={split: str(dataset / f"{split}.jsonl") for split in ("train", "val")},
        batch_size=B, preserve_order=True, seq_len=512)
    for split in ("train", "val"):
        settings["data"][split].update(start=0, end=None)
    settings["loss"].update(eos_weight=1.0, reduction="example_mean", prompt_weight=0.1 if arm == "curriculum-ntp" else 0.0)
    lr = 0.0006 * (B / 4) ** 0.5
    settings["optimizer"]["lr"] = lr
    settings["scheduler"].update(warmup_steps=1, schedule_steps=1024 // B, final_lr=lr)
    settings["training"].update(max_steps=1024 // B, gradient_accumulation_steps=1,
        initialize_from_checkpoint=str(parent), initial_taal_gate=None,
        eval_every_steps=256 // B, eval_at_end=True, save_traces=True)
    settings["validation"].update(probe_families=2, probe_max_new_tokens=32)
    settings["checkpoints"].update(save_steps=[], save_best=True,
        selection_metric="val/probe_greedy_accuracy", selection_mode="max")
    settings["wandb"]["name"] = f"multiepoch-{arm}-b{B}-c{chunk_size}"
    return settings


@app.function(image=image, gpu="A100-40GB", cpu=2, memory=32768, volumes=volumes,
              secrets=[modal.Secret.from_name("taal-wandb")], timeout=7200,
              retries=0, single_use_containers=True, max_containers=3)
def train_pilot(request, checkpoint, metadata_sha256, arm, B=16, chunk_size=1, attempt=0):
    run = CloudRun(**request)
    if attempt not in (0, 1):
        raise ValueError("Explicitly bounded attempts only")
    key = f"multiepoch:{run.name}:{attempt}"
    if not executions.put(key, {"call_id": modal.current_function_call_id()}, skip_if_exists=True):
        raise ValueError("This named allocation already launched")
    started = time.time()
    prepare_workspace(run)
    parent = initial_checkpoint_source(checkpoint, metadata_sha256, run.name)
    metadata = checkpoint_metadata(parent)
    output = Path("output") / run.name
    dataset = output / "dataset"
    manifest = make_dataset("data/varied_retrieval", dataset, arm)
    settings = continuation_recipe(metadata, parent, dataset, arm, B, chunk_size)
    recipe = output / "recipe.yaml"
    recipe.write_text(yaml.safe_dump(settings, sort_keys=False))
    config = load_config(recipe)
    load_retrieval_splits(config.data)
    tokenizer = AutoTokenizer.from_pretrained(parent, local_files_only=True)
    for records in (config.data.train, config.data.val):
        next(iter(create_dataloader(config.data, records, config.loss, False, config.training.seed)))
    RetrievalValidation(config, tokenizer, Path("checkpoints") / run.name)
    ensure_manifest(output / "request.json", {"run": request, "parent": str(parent),
        "metadata_sha256": metadata_sha256, "arm": arm, "B": B, "chunk_size": chunk_size,
        "manifest": manifest, "fresh_optimizer_initially": True,
        "save_traces": True, "hard_seconds": 7200})
    artifacts.commit()
    try:
        training = train_until_deadline(recipe, run.name, output, started + 6900, attempt, probe_policy="recipe")
        final = Path("checkpoints") / run.name / "final"
        final_metadata = checkpoint_metadata(final)
        step = final_metadata["progress"]["step"]
        summary = {"status": "complete" if step == config.training.max_steps else "partial_budget",
            "complete": step == config.training.max_steps, "progress": final_metadata["progress"],
            "training": training, "planned_steps": config.training.max_steps,
            "logical_epochs_completed": step * B / 256, "checkpoint": str(final),
            "model_sha256": final_metadata["files"]["model.safetensors"],
            "wall_seconds": time.time() - started, "automatic_extension": False}
        atomic_json(output / "summary.json", summary)
        return summary
    finally:
        artifacts.commit()
        cache.commit()


@app.local_entrypoint()
def main(run_name: str, checkpoint: str, metadata_sha256: str, arm: str = "direct",
         batch_size: int = 16, chunk_size: int = 1, attempt: int = 0, launch: bool = False):
    run = CloudRun(run_name, file_sha256(ROOT / "data/varied_retrieval/manifest.json"),
                   source_fingerprint(ROOT), "varied-answer-eos", 2, 1)
    print(json.dumps(asdict(run) | {"arm": arm, "B": batch_size, "chunk_size": chunk_size}), flush=True)
    if launch:
        call = train_pilot.spawn(asdict(run), checkpoint, metadata_sha256, arm, batch_size, chunk_size, attempt)
        print("MULTIEPOCH_CALL " + call.object_id, flush=True)
        print(json.dumps(call.get()), flush=True)


@app.function(image=image, gpu="A100-40GB", cpu=2, memory=32768, volumes=volumes,
              timeout=7200, retries=0, single_use_containers=True, max_containers=3)
def evaluate_validation(request, checkpoint, weights_sha256, baseline_only=False, attempt=0):
    import torch
    from architectures.taal.qwen.configuration import TaalQwen3Config
    from evaluation.models import load_model
    from evaluation.storage import read_results
    from scripts.modal_batching_pilots import TimedAudit
    from scripts.modal_learned_parity import checkpoint_receipt
    from scripts.retrieval_exposure_audit import token_diagnostics
    from scripts.retrieval_parallel_audit import load_baseline
    from scripts.varied_retrieval import generation

    run = CloudRun(**request)
    if attempt not in (0, 1):
        raise ValueError("Only explicit bounded evaluation attempts")
    if not executions.put(f"multiepoch-eval:{run.name}:{attempt}", modal.current_function_call_id(), skip_if_exists=True):
        raise ValueError("Evaluation allocation already exists")
    started = time.time()
    prepare_workspace(run)
    checkpoint = Path(checkpoint)
    receipt = checkpoint_receipt(checkpoint, weights_sha256)
    output = Path("output") / run.name
    dataset = output / "dataset"
    make_dataset("data/varied_retrieval", dataset, "direct")
    manifest_path = dataset / "manifest.json"
    val = [json.loads(s) for s in (dataset / "val.jsonl").read_text().splitlines()]
    training = [json.loads(s) for s in (dataset / "train.jsonl").read_text().splitlines()][:16]
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    modes = ("full-attention", "sliding-window") if baseline_only else ("reads-on", "reads-off")
    ensure_manifest(output / "request.json", {"checkpoint": receipt, "source_sha256": run.source_sha256,
        "val_ids": [r["example_id"] for r in val], "max_new_tokens": 32, "modes": list(modes),
        "off_scope": "First32 deterministic validation rows; whole-episode reads disabled", "save_traces": True})
    allocation = TimedAudit(started + 7100)
    summary = {"complete": False, "conditions": {}, "planned_val_on": 128,
               "planned_val_off": 0 if baseline_only else 32, "baseline_only": baseline_only}
    try:
        for mode in modes:
            if allocation.stopped():
                break
            if baseline_only:
                target = output / mode / "baseline"
                target.mkdir(parents=True, exist_ok=True)
                model, base_tokenizer, provenance = load_baseline(
                    "u_full" if mode == "full-attention" else "u_sw128", torch.device("cuda"), target, val[0], "fp32")
                if base_tokenizer.backend_tokenizer.to_str() != tokenizer.backend_tokenizer.to_str():
                    raise ValueError("Baseline tokenizer differs")
            else:
                model = load_model(str(checkpoint), TaalQwen3Config.from_pretrained(checkpoint), dtype=torch.float32).to("cuda").eval()
                provenance = {"checkpoint": str(checkpoint), "checkpoint_sha256": weights_sha256,
                              "tokenizer": str(checkpoint), "source_sha256": run.source_sha256, "precision": "fp32"}
            cohorts = {"val128": val} if baseline_only else ({"val128": val, "train16": training} if mode == "reads-on" else {"val32": val[:32]})
            try:
                for cohort, rows in cohorts.items():
                    destination = output / cohort / mode
                    complete = generation(model, tokenizer, provenance, rows, destination, allocation,
                                          0.0 if mode == "reads-off" else 1.0, manifest_path, 32)
                    entry = {"complete": complete, "count": len(read_results(destination / "predictions.jsonl", "example_id"))}
                    if complete:
                        entry["accuracy"] = json.loads((destination / "accuracy.json").read_text())
                    summary["conditions"][f"{cohort}/{mode}"] = entry
                    summary["wall_seconds"] = time.time() - started
                    atomic_json(output / "summary.json", summary)
                    artifacts.commit()
                    if not complete:
                        break
                if not baseline_only and mode == "reads-on" and not allocation.stopped():
                    summary["val_likelihood_complete"] = token_diagnostics(model, val[:16], output / "val-likelihood", "loss", allocation)
            finally:
                del model
                torch.cuda.empty_cache()
        expected = 2 if baseline_only else 3
        summary["generation_complete"] = len(summary["conditions"]) == expected and all(v["complete"] for v in summary["conditions"].values())
        summary["complete"] = summary["generation_complete"] and summary.get("val_likelihood_complete", True)
        summary["wall_seconds"] = time.time() - started
        summary["checkpoint_unchanged"] = checkpoint_receipt(checkpoint, weights_sha256) == receipt
        atomic_json(output / "summary.json", summary)
        return summary
    finally:
        artifacts.commit()
        cache.commit()
