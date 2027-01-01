"""One bounded C8 optimization-pressure continuation; no automatic extensions."""

import json
from pathlib import Path
import shutil
import tempfile
import time

import modal
import torch
from transformers import AutoTokenizer
import yaml

from architectures.taal.qwen.configuration import TaalQwen3Config
from data.retrieval import load_retrieval_splits
from evaluation.models import load_model
from evaluation.storage import atomic_json, ensure_manifest, file_sha256, read_results
from scripts.cloud_training import CloudRun, source_fingerprint
from scripts.modal_batching_pilots import initial_checkpoint_source, TimedAudit, train_until_deadline
from scripts.modal_multiepoch_retrieval import continuation_recipe, exposure_rows, make_dataset, select_pairs
from scripts.modal_training import ROOT, artifacts, cache, executions, image, prepare_workspace, volumes
from scripts.retrieval_exposure_audit import token_diagnostics
from scripts.varied_retrieval import generation
from scripts.varied_retrieval_early_audit import likelihood_summary
from training.checkpoint_storage import checkpoint_metadata, copy_checkpoint
from training.config import load_config

HARD_SECONDS = 7200
TRAIN_CUTOFF_SECONDS = 5400
app = modal.App("taal-chunk8-optimization-pressure", include_source=False)


def prepare_stage_data(source, destination):
    source, destination = Path(source), Path(destination)
    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary)
        manifest = make_dataset(source, base, "direct")
        val = [json.loads(line) for line in (base / "val.jsonl").read_text().splitlines()][:32]
    all_rows = [json.loads(line) for line in (source / "train.jsonl").read_text().splitlines()]
    pairs = select_pairs(all_rows)
    training = [row for pair in pairs for row in pair]
    by_id = {row["example_id"]: row for row in training}
    old_seen = exposure_rows(pairs, "curriculum")[:16]
    seen = [by_id[row["metadata"]["source_example_id"]] for row in old_seen]
    if len(training) != 256 or len(by_id) != 256 or len(val) != 32:
        raise ValueError("Expected original256 distinct training rows and32 fixed validation rows")
    manifest["continuation_design"] = {
        "arm": "chunk8-optimization-pressure", "unique_training_rows": 256,
        "presentations": 4096, "planned_optimizer_steps": 256, "physical_batch_size": 16,
        "source_manifest_sha256": file_sha256(source / "manifest.json"),
        "selected_source_ids": sorted(by_id), "seen16_source_ids": [row["example_id"] for row in seen],
        "schedule_note": "Original broad rows, shuffled each epoch;16 passes, no curriculum replay schedule.",
    }
    manifest["files"] = {}
    destination.mkdir(parents=True, exist_ok=True)
    for split, rows in (("train", training), ("val", val)):
        path = destination / f"{split}.jsonl"
        content = "".join(json.dumps(row) + "\n" for row in rows)
        if path.exists() and path.read_text() != content:
            raise ValueError("Stage dataset changed")
        path.write_text(content)
        manifest["files"][split] = {"rows": len(rows), "sha256": file_sha256(path)}
    ensure_manifest(destination / "manifest.json", manifest)
    ensure_manifest(destination / "audit-cohorts.json", {"seen16": seen, "val32": val})
    return manifest


def derive_chunk8_initialization(parent, destination):
    """Weights-only immutable initializer; never relabel the parent's optimizer state."""
    parent, destination = Path(parent), Path(destination)
    metadata = checkpoint_metadata(parent)
    config = TaalQwen3Config.from_pretrained(parent, local_files_only=True)
    if config.memory_chunk_size != 1:
        raise ValueError("Expected the C1 curriculum parent")
    identity = {"parent": str(parent), "parent_metadata_sha256": file_sha256(parent / "training_metadata.json"),
                "parent_weights_sha256": metadata["files"]["model.safetensors"],
                "from_chunk_size": 1, "to_chunk_size": 8,
                "scope": "Untrained cadence conversion; identical learned tensors, fresh optimizer, not a resumable training checkpoint."}
    if destination.exists():
        if json.loads((destination / "initialization.json").read_text()) != identity:
            raise ValueError("Existing C8 initializer differs")
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=".c8-initializer-", dir=destination.parent))
        try:
            for path in parent.iterdir():
                if path.is_file() and path.name not in ("training_metadata.json", "trainer_state.pt", "config.json"):
                    shutil.copy2(path, temporary / path.name)
            # Change exactly one config field, preserving every learned tensor.
            settings = json.loads((parent / "config.json").read_text())
            settings["memory_chunk_size"] = 8
            atomic_json(temporary / "config.json", settings)
            atomic_json(temporary / "initialization.json", identity)
            temporary.rename(destination)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
    expected_config = json.loads((parent / "config.json").read_text())
    expected_config["memory_chunk_size"] = 8
    if json.loads((destination / "config.json").read_text()) != expected_config:
        raise ValueError("C8 initializer changed fields beyond memory cadence")
    if file_sha256(destination / "model.safetensors") != identity["parent_weights_sha256"]:
        raise ValueError("Cadence conversion changed learned tensors")
    return identity


def stage_recipe(metadata, initializer, dataset):
    settings = continuation_recipe(metadata, initializer, dataset, "direct", 16, 1)
    settings["model"]["memory_chunk_size"] = 8
    settings["model"]["memory_max_write_grad_norm"] = 1.0
    settings["data"]["preserve_order"] = False
    settings["optimizer"]["lr"] = 0.0012
    settings["scheduler"].update(warmup_steps=0, schedule_steps=256, final_lr=0.0012)
    settings["training"].update(max_steps=256, eval_every_steps=64, eval_at_end=True,
                                early_stop_val_loss=None, early_stop_accuracy_metric=None)
    settings["validation"].update(probe_families=2, memory_read_scales=[1.0])
    settings["checkpoints"].update(save_training_state=True, save_final=True, save_best=True,
                                  save_steps=[], selection_metric="val/loss", selection_mode="min")
    settings["wandb"]["name"] = "chunk8-b16-lr0012-256updates-broad-continuation"
    return settings


def audit_stage(checkpoint, cohorts, output, deadline, source_sha256, device="cuda", generation_batch_size=1):
    started = time.time()
    config = TaalQwen3Config.from_pretrained(checkpoint, local_files_only=True)
    if config.memory_chunk_size != 8 or config.execution_precision != "fp32":
        raise ValueError("Both stage audits require C8 FP32")
    model = load_model(str(checkpoint), config, dtype=torch.float32).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    provenance = {"checkpoint": str(checkpoint), "checkpoint_sha256": file_sha256(Path(checkpoint) / "model.safetensors"),
                  "tokenizer": str(checkpoint), "source_sha256": source_sha256, "precision": "fp32", "chunk_size": 8}
    allocation = TimedAudit(deadline)
    summary = {"complete": False, "cohorts": {}, "max_new_tokens": 32, "save_traces": True}
    try:
        for name, rows in cohorts.items():
            if not generation(model, tokenizer, provenance, rows, output / name, allocation,
                              dataset_manifest=output.parent / "dataset" / "manifest.json", max_new_tokens=32,
                              generation_batch_size=generation_batch_size):
                return summary
            if not token_diagnostics(model, rows, output / f"{name}-likelihood", "loss", allocation):
                return summary
            summary["cohorts"][name] = {
                "accuracy": json.loads((output / name / "accuracy.json").read_text()),
                "likelihood": likelihood_summary(rows, read_results(output / f"{name}-likelihood" / "records.jsonl", "example_id")),
            }
        summary["complete"] = True
        return summary
    finally:
        summary["wall_seconds"] = time.time() - started
        atomic_json(output / "summary.json", summary)
        del model
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()


@app.function(image=image, gpu="A100-40GB", cpu=2, memory=32768, volumes=volumes,
              secrets=[modal.Secret.from_name("taal-wandb")], timeout=HARD_SECONDS,
              retries=0, single_use_containers=True, max_containers=1)
def continue_learning(request, checkpoint, metadata_sha256):
    run = CloudRun(**request)
    if run.hours != 2 or run.attempts != 1:
        raise ValueError("One explicit two-hour allocation only")
    if not executions.put(f"chunk8-pressure:{run.name}", modal.current_function_call_id(), skip_if_exists=True):
        raise ValueError("Already attempted; no automatic continuation")
    started = time.time()
    prepare_workspace(run)
    parent = initial_checkpoint_source(checkpoint, metadata_sha256, run.name)
    output = Path("output") / run.name
    try:
        prepare_stage_data("data/varied_retrieval", output / "dataset")
        initializer = output / "initial-c8-immutable"
        identity = derive_chunk8_initialization(parent, initializer)
        settings = stage_recipe(checkpoint_metadata(parent), initializer, output / "dataset")
        recipe = output / "recipe.yaml"
        recipe.write_text(yaml.safe_dump(settings, sort_keys=False))
        config = load_config(recipe)
        load_retrieval_splits(config.data)
        cohorts = json.loads((output / "dataset" / "audit-cohorts.json").read_text())
        ensure_manifest(output / "request.json", {"run": request, "initialization": identity,
            "planned_updates": 256, "planned_presentations": 4096, "fresh_optimizer": True,
            "hard_seconds": HARD_SECONDS, "training_cutoff_seconds": TRAIN_CUTOFF_SECONDS,
            "automatic_extension": False, "hypothesis": "More optimization pressure using cheaper C8; not causal isolation of chunk size."})
        artifacts.commit()
        baseline = audit_stage(initializer, cohorts, output / "step0", started + 1200, run.source_sha256)
        artifacts.commit()
        if not baseline["complete"]:
            raise RuntimeError("Baseline audit incomplete; do not spend on unmatched continuation")
        training = train_until_deadline(recipe, run.name, output, started + TRAIN_CUTOFF_SECONDS, 0)
        final = Path("checkpoints") / run.name / "final"
        metadata = checkpoint_metadata(final)
        audit = audit_stage(final, cohorts, output / "final-audit", min(started + 7100, time.time() + 1200), run.source_sha256)
        summary = {"complete": metadata["progress"]["step"] == 256 and audit["complete"],
                   "progress": metadata["progress"], "training": training,
                   "baseline": baseline, "final_audit": audit, "automatic_extension": False,
                   "function_elapsed_seconds": time.time() - started}
        atomic_json(output / "summary.json", summary)
        return summary
    except Exception as error:
        atomic_json(output / "failure.json", {"error": f"{type(error).__name__}: {error}",
                                              "function_elapsed_seconds": time.time() - started})
        raise
    finally:
        artifacts.commit()
        cache.commit()


@app.function(image=image, cpu=1, memory=4096, volumes={"/artifacts": artifacts},
              timeout=300, retries=0, single_use_containers=True, max_containers=1)
def freeze_parent(expected_source_sha256):
    if source_fingerprint(ROOT) != expected_source_sha256:
        raise ValueError("Snapshot source differs from frozen receipt")
    root = Path("/artifacts/checkpoints/multiepoch-curriculum-b16-20261201")
    original, immutable = root / "final", root / "step-64-immutable"
    expected_weights = "0ab1db5894368c1ac8d5cdd48fb7e641ab6273a2290e3ed92e0e222a714f2f81"
    metadata = checkpoint_metadata(original)
    if metadata["progress"]["step"] != 64 or metadata["files"]["model.safetensors"] != expected_weights:
        raise ValueError("Curriculum parent changed")
    if not immutable.exists():
        copy_checkpoint(original, immutable, {"snapshot_origin": str(original)},
                        sync_directory="/artifacts", modal_volume="taal-runs")
    saved = checkpoint_metadata(immutable)
    if saved["progress"]["step"] != 64 or saved["files"]["model.safetensors"] != expected_weights:
        raise ValueError("Existing immutable parent differs")
    artifacts.commit()
    return {"checkpoint": "checkpoints/multiepoch-curriculum-b16-20261201/step-64-immutable",
            "metadata_sha256": file_sha256(immutable / "training_metadata.json"),
            "weights_sha256": saved["files"]["model.safetensors"], "progress": saved["progress"]}
