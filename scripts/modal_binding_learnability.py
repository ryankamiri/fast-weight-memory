"""One bounded four-example binding-acquisition stage; no launch without --launch."""

from dataclasses import asdict
import copy
import json
from pathlib import Path
import statistics
import time

import modal
import torch
from transformers import AutoTokenizer
import yaml

from architectures.taal.qwen.configuration import TaalQwen3Config
from data.dataloader import create_dataloader
from data.retrieval import load_retrieval_splits
from data.legacy.varied_retrieval import VariedRetrievalConfig, render
from evaluation.models import load_model
from evaluation.storage import atomic_json, ensure_manifest, file_sha256, read_results
from scripts.cloud_training import CloudRun, source_fingerprint
from scripts.modal_batching_pilots import TimedAudit, check_smoke, initial_checkpoint_source, train_until_deadline
from scripts.modal_memory_likelihood import run_diagnostic
from scripts.modal_training import ROOT, artifacts, cache, executions, image, prepare_workspace, volumes
from scripts.varied_retrieval import generation, timed_operation
from scripts.varied_retrieval_early_audit import counterfactual_pairs
from training.checkpoint_storage import checkpoint_metadata, copy_checkpoint
from training.config import load_config
from training.retrieval_validation import RetrievalValidation


HARD_SECONDS = 90 * 60
TRAIN_SECONDS = 75 * 60
PAIRS = (("words", "amber anchor", "silver river"), ("digits", "314159", "271828"))
app = modal.App("taal-tiny-binding-learnability", include_source=False)


def binding_rows(tokenizer, split):
    if split not in ("train", "val"):
        raise ValueError("Only tiny train and loader-validation controls are generated")
    config = VariedRetrievalConfig(gaps=(192,), prefix_lengths=(0,), max_sequence_tokens=512)
    filler_ids = tokenizer.encode("The weather remained calm. The road continued past the quiet fields. " * 80,
                                  add_special_tokens=False)
    rows = []
    for pair_index, (kind, first, second) in enumerate(PAIRS):
        family = f"tiny-binding-{split}-{kind}"
        key = f"BIND{split.upper()}{pair_index}"
        count = 192
        for attempt in range(12):
            filler = tokenizer.decode(filler_ids[:count], skip_special_tokens=True)
            pair = [render(tokenizer, config, family, key, value, "", filler, 0, 0, {
                "split": split, "variant": f"assignment{assignment}", "answer_kind": kind,
                "value_exposure": "fixed-training-vocabulary", "template_exposure": "familiar",
                "requested_gap_tokens": 192, "requested_prefix_tokens": 0,
                "filler_source": "fixed-neutral-synthetic", "answerable": True,
            }) for assignment, value in enumerate((first, second))]
            delta = 192 - pair[0]["metadata"]["verified_gap_tokens"]
            if delta == 0:
                break
            count += delta
        left, right = pair
        a, b = left["metadata"]["fact_token_spans"][0]
        c, d = right["metadata"]["fact_token_spans"][0]
        if (left["metadata"]["verified_gap_tokens"] != 192 or right["metadata"]["verified_gap_tokens"] != 192
                or (a, b) != (c, d) or left["metadata"]["answer_token_count"] != right["metadata"]["answer_token_count"]
                or left["prompt_input_ids"][:a] != right["prompt_input_ids"][:c]
                or left["prompt_input_ids"][b:] != right["prompt_input_ids"][d:]):
            raise ValueError("Binding pairs must differ only inside equal-length facts, with gap192")
        rows.extend(pair)
    return rows


def binding_dataset(tokenizer, output):
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"generator_version": "binding-learnability-v1", "files": {},
                "config": {"kv_window": 128},
                "tokenizer_backend": json.loads(tokenizer.backend_tokenizer.to_str()),
                "special_tokens": tokenizer.special_tokens_map,
                "scope": "Four fixed acquisition examples. Loader val has disjoint keys; primary audit repeats train, not generalization.",
                "kv_window": 128, "gap": 192, "pairs": 2, "training_examples": 4}
    for split in ("train", "val"):
        rows = binding_rows(tokenizer, split)
        content = "".join(json.dumps(row) + "\n" for row in rows)
        path = output / f"{split}.jsonl"
        if path.exists() and path.read_text() != content:
            raise ValueError("Tiny dataset already differs; use a new run directory")
        path.write_text(content)
        manifest["files"][split] = {"sha256": file_sha256(path), "rows": len(rows)}
    ensure_manifest(output / "manifest.json", manifest)
    return manifest


def binding_recipe(parent_metadata, parent_path, dataset, eos_weight=0.0):
    if eos_weight not in (0.0, 1.0):
        raise ValueError("Binding objective arms use EOS weight zero or one")
    parent_step, parent_B = (78, 4) if eos_weight else (44, 16)
    if parent_metadata["progress"]["step"] != parent_step:
        raise ValueError(f"This stage requires learned parent step{parent_step}")
    recipe = copy.deepcopy(parent_metadata["training_config"])
    if (recipe["data"]["batch_size"] != parent_B or not recipe["model"]["memory_pre_rmsnorm"]
            or recipe["model"]["execution_precision"] != "fp32" or recipe["model"]["working_memory_size"] != 128
            or recipe["model"]["memory_chunk_size"] != 1 or recipe["loss"]["eos_weight"] != 0):
        raise ValueError("Parent must preserve the registered FP32 RMSNorm KV128/C1 answer-only stage")
    recipe["loss"].pop("objective", None)
    recipe["loss"]["eos_weight"] = eos_weight
    recipe["data"].update(dataset_id=str(dataset), manifest_path=str(dataset / "manifest.json"),
                          split_files={split: str(dataset / f"{split}.jsonl") for split in ("train", "val")},
                          batch_size=4, preserve_order=True, seq_len=512)
    for split in ("train", "val"):
        recipe["data"][split].update(start=0, end=None)
    recipe["optimizer"]["lr"] = 0.0006
    recipe["scheduler"].update(warmup_steps=1, schedule_steps=512, final_lr=0.0006)
    recipe["training"].update(max_steps=512, gradient_accumulation_steps=1,
                              initialize_from_checkpoint=str(parent_path), initial_taal_gate=None,
                              eval_every_steps=512, eval_at_end=False)
    # Keep the schema-valid two-family control; end-only suppresses in-training probes.
    recipe["validation"]["probe_families"] = 2
    recipe["checkpoints"].update(save_steps=[], save_best=False)
    recipe["wandb"]["name"] = "tiny-binding-eos1-from-step78" if eos_weight else "tiny-binding-rms44-b4-fixed-two-pairs"
    return recipe


def binding_likelihood(model, tokenizer, rows, output, deadline, split="train"):
    return run_diagnostic(model, tokenizer, rows, output, deadline, artifacts.commit, "clean-remap",
                          f"Two fixed {split} pairs; val only changes keys, not vocabulary/filler/templates. Not broad generalization")


def binding_limits(eos_weight, train_minutes, hard_minutes):
    if (eos_weight not in (0.0, 1.0) or not 1 <= train_minutes <= 75
            or not max(15, train_minutes + 10) <= hard_minutes <= 90):
        raise ValueError("Use EOS0/1, at most75 training minutes and10+ audit minutes within90 total")
    return train_minutes * 60, hard_minutes * 60


def update_timing(path):
    records = [json.loads(line).get("metrics", {}) for line in path.read_text().splitlines()]
    first = [{"step": record["train/step"], "seconds": record["timing/update_wall_s_excluding_probes_checkpoints"]}
             for record in records if record.get("train/step") in (1, 2, 3)
             and "timing/update_wall_s_excluding_probes_checkpoints" in record]
    return {"first_three_updates": first,
            "median_update_seconds": statistics.median(row["seconds"] for row in first) if first else None,
            "scope": "Measured completed updates; excludes probes and checkpoints, not a promised update count"}


@app.function(image=image, gpu="A100-40GB", cpu=2, memory=32768, volumes=volumes,
              secrets=[modal.Secret.from_name("taal-wandb")], timeout=HARD_SECONDS,
              retries=0, single_use_containers=True, max_containers=1)
def pilot(request, parent_checkpoint, parent_metadata_sha256, smoke_path,
          eos_weight=0.0, train_minutes=75, hard_minutes=90):
    train_seconds, hard_seconds = binding_limits(eos_weight, train_minutes, hard_minutes)
    run = CloudRun(**request)
    key = f"tiny-binding:{run.name}"
    executions.put(key, {"call_id": modal.current_function_call_id(), "source_sha256": run.source_sha256,
                         "started_unix": time.time()}, skip_if_exists=True)
    owner = executions[key]
    if owner["call_id"] != modal.current_function_call_id() or owner["source_sha256"] != run.source_sha256 or owner.get("attempted"):
        raise ValueError("No duplicate or automatic retry of this bounded acquisition stage")
    executions[key] = owner | {"attempted": True}
    prepare_workspace(run)
    artifacts.reload()
    check_smoke(json.loads((Path("/artifacts") / smoke_path).read_text()), run.source_sha256, 4)
    parent = initial_checkpoint_source(parent_checkpoint, parent_metadata_sha256, run.name)
    if (Path("checkpoints") / run.name).exists():
        raise ValueError("Fresh binding stage requires an unused run name; do not implicitly resume another dataset")
    metadata = checkpoint_metadata(parent)
    output = Path("output") / run.name
    tokenizer = AutoTokenizer.from_pretrained(parent, local_files_only=True)
    dataset = output / "dataset"
    manifest = binding_dataset(tokenizer, dataset)
    if eos_weight:
        parent_manifest = json.loads(Path(metadata["training_config"]["data"]["manifest_path"]).read_text())
        if parent_manifest["files"] != manifest["files"]:
            raise ValueError("EOS followup must preserve the exact parent training and validation rows")
    recipe = output / "recipe.yaml"
    settings = binding_recipe(metadata, parent, dataset, eos_weight)
    recipe.write_text(yaml.safe_dump(settings, sort_keys=False))
    config = load_config(recipe)
    splits = load_retrieval_splits(config.data)[0]
    rows = splits["train"]
    # Exercise the actual mixed-length batching path before loading a GPU model.
    for records in (config.data.train, config.data.val):
        loader = create_dataloader(config.data, records, config.loss, False, config.training.seed)
        next(iter(loader))
        del loader
    RetrievalValidation(config, tokenizer, Path("checkpoints") / run.name)
    ensure_manifest(output / "request.json", {"run": request, "parent": str(parent),
        "parent_metadata_sha256": parent_metadata_sha256, "parent_step": metadata["progress"]["step"], "new_stage": True,
        "resets": ["optimizer", "scheduler", "RNG", "data cursor"],
        "confounds": ("EOS supervision and optimizer reset together; same fixed rows, not isolated optimizer or generalization test"
                      if eos_weight else "Changes dataset and optimizer state together; acquisition test, not isolated LR/batch effect"),
        "manifest": manifest, "physical_B": 4, "lr": 0.0006,
        "eos_weight": eos_weight, "training_cutoff_seconds": train_seconds, "hard_seconds": hard_seconds, "save_traces": True})
    artifacts.commit()
    end = owner["started_unix"] + hard_seconds - 30
    try:
        with timed_operation(output, "parent_four_row_likelihood"):
            model = load_model(str(parent), TaalQwen3Config.from_pretrained(parent), dtype=torch.float32).to("cuda")
            baseline = binding_likelihood(model, tokenizer, rows, output / "baseline-likelihood",
                                          time.monotonic() + min(600, max(0, end - time.time())))
            del model
            torch.cuda.empty_cache()
        if not baseline["complete"]:
            raise RuntimeError("Baseline likelihood incomplete; do not spend on training without its comparison")
        training = train_until_deadline(recipe, run.name, output, owner["started_unix"] + train_seconds,
                                        0, probe_policy="end-only")
        final = Path("checkpoints") / run.name / "final"
        final_metadata = checkpoint_metadata(final)
        if final_metadata["progress"]["step"] < 1:
            raise RuntimeError("No completed acquisition update")
        with timed_operation(output, "final_load_and_paired_audit"):
            model = load_model(str(final), TaalQwen3Config.from_pretrained(final), dtype=torch.float32).to("cuda")
            allocation = TimedAudit(end)
            provenance = {"checkpoint": str(final), "checkpoint_sha256": final_metadata["files"]["model.safetensors"],
                          "tokenizer": str(final), "stage": "tiny-fixed-binding-acquisition"}
            generations = {}
            for label, scale in (("reads-on", 1.0), ("reads-off", 0.0)):
                destination = output / "audit" / label
                complete = generation(model, tokenizer, provenance, rows, destination, allocation, scale, dataset / "manifest.json")
                if not complete:
                    break
                predictions = read_results(destination / "predictions.jsonl", "example_id")
                pairs = counterfactual_pairs(rows, predictions)
                pairs["scope"] = "Same-filler same-key training remaps; both members must answer correctly"
                generations[label] = {"accuracy": json.loads((destination / "accuracy.json").read_text())["strata"]["all"], "pairs": pairs}
            likelihood = binding_likelihood(model, tokenizer, rows, output / "final-likelihood",
                                            time.monotonic() + max(0, end - time.time()))
            validation = {}
            if eos_weight and likelihood["complete"] and len(generations) == 2:
                for label, scale in (("reads-on", 1.0), ("reads-off", 0.0)):
                    destination = output / "val-audit" / label
                    if not generation(model, tokenizer, provenance, splits["val"], destination, allocation,
                                      scale, dataset / "manifest.json"):
                        break
                    predictions = read_results(destination / "predictions.jsonl", "example_id")
                    pairs = counterfactual_pairs(splits["val"], predictions)
                    pairs["scope"] = "Disjoint keys only; same training vocabulary/filler/templates, not broad generalization"
                    validation[label] = {"accuracy": json.loads((destination / "accuracy.json").read_text())["strata"]["all"], "pairs": pairs}
                validation["likelihood"] = binding_likelihood(model, tokenizer, splits["val"], output / "val-likelihood",
                                                              time.monotonic() + max(0, end - time.time()), "val")
            del model
            torch.cuda.empty_cache()
        core_complete = len(generations) == 2 and likelihood["complete"]
        validation_complete = len(validation) == 3 and validation["likelihood"]["complete"] if eos_weight else None
        summary = {"complete": core_complete and (not eos_weight or validation_complete),
                   "training_audit_complete": core_complete, "training": training,
                   "update_timing": update_timing(output / "training-metrics-0.jsonl"),
                   "progress": final_metadata["progress"], "generation": generations,
                   "baseline_likelihood": baseline, "final_likelihood": likelihood,
                   "validation": validation, "validation_complete": validation_complete,
                   "wall_seconds": time.time() - owner["started_unix"], "automatic_continuation": False}
        atomic_json(output / "summary.json", summary)
        if summary["complete"]:
            copy_checkpoint(final, final.parent / "best", {"selection_scope": "tiny_training_acquisition_only",
                "selection_value": generations["reads-on"]["accuracy"]["exact_accuracy"]}, "/artifacts", "taal-runs")
        return summary
    finally:
        artifacts.commit()
        cache.commit()


@app.local_entrypoint()
def main(run_name: str, parent_checkpoint: str, parent_metadata_sha256: str, smoke_path: str, launch: bool = False,
         eos_weight: float = 0.0, train_minutes: int = 75, hard_minutes: int = 90):
    _, hard_seconds = binding_limits(eos_weight, train_minutes, hard_minutes)
    run = CloudRun(run_name, file_sha256(ROOT / "data/varied_retrieval/manifest.json"),
                   source_fingerprint(ROOT), "varied-answer-eos" if eos_weight else "varied-answer-only", hard_seconds / 3600, 1)
    request = {"run": asdict(run), "parent_checkpoint": parent_checkpoint,
               "parent_metadata_sha256": parent_metadata_sha256, "smoke_path": smoke_path,
               "physical_B": 4, "lr": 0.0006, "training_examples": 4,
               "max_gpu_hours": hard_seconds / 3600, "fresh_optimizer_stage": True,
               "eos_weight": eos_weight, "train_minutes": train_minutes, "hard_minutes": hard_minutes}
    print(json.dumps(request, indent=2), flush=True)
    if launch:
        call = pilot.with_options(timeout=hard_seconds).spawn(asdict(run), parent_checkpoint, parent_metadata_sha256,
                                                            smoke_path, eos_weight, train_minutes, hard_minutes)
        print("BINDING_PILOT_CALL " + call.object_id, flush=True)
        print(json.dumps(call.get()), flush=True)
