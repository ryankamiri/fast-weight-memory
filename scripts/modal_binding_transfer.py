"""Bounded, preregistered transfer generations after tiny binding acquisition."""

from dataclasses import asdict
import copy
import json
from pathlib import Path
import time

import modal
import torch
import yaml
from transformers import AutoTokenizer

from architectures.taal.qwen.configuration import TaalQwen3Config
from data.legacy.varied_retrieval import VariedRetrievalConfig, render
from evaluation.models import load_model
from evaluation.storage import atomic_json, file_sha256, read_results
from scripts.cloud_training import CloudRun, source_fingerprint
from scripts.modal_batching_pilots import TimedAudit
from scripts.modal_learned_parity import checkpoint_receipt
from scripts.modal_training import ROOT, artifacts, cache, executions, image, prepare_workspace, volumes
from scripts.retrieval_parallel_audit import load_baseline
from scripts.varied_retrieval import generation
from scripts.varied_retrieval_early_audit import counterfactual_pairs
from training.config import load_config, CausalLMLossConfig


HARD_SECONDS = 1200
CONDITIONS = ("new_keys", "new_filler", "unseen_values")
KNOWN = (("words", "amber anchor", "silver river"), ("digits", "314159", "271828"))
UNSEEN = (("words", "copper lantern", "purple ocean"), ("digits", "582604", "936175"))
OLD_FILLER = "The weather remained calm. The road continued past the quiet fields. "
NEW_FILLER = "A visitor walked beside the library. Several chairs stood near the entrance. The afternoon passed without an event. "
app = modal.App("taal-tiny-binding-transfer", include_source=False)


def transfer_rows(tokenizer):
    config = VariedRetrievalConfig(gaps=(192,), prefix_lengths=(0,), max_sequence_tokens=512)
    cohorts = {}
    for condition in CONDITIONS:
        values = UNSEEN if condition == "unseen_values" else KNOWN
        filler_source = OLD_FILLER if condition == "new_keys" else NEW_FILLER
        filler_ids = tokenizer.encode(filler_source * 80, add_special_tokens=False)
        rows = []
        for pair_index, (kind, first, second) in enumerate(values):
            key = f"TRANSFERFRESH{pair_index}"
            count = 192
            for attempt in range(12):
                filler = tokenizer.decode(filler_ids[:count], skip_special_tokens=True)
                pair = [render(tokenizer, config, f"transfer-{condition}-{kind}", key, value, "", filler, 0, 0,
                               {"split": "val", "variant": f"assignment{i}", "answer_kind": kind,
                                "value_exposure": "unseen" if condition == "unseen_values" else "known",
                                "condition": condition, "answerable": True, "template_exposure": "familiar",
                                "requested_gap_tokens": 192, "requested_prefix_tokens": 0,
                                "filler_source": "fixed-neutral-synthetic" if condition == "new_keys" else "fresh-neutral-synthetic"})
                        for i, value in enumerate((first, second))]
                delta = 192 - pair[0]["metadata"]["verified_gap_tokens"]
                if delta == 0:
                    break
                count += delta
            left, right = pair
            a, b = left["metadata"]["fact_token_spans"][0]
            c, d = right["metadata"]["fact_token_spans"][0]
            if (any(row["metadata"]["verified_gap_tokens"] != 192 for row in pair)
                    or (a, b) != (c, d)
                    or left["prompt_input_ids"][:a] != right["prompt_input_ids"][:c]
                    or left["prompt_input_ids"][b:] != right["prompt_input_ids"][d:]
                    or left["metadata"]["answer_token_count"] != right["metadata"]["answer_token_count"]
                    or any(value in filler for value in (first, second))):
                raise ValueError("Transfer pairs require equal-token facts, identical remainder and gap192 without leakage")
            rows.extend(pair)
        cohorts[condition] = rows
    for known, unseen in zip(cohorts["new_filler"], cohorts["unseen_values"]):
        if known["metadata"]["answer_token_count"] != unseen["metadata"]["answer_token_count"]:
            raise ValueError("Unseen values must match known answer token lengths")
    return cohorts


def transfer_config(metadata, output):
    settings = copy.deepcopy(metadata["training_config"])
    objective = settings["loss"].pop("objective", "causal_lm")
    output.mkdir(parents=True, exist_ok=True)
    path = output / "checkpoint-training-config.yaml"
    path.write_text(yaml.safe_dump(settings, sort_keys=False))
    config = load_config(path)
    if (objective != "causal_lm" or not isinstance(config.loss, CausalLMLossConfig)
            or config.loss.eos_weight != 1 or config.model.execution_precision != "fp32"
            or config.model.working_memory_size != 128):
        raise ValueError("Transfer audit requires validated EOS1 FP32 KV128 checkpoint config")
    return config


@app.function(image=image, gpu="A100-40GB", cpu=2, memory=32768, volumes=volumes,
              timeout=HARD_SECONDS, retries=0, single_use_containers=True)
def evaluate(request, checkpoint, weights_sha256, baseline_only=False, max_new_tokens=16):
    if max_new_tokens not in (16, 32) or (max_new_tokens != 16 and not baseline_only):
        raise ValueError("32-token sensitivity is full-attention only; primary contract remains16")
    run = CloudRun(**request)
    key = f"binding-transfer:{run.name}"
    if not executions.put(key, {"call_id": modal.current_function_call_id()}, skip_if_exists=True):
        raise ValueError("Transfer run already attempted; no retry or duplicate spending")
    started = time.time()
    prepare_workspace(run)
    checkpoint = Path(checkpoint)
    receipt = checkpoint_receipt(checkpoint, weights_sha256)
    metadata = json.loads((checkpoint / "training_metadata.json").read_text())
    output = Path("output") / run.name
    output.mkdir(parents=True, exist_ok=True)
    transfer_config(metadata, output)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    cohorts = transfer_rows(tokenizer)
    atomic_json(output / "examples.json", cohorts)
    manifest = output / "dataset-manifest.json"
    atomic_json(manifest, {"conditions": CONDITIONS, "examples_sha256": file_sha256(output / "examples.json"),
                          "gap": 192, "kv_window": 128, "max_new_tokens": max_new_tokens, "rows": 12})
    atomic_json(output / "request.json", {"run": request, "checkpoint": receipt, "planned_generations": 12 if baseline_only else 36,
                                         "scope": "Small fixed transfer diagnostic, not broad benchmark or trained-vocabulary generalization"})
    artifacts.commit()
    hard_seconds = 300 if baseline_only else HARD_SECONDS
    allocation = TimedAudit(started + hard_seconds - 30)
    modes = ("full-attention",) if baseline_only else ("reads-on", "reads-off", "full-attention")
    summary = {"complete": False, "conditions": {}, "planned_generations": 12 * len(modes), "max_new_tokens": max_new_tokens}
    try:
        for mode in modes:
            if allocation.stopped():
                break
            if mode == "full-attention":
                base_output = output / "baseline"
                base_output.mkdir(parents=True, exist_ok=True)
                model, baseline_tokenizer, provenance = load_baseline("u_full", torch.device("cuda"), base_output, cohorts["new_keys"][0], "fp32")
                if baseline_tokenizer.backend_tokenizer.to_str() != tokenizer.backend_tokenizer.to_str():
                    raise ValueError("Baseline tokenizer differs")
            else:
                model = load_model(str(checkpoint), TaalQwen3Config.from_pretrained(checkpoint), dtype=torch.float32).to("cuda")
                provenance = {"checkpoint": str(checkpoint), "checkpoint_sha256": weights_sha256,
                              "precision": "fp32", "tokenizer": str(checkpoint)}
            try:
                for condition, rows in cohorts.items():
                    destination = output / condition / mode
                    complete = generation(model, tokenizer, provenance, rows, destination, allocation,
                                          0.0 if mode == "reads-off" else 1.0, manifest, max_new_tokens)
                    entry = {"complete": complete, "completed_predictions": len(read_results(destination / "predictions.jsonl", "example_id"))}
                    if complete:
                        entry.update(accuracy=json.loads((destination / "accuracy.json").read_text()),
                                     pairs=counterfactual_pairs(rows, read_results(destination / "predictions.jsonl", "example_id")))
                    summary["conditions"].setdefault(condition, {})[mode] = entry
                    summary["wall_seconds"] = time.time() - started
                    atomic_json(output / "summary.json", summary)
                    artifacts.commit()
                    if not complete:
                        break
            finally:
                del model
                torch.cuda.empty_cache()
        summary["complete"] = sum(entry["complete"] for modes in summary["conditions"].values() for entry in modes.values()) == 3 * len(modes)
        summary["checkpoint_unchanged"] = checkpoint_receipt(checkpoint, weights_sha256) == receipt
        summary["wall_seconds"] = time.time() - started
        atomic_json(output / "summary.json", summary)
        return summary
    finally:
        artifacts.commit()
        cache.commit()


@app.local_entrypoint()
def main(run_name: str, checkpoint: str, weights_sha256: str, launch: bool = False, baseline_only: bool = False, max_new_tokens: int = 16):
    if max_new_tokens not in (16, 32) or (max_new_tokens != 16 and not baseline_only):
        raise ValueError("32-token sensitivity is full-attention only")
    hard_seconds = 300 if baseline_only else HARD_SECONDS
    run = CloudRun(run_name, file_sha256(ROOT / "data/varied_retrieval/manifest.json"),
                   source_fingerprint(ROOT), "varied-answer-only", max(0.25, hard_seconds / 3600), 1)
    print(json.dumps({"run": asdict(run), "conditions": CONDITIONS, "rows": 12,
                      "generations": 12 if baseline_only else 36, "hard_seconds": hard_seconds, "max_new_tokens": max_new_tokens}), flush=True)
    if launch:
        call = evaluate.with_options(timeout=hard_seconds).spawn(asdict(run), checkpoint, weights_sha256, baseline_only, max_new_tokens)
        print("TRANSFER_CALL " + call.object_id, flush=True)
        print(json.dumps(call.get()), flush=True)
