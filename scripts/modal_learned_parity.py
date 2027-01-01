"""Bounded learned-checkpoint FP32 full/cached replay on two fixed examples."""

from dataclasses import asdict
import gc
import json
from pathlib import Path
import time

import modal
import torch
from transformers import AutoTokenizer

from architectures.taal.qwen.configuration import TaalQwen3Config
from evaluation.models import load_model
from evaluation.shared.retrieval_diagnostics import answer_loss, compare_logits
from evaluation.storage import atomic_json, ensure_manifest, file_sha256
from evaluation.legacy.taal.execution_parity import compare_execution, execute_path
from scripts.cloud_training import CloudRun, source_fingerprint
from scripts.modal_training import ROOT, artifacts, cache, executions, image, prepare_workspace, volumes
from scripts.retrieval_execution_parity import compare_kv, prediction_details
from training.train import configure_trainable_parameters
from utils.seed import seed_everything


PATHS = ("full_eval", "full_train", "full_cache", "blocked")
HARD_SECONDS = 30 * 60
START_WORK_SECONDS = 25 * 60
app = modal.App("taal-learned-checkpoint-fp32-path-parity", include_source=False)


def select_rows(rows):
    if len(rows) < 2 or len({row["example_id"] for row in rows}) != len(rows):
        raise ValueError("Need distinct training examples")
    ordered = sorted(rows, key=lambda row: (len(row["input_ids"]), row["example_id"]))
    return [ordered[0], ordered[-1]]


def checkpoint_receipt(checkpoint, expected_sha256):
    if len(expected_sha256) != 64 or any(c not in "0123456789abcdef" for c in expected_sha256):
        raise ValueError("Expected a lowercase SHA256 of the learned checkpoint weights")
    metadata = json.loads((checkpoint / "training_metadata.json").read_text())
    if type(metadata.get("progress", {}).get("step")) is not int or metadata["progress"]["step"] <= 0:
        raise ValueError("Diagnostic requires a learned checkpoint with a completed optimizer update")
    actual = file_sha256(checkpoint / "model.safetensors")
    if actual != expected_sha256 or metadata.get("files", {}).get("model.safetensors") != actual:
        raise ValueError("Checkpoint weights differ from the requested or recorded SHA256")
    return {"checkpoint": str(checkpoint), "weights_sha256": actual,
            "metadata_sha256": file_sha256(checkpoint / "training_metadata.json"),
            "config_sha256": file_sha256(checkpoint / "config.json"),
            "progress": metadata["progress"]}


def logit_details(logits, labels, tokenizer):
    details = prediction_details(logits, labels, tokenizer)
    losses = answer_loss(logits, labels)
    details["answer_only_nll"] = losses.label_nll
    details["eos_nll"] = losses.eos_nll
    # Training masks EOS's numerator but preserves the answer-plus-EOS denominator.
    details["training_eos_zero_objective"] = sum(losses.token_nll[:-1]) / len(labels)
    gold_logits = logits.gather(1, labels[:, None]).squeeze(1)
    details["gold_token_ranks"] = (1 + (logits > gold_logits[:, None]).sum(-1)).tolist()
    details["rank_convention"] = "one plus count of logits strictly greater than gold; ties share rank"
    return details


def run_replay(model, tokenizer, rows, output, deadline, persist=lambda: None):
    output.mkdir(parents=True, exist_ok=True)
    ensure_manifest(output / "examples.json", rows)
    summary = {"complete": False, "precision": "fp32_auto", "paths": list(PATHS),
               "optimizer_updates": 0, "free_generation": False, "cases": [],
               "trace_kind": "answer logits, first differing stage vectors and final-state difference summaries",
               "scope": "B1 identical gold tokens; not large-batch parity or long-run training equivalence",
               "full_train_loss": "Existing execution helper reports fused answer-plus-EOS loss; EOS-zero training objective is reconstructed separately from identical logits"}
    atomic_json(output / "summary.json", summary)
    for row in rows:
        case = {"example_id": row["example_id"], "input_tokens": len(row["input_ids"]), "paths": {}}
        summary["cases"].append(case)
        reference = None
        cached_kv = None
        labels = torch.tensor(row["input_ids"][len(row["prompt_input_ids"]):])
        directory = output / row["example_id"]
        directory.mkdir(exist_ok=True)
        for path in PATHS:
            if time.monotonic() >= deadline:
                summary["stop_reason"] = "no_new_path_deadline"
                atomic_json(output / "summary.json", summary)
                persist()
                return summary
            started = time.perf_counter()
            result = execute_path(model, row, path, "fp32_auto")
            details = logit_details(result.logits, labels, tokenizer)
            details.update(wall_seconds=time.perf_counter() - started, settings=result.settings,
                           fused_answer_and_eos_loss=result.fused_loss)
            artifact = directory / f"{path}-logits.pt"
            torch.save({"logits": result.logits, "labels": labels}, artifact)
            details["logits_sha256"] = file_sha256(artifact)
            if path == "full_eval":
                reference = result
            else:
                comparison = compare_execution(reference, result, labels)
                details["comparison_to_full_eval"] = comparison["metrics"]
                if path == "full_cache":
                    cached_kv = result.kv
                if path == "blocked":
                    details["kv_vs_full_cache"] = compare_kv(cached_kv, result.kv)
                # Keep only first-divergence vectors, never all token/layer features.
                torch.save(comparison["snapshots"], directory / f"{path}-first-differences.pt")
                del comparison, result
            case["paths"][path] = details
            atomic_json(output / "summary.json", summary)
            persist()
            print(json.dumps({"example": row["example_id"], "path": path,
                              "seconds": details["wall_seconds"], "answer_nll": details["answer_only_nll"]}), flush=True)
        del reference, cached_kv
        gc.collect()
        if next(model.parameters()).is_cuda:
            torch.cuda.empty_cache()
    summary["complete"] = True
    summary["all_logit_comparisons_passed"] = all(
        item["comparison_to_full_eval"]["passed"] for case in summary["cases"]
        for name, item in case["paths"].items() if name != "full_eval")
    atomic_json(output / "summary.json", summary)
    persist()
    return summary


@app.function(image=image, gpu="A100-40GB", cpu=2, memory=32768, volumes=volumes,
              timeout=HARD_SECONDS, retries=0, single_use_containers=True)
def diagnose(request, checkpoint_path, expected_sha256):
    checkpoint = Path(checkpoint_path)
    if not checkpoint.parts or checkpoint.is_absolute() or ".." in checkpoint.parts or checkpoint.parts[0] != "checkpoints":
        raise ValueError("Checkpoint must be a relative checkpoints/ path")
    run = CloudRun(**request)
    key = f"learned-parity:{run.name}"
    owner = {"call_id": modal.current_function_call_id(), "source_sha256": run.source_sha256,
             "checkpoint": checkpoint_path, "weights_sha256": expected_sha256}
    executions.put(key, owner | {"started_unix": time.time()}, skip_if_exists=True)
    saved_owner = executions[key]
    if any(saved_owner[k] != v for k, v in owner.items()):
        raise ValueError("Diagnostic run already belongs to a different call or checkpoint")
    deadline = time.monotonic() + max(0, saved_owner["started_unix"] + START_WORK_SECONDS - time.time())
    prepare_workspace(run)
    output = Path("output") / run.name
    output.mkdir(parents=True, exist_ok=True)
    try:
        if time.monotonic() >= deadline:
            raise TimeoutError("Original diagnostic start-work budget expired")
        before = checkpoint_receipt(checkpoint, expected_sha256)
        ensure_manifest(output / "request.json", {"run": request, **before,
                                                   "hard_seconds": HARD_SECONDS, "save_traces": True})
        config = TaalQwen3Config.from_pretrained(checkpoint)
        if config.execution_precision != "fp32" or config.memory_chunk_size != 1:
            raise ValueError("Learned replay requires the current FP32/C1 checkpoint")
        seed_everything(42)
        started = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        model = load_model(str(checkpoint), config, dtype=torch.float32).to("cuda")
        configure_trainable_parameters(model, "taal_only")
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        manifest = json.loads(Path("data/varied_retrieval/manifest.json").read_text())
        if json.loads(tokenizer.backend_tokenizer.to_str()) != manifest["tokenizer_backend"]:
            raise ValueError("Checkpoint tokenizer differs from the frozen dataset")
        if tokenizer.special_tokens_map != manifest["special_tokens"]:
            raise ValueError("Checkpoint special tokens differ from the frozen dataset")
        rows = select_rows([json.loads(line) for line in Path("data/varied_retrieval/train.jsonl").read_text().splitlines()])
        atomic_json(output / "runtime.json", {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                                              "cuda": torch.version.cuda, "load_seconds": time.perf_counter() - started})
        result = run_replay(model, tokenizer, rows, output, deadline, artifacts.commit)
        if checkpoint_receipt(checkpoint, expected_sha256) != before:
            raise ValueError("Checkpoint changed during diagnostic")
        atomic_json(output / "complete.json", {"complete": result["complete"], "checkpoint_unchanged": True,
                                               "elapsed_seconds": time.time() - saved_owner["started_unix"]})
        return result
    except Exception as error:
        atomic_json(output / "error.json", {"type": type(error).__name__, "error": str(error),
                                            "elapsed_seconds": time.time() - saved_owner["started_unix"]})
        raise
    finally:
        artifacts.commit()
        cache.commit()


def run_full_prompt_followup(model, tokenizer, reference, output, deadline, persist=lambda: None):
    original = json.loads((reference / "summary.json").read_text())
    if original.get("complete") is not True:
        raise ValueError("Original path diagnostic must be complete")
    rows = json.loads((reference / "examples.json").read_text())
    row = max(rows, key=lambda item: (len(item["input_ids"]), item["example_id"]))
    case = next(item for item in original["cases"] if item["example_id"] == row["example_id"])
    references = {}
    labels = torch.tensor(row["input_ids"][len(row["prompt_input_ids"]):])
    for path in ("full_eval", "blocked"):
        artifact = reference / row["example_id"] / f"{path}-logits.pt"
        if file_sha256(artifact) != case["paths"][path]["logits_sha256"]:
            raise ValueError("Original reference logits changed")
        saved = torch.load(artifact, map_location="cpu", weights_only=True)
        if not torch.equal(saved["labels"], labels):
            raise ValueError("Original reference labels differ from fixed row")
        references[path] = saved["logits"]
    output.mkdir(parents=True, exist_ok=True)
    ensure_manifest(output / "examples.json", [row])
    if time.monotonic() >= deadline:
        raise TimeoutError("Follow-up no-new-path deadline reached")
    started = time.perf_counter()
    result = execute_path(model, row, "full_prompt_then_decode", "fp32_auto", record=True)
    report = logit_details(result.logits, labels, tokenizer)
    report.update(complete=True, example_id=row["example_id"], path="full_prompt_then_decode",
                  input_tokens=len(row["input_ids"]), prompt_tokens=len(row["prompt_input_ids"]),
                  attention_window=model.config.working_memory_size, settings=result.settings,
                  wall_seconds=time.perf_counter() - started, tokens_seen=result.tokens_seen,
                  observer_hooks=True, optimizer_updates=0, free_generation=False,
                  scope="Single direct full prompt followed by identical gold-token cached decoding; attention window unchanged",
                  observer_caveat="Same execution recorder as original references; no independent observer-off control")
    torch.save({"logits": result.logits, "labels": labels}, output / "full_prompt_then_decode-logits.pt")
    report["logits_sha256"] = file_sha256(output / "full_prompt_then_decode-logits.pt")
    report["comparisons"] = {}
    for path, logits in references.items():
        report["comparisons"][path] = compare_logits(logits, result.logits, labels, answer_loss(logits, labels).combined_nll)
        report["comparisons"][path]["first_answer"] = {
            "max_abs_logit_difference": float((logits[0] - result.logits[0]).abs().max()),
            "probability_total_variation": float((logits[0].softmax(-1) - result.logits[0].softmax(-1)).abs().sum() / 2),
            "same_argmax": bool(logits[0].argmax() == result.logits[0].argmax()),
        }
    report["retained_kv_positions"] = {str(layer): state["positions"].tolist() for layer, state in result.kv.items()}
    atomic_json(output / "summary.json", report)
    persist()
    return report


@app.function(image=image, gpu="A100-40GB", cpu=2, memory=32768, volumes=volumes,
              timeout=10 * 60, retries=0, single_use_containers=True)
def followup(request, reference_path):
    reference = Path(reference_path)
    if not reference.parts or reference.is_absolute() or ".." in reference.parts or reference.parts[0] != "output":
        raise ValueError("Reference must be a relative output/ path")
    run = CloudRun(**request)
    key = f"learned-parity-fullprompt:{run.name}"
    owner = {"call_id": modal.current_function_call_id(), "source_sha256": run.source_sha256,
             "reference": reference_path}
    executions.put(key, owner | {"started_unix": time.time()}, skip_if_exists=True)
    saved_owner = executions[key]
    if any(saved_owner[k] != value for k, value in owner.items()):
        raise ValueError("Follow-up already belongs to a different call or reference")
    deadline = time.monotonic() + max(0, saved_owner["started_unix"] + 8 * 60 - time.time())
    prepare_workspace(run)
    output = Path("output") / run.name
    output.mkdir(parents=True, exist_ok=True)
    try:
        if time.monotonic() >= deadline:
            raise TimeoutError("Original follow-up start-work budget expired")
        original_request = json.loads((reference / "request.json").read_text())
        checkpoint = Path(original_request["checkpoint"])
        if checkpoint.is_absolute() or ".." in checkpoint.parts or checkpoint.parts[0] != "checkpoints":
            raise ValueError("Original checkpoint must be relative to checkpoints/")
        before = checkpoint_receipt(checkpoint, original_request["weights_sha256"])
        if before["metadata_sha256"] != original_request["metadata_sha256"] or before["config_sha256"] != original_request["config_sha256"]:
            raise ValueError("Checkpoint metadata or configuration changed since original replay")
        ensure_manifest(output / "request.json", {"run": request, "reference": reference_path,
                        "reference_summary_sha256": file_sha256(reference / "summary.json"), **before,
                        "hard_seconds": 600, "save_traces": True})
        config = TaalQwen3Config.from_pretrained(checkpoint)
        if config.execution_precision != "fp32" or config.memory_chunk_size != 1:
            raise ValueError("Follow-up requires original FP32/C1 checkpoint")
        seed_everything(42)
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        model = load_model(str(checkpoint), config, dtype=torch.float32).to("cuda")
        result = run_full_prompt_followup(model, tokenizer, reference, output, deadline, artifacts.commit)
        if checkpoint_receipt(checkpoint, original_request["weights_sha256"]) != before:
            raise ValueError("Checkpoint changed during follow-up")
        atomic_json(output / "complete.json", {"complete": True, "checkpoint_unchanged": True,
                                               "elapsed_seconds": time.time() - saved_owner["started_unix"]})
        return result
    except Exception as error:
        atomic_json(output / "error.json", {"type": type(error).__name__, "error": str(error)})
        raise
    finally:
        artifacts.commit()
        cache.commit()


def followup_main(reference: str, run_name: str, launch: bool = False):
    run = CloudRun(run_name, file_sha256(ROOT / "data/varied_retrieval/manifest.json"),
                   source_fingerprint(ROOT), "varied-answer-only", 0.25, 1)
    print(json.dumps({"run": asdict(run), "reference": reference,
                      "cloud_request_allowance_hours": 0.25, "actual_hard_seconds": 600,
                      "maximum_gpu_hours": 1 / 6, "paths": ["full_prompt_then_decode"],
                      "optimizer_updates": 0, "free_generation": False}, indent=2), flush=True)
    if launch:
        call = followup.spawn(asdict(run), reference)
        print(f"LEARNED_PARITY_FOLLOWUP_CALL {call.object_id}", flush=True)
        print(json.dumps(call.get(), indent=2), flush=True)


@app.local_entrypoint()
def main(checkpoint: str = "", weights_sha256: str = "", run_name: str = "", launch: bool = False,
         followup_reference: str = ""):
    if followup_reference:
        if checkpoint or weights_sha256:
            raise ValueError("Follow-up inherits its checkpoint and hash from the original diagnostic")
        return followup_main(followup_reference, run_name, launch)
    if not checkpoint or not weights_sha256:
        raise ValueError("Original diagnostic requires checkpoint and weights SHA256")
    run = CloudRun(run_name, file_sha256(ROOT / "data/varied_retrieval/manifest.json"),
                   source_fingerprint(ROOT), "varied-answer-only", HARD_SECONDS / 3600, 1)
    print(json.dumps({"run": asdict(run), "checkpoint": checkpoint, "weights_sha256": weights_sha256,
                      "maximum_gpu_hours": HARD_SECONDS / 3600, "optimizer_updates": 0,
                      "free_generation": False, "paths": list(PATHS)}, indent=2), flush=True)
    if launch:
        call = diagnose.spawn(asdict(run), checkpoint, weights_sha256)
        print(f"LEARNED_PARITY_CALL {call.object_id}", flush=True)
        print(json.dumps(call.get(), indent=2), flush=True)
