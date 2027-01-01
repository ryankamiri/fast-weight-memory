"""Audit a fixed 64-example checkpoint without waiting for an epoch or opening test."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import signal

import torch
from transformers import AutoTokenizer

from architectures.taal.qwen.configuration import TaalQwen3Config
from data.retrieval import load_retrieval_splits
from evaluation.models import load_model
from evaluation.shared.__main__ import source_fingerprint, tokenizer_fingerprint
from evaluation.shared.benchmarks import exact_match
from evaluation.storage import atomic_json, ensure_manifest, file_sha256, read_results
from evaluation.taal.prefix_store import checkpoint_fingerprint
from scripts.retrieval_acquisition import validate_checkpoint
from scripts.retrieval_exposure_audit import Allocation, token_diagnostics
from scripts.retrieval_parallel_audit import release
from scripts.varied_retrieval import generation, timed_operation
from scripts.varied_retrieval_preflight import CAMPAIGN_ARMS, RECIPE_ROOT, check_recipes
from scripts.varied_retrieval_scoring import leading_value_correct, paired_comparison
from training.config import load_config
from training.retrieval_validation import select_probe_families
from utils.seed import seed_everything


EXPOSURE = 64


def early_cohorts(config):
    # This loader opens only the manifest, train and val. Test remains locked.
    splits, manifest = load_retrieval_splits(config.data)
    if manifest["generator_version"] != "varied-single-fact-v1":
        raise ValueError("Early audit requires the varied-retrieval dataset")

    if config.validation.probe_families != 8 or not config.data.preserve_order:
        raise ValueError("Early audit must preserve the fixed eight quick-probe families")

    cohorts = {
        "seen16": select_probe_families(splits["train"], 8),
        "val8": select_probe_families(splits["val"], 8),
    }
    if len(cohorts["seen16"]) != 16 or len(cohorts["val8"]) != 8:
        raise ValueError("Expected 16 seen and eight validation questions")

    consumed = splits["train"][:EXPOSURE]
    if len(consumed) != EXPOSURE or not {
        row["example_id"] for row in cohorts["seen16"]
    }.issubset({row["example_id"] for row in consumed}):
        raise ValueError("Seen probes must belong to the first 64 training examples")

    exposure = {
        "examples_seen": EXPOSURE,
        "tokens_seen": sum(len(row["input_ids"]) for row in consumed),
        "supervised_tokens_seen": sum(
            len(row["input_ids"]) - len(row["prompt_input_ids"]) for row in consumed
        ),
    }
    return cohorts, manifest, exposure


def check_checkpoint(recipe, checkpoint, config, exposure):
    if checkpoint.name in ("best", "final", "recovery") or checkpoint.is_symlink():
        raise ValueError("Use an immutable checkpoint copy, not a moving checkpoint name or symlink")

    accumulation = config.training.gradient_accumulation_steps
    if EXPOSURE % accumulation:
        raise ValueError("Expected complete accumulation groups at 64 examples")

    metadata = validate_checkpoint(recipe, checkpoint, expected_step=EXPOSURE // accumulation)
    progress = metadata["progress"]
    if progress["skipped_updates"] or any(progress[field] != value for field, value in exposure.items()):
        raise ValueError("Checkpoint must contain exactly 64 examples with no skipped updates")

    if not metadata.get("files") or "trainer_state.pt" not in metadata["files"]:
        raise ValueError("Early checkpoint needs a checksummed complete training state")

    return metadata


def counterfactual_pairs(rows, predictions):
    if set(predictions) != {row["example_id"] for row in rows}:
        raise ValueError("Counterfactual pair scoring requires every planned prediction")

    families = defaultdict(list)
    for row in rows:
        families[row["metadata"]["family_id"]].append(row)
    records = []
    for family, pair in families.items():
        if len(pair) != 2 or pair[0]["answer"] == pair[1]["answer"] or len({
            row["metadata"]["query_key"] for row in pair
        }) != 1:
            raise ValueError("Seen families require two different values assigned to the same key")

        hypotheses = [predictions[row["example_id"]]["hypothesis"] for row in pair]
        records.append({
            "family_id": family,
            "example_ids": [row["example_id"] for row in pair],
            "answers": [row["answer"] for row in pair], "hypotheses": hypotheses,
            "both_exact": all(exact_match(hypothesis, row["answer"]) for row, hypothesis in zip(pair, hypotheses)),
            "both_leading_value": all(leading_value_correct(hypothesis, row["answer"]) for row, hypothesis in zip(pair, hypotheses)),
            "same_prediction": hypotheses[0].strip().casefold() == hypotheses[1].strip().casefold(),
        })
    return {
        "families": len(records), "questions": len(rows), "records": records,
        **{field: sum(record[field] for record in records) for field in (
            "both_exact", "both_leading_value", "same_prediction"
        )},
        "scope": "Same key, different assigned values and different filler; not a filler-fixed remapping intervention",
    }


def likelihood_summary(rows, records):
    if set(records) != {row["example_id"] for row in rows}:
        raise ValueError("Likelihood summary requires every planned question")

    answer_nll_sum, eos_nll_sum, answer_tokens = 0.0, 0.0, 0
    for row in rows:
        record = records[row["example_id"]]
        losses = record["token_nll"]
        expected_tokens = len(row["input_ids"]) - len(row["prompt_input_ids"]) - 1
        if expected_tokens < 1 or record["label_tokens"] != expected_tokens or len(losses) != expected_tokens + 1:
            raise ValueError("Likelihood token counts differ from the saved answer and EOS")
        if not all(math.isfinite(value) for value in losses):
            raise ValueError("Non-finite likelihood diagnostic")

        answer_nll_sum += sum(losses[:-1])
        eos_nll_sum += losses[-1]
        answer_tokens += expected_tokens
    nll = answer_nll_sum / answer_tokens
    return {
        "questions": len(rows), "answer_tokens": answer_tokens, "eos_tokens": len(rows),
        "answer_token_nll": nll, "answer_perplexity": math.exp(nll) if nll < 700 else None,
        "eos_nll": eos_nll_sum / len(rows),
        "answer_and_eos_token_nll": (answer_nll_sum + eos_nll_sum) / (answer_tokens + len(rows)),
        "first_answer_token_correct": sum(record["first_label_token_correct"] for record in records.values()),
        "all_answer_tokens_correct": sum(record["all_label_tokens_correct"] for record in records.values()),
        "execution": "Full sequence, no cache, teacher-forced answer and EOS; distinct from greedy generation",
        "averaging": "Answer-token weighted NLL; EOS separately averaged over questions",
    }


def evaluate_cohorts(model, tokenizer, provenance, cohorts, output, allocation):
    results = {}
    for name, rows in cohorts.items():
        if not generation(model, tokenizer, provenance, rows, output / name, allocation):
            return None
        with timed_operation(output / f"{name}-loss", "teacher_forced_answer_and_eos"):
            if not token_diagnostics(model, rows, output / f"{name}-loss", "loss", allocation):
                return None
        results[name] = {
            "generation": json.loads((output / name / "accuracy.json").read_text())["strata"]["all"],
            "taxonomy": json.loads((output / name / "gap-analysis.json").read_text())["counts"],
            "likelihood": likelihood_summary(rows, read_results(output / f"{name}-loss/records.jsonl", "example_id")),
        }
    rows = cohorts["seen16"]
    if not generation(model, tokenizer, provenance, rows, output / "seen16-reads-off", allocation, 0.0):
        return None
    enabled = read_results(output / "seen16/predictions.jsonl", "example_id")
    disabled = read_results(output / "seen16-reads-off/predictions.jsonl", "example_id")
    results["seen16-reads-off"] = {
        "generation": json.loads((output / "seen16-reads-off/accuracy.json").read_text())["strata"]["all"],
        "taxonomy": json.loads((output / "seen16-reads-off/gap-analysis.json").read_text())["counts"],
    }
    results["counterfactual_pairs"] = {
        "reads_on": counterfactual_pairs(rows, enabled), "reads_off": counterfactual_pairs(rows, disabled),
    }
    results["reads_on_vs_off"] = paired_comparison(rows, enabled, disabled) | {
        "intervention": "Whole-episode memory reads disabled; normal write rules stay enabled",
    }
    return results


def audit(arm, checkpoint, output, allocation, device):
    check_recipes(arm)
    recipe = RECIPE_ROOT / f"varied_retrieval_{arm}.yaml"
    config = load_config(recipe)
    cohorts, manifest, exposure = early_cohorts(config)
    metadata = check_checkpoint(recipe, checkpoint, config, exposure)
    checkpoint_sha256 = checkpoint_fingerprint(checkpoint)
    metadata_sha256 = file_sha256(checkpoint / "training_metadata.json")
    request = {
        "arm": arm, "checkpoint": str(checkpoint), "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_metadata_sha256": metadata_sha256, "progress": metadata["progress"],
        "dataset_manifest_sha256": file_sha256(Path(config.data.manifest_path)),
        "source_sha256": source_fingerprint(), "precision": "fp32",
        "diagnostic_source_sha256": file_sha256(Path(__file__)),
        "recipe_sha256": file_sha256(recipe),
        "cohorts": {name: [row["example_id"] for row in rows] for name, rows in cohorts.items()},
        "save_traces": True, "test_evaluated": False,
    }
    ensure_manifest(output / "request.json", request)
    with timed_operation(output, "load_checkpoint"):
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        if json.loads(tokenizer.backend_tokenizer.to_str()) != manifest["tokenizer_backend"] or tokenizer.special_tokens_map != manifest["special_tokens"]:
            raise ValueError("Checkpoint tokenizer differs from the dataset")
        model_config = TaalQwen3Config.from_pretrained(checkpoint)
        if model_config.execution_precision != "fp32":
            raise ValueError("Early varied-retrieval audit requires FP32")
        model = load_model(str(checkpoint), model_config, dtype=torch.float32).to(device)
    provenance = request | {"tokenizer": str(checkpoint), "tokenizer_sha256": tokenizer_fingerprint(tokenizer)}
    try:
        with timed_operation(output, "early_audit") as timing:
            results = evaluate_cohorts(model, tokenizer, provenance, cohorts, output, allocation)
            timing["cohort_complete"] = results is not None
        if results is None:
            return False
        if checkpoint_fingerprint(checkpoint) != checkpoint_sha256 or file_sha256(checkpoint / "training_metadata.json") != metadata_sha256:
            raise ValueError("Checkpoint changed during the diagnostic")
        atomic_json(output / "summary.json", request | results)
        atomic_json(output / "complete.json", {
            "complete": True, "arm": arm, "step": metadata["progress"]["step"],
            "examples_seen": EXPOSURE, "generated_questions": 40,
            "teacher_forced_questions": 24, "seen_counterfactual_pairs": 8,
            "save_traces": True, "test_evaluated": False,
        })
        return True
    finally:
        del model
        release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=CAMPAIGN_ARMS, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    seed_everything(42)
    allocation = Allocation()
    for signum in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(signum, allocation.signal)
    complete = audit(args.arm, args.checkpoint, args.output_dir, allocation, torch.device(args.device))
    if not complete:
        if allocation.timed_out:
            raise SystemExit(75)
        raise RuntimeError("Early audit interrupted; no completion receipt written")


if __name__ == "__main__":
    main()
