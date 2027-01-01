"""Frozen matched transfer cohorts and bounded, resumable traced evaluations."""

from dataclasses import asdict
import json
from pathlib import Path
import random
import time

import modal
import torch
from transformers import AutoTokenizer

from architectures.taal.qwen.configuration import TaalQwen3Config
from data.legacy.varied_retrieval import VariedRetrievalConfig, render
from evaluation.models import load_model
from evaluation.storage import atomic_json, ensure_manifest, file_sha256, read_results
from scripts.cloud_training import CloudRun, source_fingerprint
from scripts.modal_batching_pilots import TimedAudit
from scripts.modal_binding_learnability import binding_rows
from scripts.modal_binding_transfer import KNOWN, OLD_FILLER, transfer_config
from scripts.modal_learned_parity import checkpoint_receipt
from scripts.modal_training import ROOT, artifacts, cache, executions, image, prepare_workspace, volumes
from scripts.retrieval_exposure_audit import token_diagnostics
from scripts.retrieval_parallel_audit import load_baseline
from scripts.varied_retrieval import generation, timed_operation
from scripts.varied_retrieval_early_audit import counterfactual_pairs


CONDITIONS = ("trained_regression", "new_keys", "new_filler", "unseen_values", "longer_gap")
MODES = ("reads-on", "reads-off", "full-attention", "sliding-window")
FILLERS = (
    "A visitor walked beside the library. Several chairs stood near the entrance. ",
    "The gardener carried an empty basket. A narrow path led toward the greenhouse. ",
    "The station clock showed the afternoon hour. Passengers waited quietly by the platform. ",
    "Someone placed a notebook on the table. The curtains moved slightly in the breeze. ",
    "The delivery truck continued along the street. Shops were opening for the morning. ",
    "A wooden bridge crossed the stream. Leaves floated beneath the railing. ",
    "The museum guide paused beside a painting. Visitors listened from the next room. ",
    "The baker cleaned the counter. Several empty trays rested on the shelf. ",
    "A cyclist stopped near the park. The fountain made a steady sound. ",
    "The office lights turned on. A printer hummed beside the window. ",
    "The ferry moved away from the dock. A flag fluttered above the cabin. ",
    "A dog rested under the bench. The owner sat nearby reading a newspaper. ",
    "The carpenter measured a board. Tools were arranged neatly on the workbench. ",
    "A bus passed the corner store. The driver waited at the next intersection. ",
    "The classroom door was open. Blank sheets were stacked beside the chalkboard. ",
    "A traveler checked an empty suitcase. The hotel hallway was quiet. ",
)
WORDS = ("copper", "purple", "gentle", "hidden", "bright", "quiet", "winter", "summer", "velvet", "crystal",
         "paper", "golden", "orange", "violet", "marble", "wooden", "cotton", "frozen", "distant", "little")
NOUNS = ("lantern", "ocean", "window", "garden", "valley", "forest", "candle", "island", "basket", "feather",
         "mountain", "castle", "meadow", "harbor", "ribbon", "button", "blanket", "mirror", "planet", "village")
app = modal.App("taal-matched-generalization", include_source=False)


def matched_pair(tokenizer, family, key, values, filler_source, gap, condition, kind):
    config = VariedRetrievalConfig(gaps=(gap,), prefix_lengths=(0,), max_sequence_tokens=768)
    filler_ids = tokenizer.encode(filler_source * 160, add_special_tokens=False)
    rows = None
    for count in (gap, *(value for value in range(gap - 4, gap + 5) if value != gap)):
        for suffix in ("", ".", " x"):
            filler = tokenizer.decode(filler_ids[:count], skip_special_tokens=True) + suffix
            candidate = [render(tokenizer, config, f"generalization-{family}-{condition}", key, value, "", filler, 0, 0, {
                "split": "val", "variant": f"assignment{assignment}", "answer_kind": kind,
                "condition": condition, "matched_family": family,
                "value_exposure": "absent_original_training_corpus" if condition == "unseen_values" else "tiny_eos_training_value",
                "template_exposure": "familiar", "answerable": True,
                "requested_gap_tokens": gap, "requested_prefix_tokens": 0,
                "filler_source": "tiny_training_filler" if condition == "new_keys" else f"neutral_transfer_{family}",
            }) for assignment, value in enumerate(values)]
            if all(row["metadata"]["verified_gap_tokens"] == gap for row in candidate):
                rows = candidate
                break
        if rows is not None:
            break
    if rows is None:
        raise ValueError("Cannot construct exact token gap with this filler")
    left, right = rows
    a, b = left["metadata"]["fact_token_spans"][0]
    c, d = right["metadata"]["fact_token_spans"][0]
    if (any(row["metadata"]["verified_gap_tokens"] != gap for row in rows)
            or (a, b) != (c, d)
            or left["prompt_input_ids"][:a] != right["prompt_input_ids"][:c]
            or left["prompt_input_ids"][b:] != right["prompt_input_ids"][d:]
            or left["metadata"]["answer_token_count"] != right["metadata"]["answer_token_count"]
            or any(value in filler for value in values)):
        raise ValueError("Pair must change only an equal-token fact, preserve requested gap, and avoid filler leakage")
    return rows


def novel_values(tokenizer, corpus, kind, target_tokens, count, seed):
    rng = random.Random(seed)
    if kind == "words":
        candidates = [f"{word} {noun}" for word in WORDS for noun in NOUNS]
        rng.shuffle(candidates)
    else:
        candidates = [str(value) for value in rng.sample(range(100000, 1000000), 2000)]
    selected = []
    for candidate in candidates:
        if candidate in corpus or len(tokenizer.encode(" " + candidate, add_special_tokens=False)) != target_tokens:
            continue
        selected.append(candidate)
        if len(selected) == count:
            return selected
    raise ValueError("Insufficient novel, tokenizer-length-matched values; do not silently relax novelty")


def generalization_rows(tokenizer, training_rows, pairs_per_kind=8):
    if type(pairs_per_kind) is not int or not 1 <= pairs_per_kind <= 8:
        raise ValueError("Use one to eight pairs per value kind")
    trained = binding_rows(tokenizer, "train")
    corpus = "\n".join(row["prompt"] + "\n" + row["answer"] for row in [*training_rows, *trained])
    cohorts = {name: [] for name in CONDITIONS}
    for row in trained:
        row["metadata"].update(condition="trained_regression", value_exposure="tiny_eos_training_value",
                               matched_family=row["group_id"])
    cohorts["trained_regression"] = trained
    for kind_index, (kind, first, second) in enumerate(KNOWN):
        length = len(tokenizer.encode(" " + first, add_special_tokens=False))
        values = novel_values(tokenizer, corpus, kind, length, pairs_per_kind * 2, 20261201 + kind_index)
        for pair_index in range(pairs_per_kind):
            family = f"{kind}-{pair_index:02d}"
            key = f"TRANSFERDEC{kind_index}CASE{pair_index:02d}"
            if key in corpus:
                raise ValueError("Fresh transfer identifier occurs in training corpus")
            filler = FILLERS[kind_index * 8 + pair_index]
            settings = (
                ("new_keys", (first, second), OLD_FILLER, 192),
                ("new_filler", (first, second), filler, 192),
                ("unseen_values", tuple(values[2 * pair_index:2 * pair_index + 2]), filler, 192),
                ("longer_gap", (first, second), filler, 384),
            )
            for condition, answers, text, gap in settings:
                cohorts[condition].extend(matched_pair(tokenizer, family, key, answers, text, gap, condition, kind))
    validate_cohorts(cohorts)
    return cohorts


def validate_cohorts(cohorts):
    if tuple(cohorts) != CONDITIONS or len(cohorts["trained_regression"]) != 4:
        raise ValueError("Keep four exact trained regression rows separate from expanded transfer")
    counts = {len(cohorts[name]) for name in CONDITIONS[1:]}
    if len(counts) != 1 or next(iter(counts)) % 4:
        raise ValueError("Transfer cohorts must contain matched, balanced complete pairs")
    rows = [row for group in cohorts.values() for row in group]
    if len({row["example_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate question identities")
    for key, filler, value, longer in zip(*(cohorts[name] for name in CONDITIONS[1:])):
        if (len({row["metadata"]["query_key"] for row in (key, filler, value, longer)}) != 1
                or key["answer"] != filler["answer"] or filler["answer"] != longer["answer"]
                or filler["answer"] == value["answer"]
                or filler["metadata"]["answer_token_count"] != value["metadata"]["answer_token_count"]
                or filler["metadata"]["filler_text"] != value["metadata"]["filler_text"]
                or key["metadata"]["filler_text"] == filler["metadata"]["filler_text"]
                or any(row["metadata"]["verified_gap_tokens"] != 192 for row in (key, filler, value))
                or longer["metadata"]["verified_gap_tokens"] != 384):
            raise ValueError("Matched comparisons changed an unintended factor")


def write_cohorts(tokenizer, training_path, output, pairs_per_kind=8):
    training_path, output = Path(training_path), Path(output)
    training_rows = [json.loads(line) for line in training_path.read_text().splitlines()]
    cohorts = generalization_rows(tokenizer, training_rows, pairs_per_kind)
    output.mkdir(parents=True, exist_ok=True)
    ensure_manifest(output / "cohorts.json", cohorts)
    manifest = {
        "version": "matched-generalization-v1", "cohorts_sha256": file_sha256(output / "cohorts.json"),
        "training_corpus_sha256": file_sha256(training_path), "tokenizer_backend": json.loads(tokenizer.backend_tokenizer.to_str()),
        "special_tokens": tokenizer.special_tokens_map, "counts": {name: len(rows) for name, rows in cohorts.items()},
        "total_questions": sum(map(len, cohorts.values())), "matched_transfer_families": 2 * pairs_per_kind,
        "known_distinct_values": 4, "novel_distinct_values": 4 * pairs_per_kind, "kv_window": 128,
        "scope": "Four exact tiny-training regressions plus matched fresh-key transfer. Families share four known values; not independent evidence for arbitrary-value generalization.",
        "long_gap_scope": "Gap192 to384 extends the same filler source; added text and distance change together.",
        "exposure_reference": "Tiny EOS checkpoint plus original2048-row training corpus, not Qwen pretraining.",
        "comparisons": {"new_keys": "trained_regression (four shared reference rows)",
                        "new_filler": "new_keys", "unseen_values": "new_filler", "longer_gap": "new_filler"},
    }
    ensure_manifest(output / "manifest.json", manifest)
    return manifest


def likelihood_rows(rows, count):
    # Retain whole alternate-assignment pairs and alternate the value kinds.
    groups = {}
    for row in rows:
        groups.setdefault(row["metadata"]["answer_kind"], {}).setdefault(row["group_id"], []).append(row)
    by_kind = [list(families.values()) for families in groups.values()]
    ordered = []
    for index in range(max(map(len, by_kind))):
        for pairs in by_kind:
            if index < len(pairs):
                ordered.extend(pairs[index])
    return ordered[:count]


def audit_settings(modes, minutes, resume_attempt, likelihood_per_condition):
    if not modes or len(set(modes)) != len(modes) or any(mode not in MODES for mode in modes):
        raise ValueError("Choose distinct supported read or untouched-baseline modes")
    if not 5 <= minutes <= 120 or type(resume_attempt) is not int or not 0 <= resume_attempt <= 8:
        raise ValueError("Audits are bounded to5–120minutes with explicit numbered resume attempts")
    if likelihood_per_condition not in (0, 2, 4, 8):
        raise ValueError("Likelihood sample must be0,2,4or8 complete-pair rows per condition")


@app.function(image=image, gpu="A100-40GB", cpu=2, memory=32768, volumes=volumes,
              timeout=7200, retries=0, single_use_containers=True, max_containers=4)
def evaluate(request, checkpoint, weights_sha256, cohorts_path, cohorts_sha256,
             modes=("reads-on",), minutes=60, resume_attempt=0, likelihood_per_condition=4):
    modes = tuple(modes)
    audit_settings(modes, minutes, resume_attempt, likelihood_per_condition)
    run = CloudRun(**request)
    started = time.time()
    owner_key = f"generalization:{run.name}:{resume_attempt}"
    if not executions.put(owner_key, {"call_id": modal.current_function_call_id()}, skip_if_exists=True):
        raise ValueError("This explicit attempt already exists; no duplicate GPU execution")
    prepare_workspace(run)
    artifacts.reload()
    checkpoint, cohorts_path = Path(checkpoint), Path(cohorts_path)
    receipt = checkpoint_receipt(checkpoint, weights_sha256)
    if file_sha256(cohorts_path) != cohorts_sha256:
        raise ValueError("Frozen evaluation cohort hash differs")
    cohorts = json.loads(cohorts_path.read_text())
    validate_cohorts(cohorts)
    output = Path("output") / run.name
    metadata = json.loads((checkpoint / "training_metadata.json").read_text())
    transfer_config(metadata, output)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    dataset_manifest = json.loads(cohorts_path.with_name("manifest.json").read_text())
    if (dataset_manifest["cohorts_sha256"] != cohorts_sha256
            or dataset_manifest["tokenizer_backend"] != json.loads(tokenizer.backend_tokenizer.to_str())
            or dataset_manifest["special_tokens"] != tokenizer.special_tokens_map):
        raise ValueError("Frozen dataset manifest/tokenizer differs")
    manifest = output / "dataset-manifest.json"
    ensure_manifest(manifest, dataset_manifest)
    ensure_manifest(output / "request.json", {"checkpoint": receipt, "cohorts_sha256": cohorts_sha256,
                    "modes": list(modes), "max_new_tokens": 32, "likelihood_per_condition": likelihood_per_condition,
                    "source_sha256": run.source_sha256, "save_traces": True})
    allocation = TimedAudit(started + minutes * 60 - 30)
    summary = {"complete": False, "conditions": {}, "modes": list(modes),
               "planned_generations": sum(map(len, cohorts.values())) * len(modes),
               "max_new_tokens": 32, "attempt": resume_attempt}
    try:
        for mode in modes:
            if allocation.stopped():
                break
            with timed_operation(output, f"load_{mode}"):
                if mode in ("full-attention", "sliding-window"):
                    baseline_output = output / mode / "baseline"
                    baseline_output.mkdir(parents=True, exist_ok=True)
                    name = "u_full" if mode == "full-attention" else "u_sw128"
                    model, baseline_tokenizer, provenance = load_baseline(name, torch.device("cuda"), baseline_output,
                                                               cohorts["trained_regression"][0], "fp32")
                    if baseline_tokenizer.backend_tokenizer.to_str() != tokenizer.backend_tokenizer.to_str():
                        raise ValueError("Baseline tokenizer differs")
                else:
                    model = load_model(str(checkpoint), TaalQwen3Config.from_pretrained(checkpoint), dtype=torch.float32).to("cuda").eval()
                    provenance = {"checkpoint": str(checkpoint), "checkpoint_sha256": weights_sha256,
                                  "precision": "fp32", "tokenizer": str(checkpoint)}
            try:
                for condition, rows in cohorts.items():
                    destination = output / condition / mode
                    complete = generation(model, tokenizer, provenance, rows, destination, allocation,
                                          0.0 if mode == "reads-off" else 1.0, manifest, 32)
                    entry = {"complete": complete, "completed_predictions": len(read_results(destination / "predictions.jsonl", "example_id"))}
                    if complete:
                        pairs = counterfactual_pairs(rows, read_results(destination / "predictions.jsonl", "example_id"))
                        pairs["scope"] = "Same key/filler/query, equal-token alternate facts; shared known values across families"
                        entry.update(accuracy=json.loads((destination / "accuracy.json").read_text()), pairs=pairs)
                    if complete and mode == "reads-on" and likelihood_per_condition:
                        with timed_operation(output, f"likelihood_{condition}"):
                            entry["likelihood_complete"] = token_diagnostics(model, likelihood_rows(rows, likelihood_per_condition),
                                                                            destination / "likelihood", "loss", allocation)
                    summary["conditions"].setdefault(condition, {})[mode] = entry
                    summary["wall_seconds"] = time.time() - started
                    atomic_json(output / "summary.json", summary)
                    artifacts.commit()
                    if not complete or allocation.stopped():
                        break
            finally:
                del model
                torch.cuda.empty_cache()
        entries = [summary["conditions"].get(condition, {}).get(mode, {}) for condition in CONDITIONS for mode in modes]
        summary["generation_complete"] = all(entry.get("complete") is True for entry in entries)
        summary["complete"] = summary["generation_complete"] and all(entry.get("likelihood_complete", True) for entry in entries)
        summary["checkpoint_unchanged"] = checkpoint_receipt(checkpoint, weights_sha256) == receipt
        summary["wall_seconds"] = time.time() - started
        atomic_json(output / "summary.json", summary)
        atomic_json(output / f"attempt-{resume_attempt}.json", summary)
        return summary
    finally:
        artifacts.commit()
        cache.commit()


@app.local_entrypoint()
def main(run_name: str, checkpoint: str, weights_sha256: str, cohorts_path: str,
         cohorts_sha256: str, modes: str = "reads-on", minutes: int = 60,
         resume_attempt: int = 0, likelihood_per_condition: int = 4, launch: bool = False):
    selected = tuple(modes.split(","))
    audit_settings(selected, minutes, resume_attempt, likelihood_per_condition)
    run = CloudRun(run_name, file_sha256(ROOT / "data/varied_retrieval/manifest.json"),
                   source_fingerprint(ROOT), "varied-answer-eos", max(0.25, minutes / 60), 1)
    print(json.dumps({"request": asdict(run), "modes": selected, "minutes": minutes,
                      "cohorts_sha256": cohorts_sha256, "resume_attempt": resume_attempt}), flush=True)
    if launch:
        call = evaluate.with_options(timeout=minutes * 60).spawn(asdict(run), checkpoint, weights_sha256,
                        cohorts_path, cohorts_sha256, selected, minutes, resume_attempt, likelihood_per_condition)
        print("GENERALIZATION_CALL " + call.object_id, flush=True)
        print(json.dumps(call.get()), flush=True)
