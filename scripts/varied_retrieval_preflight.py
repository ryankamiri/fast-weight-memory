"""Validate the varied retrieval data and matched EOS recipes before compute."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast
import yaml

from data.balanced_retrieval import SPLITS, token_span
from data.taal_conflict_control import MODEL_ID, MODEL_REVISION
from data.taal_workshop import SOURCE_REVISION
from data.varied_retrieval import ABSTENTION, FACT_TEMPLATES, QUERY_TEMPLATES, ROOT, VERSION, VariedRetrievalConfig
from evaluation.storage import file_sha256
from training.config import TrainingConfig, load_config


RECIPE_ROOT = Path("training/configs/taal")
ARMS = ("answer_only", "answer_eos")
CAMPAIGN_ARMS = (*ARMS, "lr6e4", "paired_ga2", "input_rmsnorm", "slow_cosine")
EPOCH_STEPS = (2048, 4096, 6144)
EPOCH_PHASES = tuple(f"epoch-{epoch}" for epoch in range(1, len(EPOCH_STEPS) + 1))


def epoch_steps(config: TrainingConfig, train_examples: int = 2048) -> tuple[int, ...]:
    if config.data.batch_size != 1:
        raise ValueError("Variable-length retrieval requires physical B1")

    accumulation = config.training.gradient_accumulation_steps
    if type(accumulation) is not int or accumulation < 1 or train_examples % accumulation:
        raise ValueError("Every epoch must contain complete gradient-accumulation groups")

    updates_per_epoch = train_examples // accumulation
    steps = tuple(updates_per_epoch * epoch for epoch in range(1, len(EPOCH_PHASES) + 1))
    if config.training.max_steps != steps[-1] or config.scheduler.schedule_steps != steps[-1]:
        raise ValueError("Varied retrieval requires three matched example passes and one LR schedule")

    if not set(steps).issubset(config.checkpoints.save_steps):
        raise ValueError("Every epoch needs a retained full-state checkpoint")

    if not config.training.save_traces or not config.checkpoints.save_training_state:
        raise ValueError("Traces and complete training recovery must be enabled")
    return steps


def check_recipes(arm: str | None = None):
    if arm is not None:
        if arm not in CAMPAIGN_ARMS:
            raise ValueError(f"Unknown varied-retrieval campaign arm: {arm}")

        reference_path = RECIPE_ROOT / "varied_retrieval_answer_only.yaml"
        recipe_path = RECIPE_ROOT / f"varied_retrieval_{arm}.yaml"
        reference = yaml.safe_load(reference_path.read_text())
        candidate = yaml.safe_load(recipe_path.read_text())
        expected = deepcopy(reference)
        changes = {"wandb.name": f"varied-retrieval-{arm.replace('_', '-')}"}
        if arm == "answer_eos":
            changes["loss.eos_weight"] = 1.0
        elif arm == "lr6e4":
            changes.update({"optimizer.lr": 0.0006, "scheduler.final_lr": 0.0006})
        elif arm == "paired_ga2":
            # Match examples and warmup exposure. Only LR follows sqrt(B); Adam's
            # betas and epsilon remain fixed, so this is not full SDE scaling.
            lr = reference["optimizer"]["lr"] * math.sqrt(2)
            changes.update({
                "optimizer.lr": lr, "scheduler.final_lr": lr,
                "training.gradient_accumulation_steps": 2,
                "training.max_steps": 3072, "scheduler.schedule_steps": 3072,
                "scheduler.warmup_steps": 5, "training.eval_every_steps": 128,
                "checkpoints.save_steps": [128, 256, 512, 1024, 2048, 3072],
            })
        elif arm == "input_rmsnorm":
            changes["model.memory_pre_rmsnorm"] = True
        elif arm == "slow_cosine":
            changes["scheduler.final_lr"] = 0.00003
        changed_fields = []
        for field, value in changes.items():
            section, name = field.split(".")
            expected[section][name] = value
            if value != reference[section][name]:
                changed_fields.append(field)
        if candidate != expected:
            raise ValueError(f"Campaign arm {arm} differs from its declared matched intervention")

        config = load_config(recipe_path)
        steps = epoch_steps(config)
        return {
            "arm": arm, "reference_arm": "answer_only",
            "changed_fields": sorted(changed_fields),
            "steps": config.training.max_steps, "epoch_steps": list(steps),
            "precision": config.model.execution_precision,
            "effective_batch_size": config.training.gradient_accumulation_steps,
            "successful_examples_per_epoch": 2048,
            "batch_scaling": "LR-only square-root heuristic; unchanged Adam betas and epsilon"
                            if arm == "paired_ga2" else "unchanged",
        }

    recipes = {}
    for arm in ARMS:
        path = RECIPE_ROOT / f"varied_retrieval_{arm}.yaml"
        recipes[arm] = yaml.safe_load(path.read_text())
    reference = recipes["answer_only"]
    candidate = recipes["answer_eos"]
    if reference["loss"]["eos_weight"] != 0 or candidate["loss"]["eos_weight"] != 1:
        raise ValueError("Expected EOS weights zero and one")

    candidate["loss"]["eos_weight"] = 0
    candidate["wandb"]["name"] = reference["wandb"]["name"]
    if candidate != reference:
        raise ValueError("Matched arms may differ only in EOS weight and run name")

    if not reference["training"]["save_traces"] or not reference["checkpoints"]["save_training_state"]:
        raise ValueError("Traces and complete training recovery must be enabled")

    if reference["data"]["batch_size"] != 1 or reference["training"]["gradient_accumulation_steps"] != 1:
        raise ValueError("Epoch checkpoints require B1 and accumulation1")

    if reference["training"]["max_steps"] != EPOCH_STEPS[-1] or reference["scheduler"]["schedule_steps"] != EPOCH_STEPS[-1]:
        raise ValueError("Varied retrieval requires three epochs with one uninterrupted LR schedule")

    if not set(EPOCH_STEPS).issubset(reference["checkpoints"]["save_steps"]):
        raise ValueError("Every epoch needs a retained full-state checkpoint")

    return {"changed_fields": ["loss.eos_weight", "wandb.name"],
            "steps": reference["training"]["max_steps"], "epoch_steps": list(EPOCH_STEPS),
            "precision": reference["model"]["execution_precision"]}


def validate_row(row, config, tokenizer):
    metadata = row["metadata"]
    encoded = tokenizer(row["prompt"], add_special_tokens=False, return_offsets_mapping=True)
    prompt_ids = list(encoded["input_ids"])
    answer_ids = tokenizer.encode(" " + row["answer"], add_special_tokens=False)
    expected_ids = prompt_ids + answer_ids + [tokenizer.eos_token_id]
    expected_labels = [-100] * len(prompt_ids) + answer_ids + [tokenizer.eos_token_id]
    if row["prompt_input_ids"] != prompt_ids or row["input_ids"] != expected_ids or row["labels"] != expected_labels:
        raise ValueError("Tokenized prompt or answer supervision does not match the text")

    if tokenizer.encode(row["prompt"] + " " + row["answer"], add_special_tokens=False) != expected_ids[:-1]:
        raise ValueError("Separate prompt/answer encoding changed the token boundary")

    if len(expected_ids) > config.max_sequence_tokens or len(answer_ids) != metadata["answer_token_count"]:
        raise ValueError("Invalid sequence or answer length")

    # Reconstruct positions from text instead of trusting the generator's span metadata.
    prefix, filler = metadata["prefact_text"], metadata["filler_text"]
    fact = ""
    if metadata["answerable"]:
        value = metadata["bindings"][metadata["query_key"]]
        if value != row["answer"] or value.casefold() in (prefix + filler).casefold():
            raise ValueError("Wrong association or answer leaked into background text")

        fact = FACT_TEMPLATES[metadata["template"]].format(key=metadata["query_key"], value=value)
    elif row["answer"] != ABSTENTION or metadata["bindings"] or metadata["fact_token_spans"]:
        raise ValueError("Missing facts require an empty binding and explicit no answer response")

    context = prefix + "\n\n" + fact + "\n\n" + filler
    query = "\n\n" + QUERY_TEMPLATES[metadata["question_template"]].format(key=metadata["query_key"])
    query += f" Return only the value. If the record is absent, return {ABSTENTION}.\nAnswer:"
    if row["prompt"] != context + query or metadata["query_key"] in prefix + filler:
        raise ValueError("Context differs from its recorded source spans")

    context_hash = hashlib.sha256((prefix + "\n" + filler).encode()).hexdigest()
    if metadata["context_sha256"] != context_hash:
        raise ValueError("Background text hash mismatch")

    if metadata["filler_sha256"] != hashlib.sha256(filler.encode()).hexdigest():
        raise ValueError("Intervening text hash mismatch")

    query_start = token_span(encoded["offset_mapping"], len(context), len(row["prompt"]))[0]
    if query_start != metadata["query_start_token"]:
        raise ValueError("Incorrect question boundary")

    if fact:
        span = token_span(encoded["offset_mapping"], len(prefix) + 2, len(prefix) + 2 + len(fact))
        gap = query_start - span[1]
        if metadata["fact_token_spans"] != [list(span)] or gap != metadata["verified_gap_tokens"]:
            raise ValueError("Incorrect measured fact span or eviction gap")

        if gap < metadata["requested_gap_tokens"] or gap <= config.kv_window:
            raise ValueError("The fact is still visible in the attention window")


def check_inputs(root=ROOT):
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["generator_version"] != VERSION:
        raise ValueError("Expected varied retrieval v1")

    if manifest["tokenizer"] != MODEL_ID or manifest["tokenizer_revision"] != MODEL_REVISION or manifest["source_revision"] != SOURCE_REVISION:
        raise ValueError("Tokenizer or natural-text source revision changed")

    config = VariedRetrievalConfig(**manifest["config"])
    config.validate()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_str(json.dumps(manifest["tokenizer_backend"])),
                                       **manifest["special_tokens"])
    cohorts = {}
    for name, expected in manifest["files"].items():
        path = root / f"{name}.jsonl"
        if file_sha256(path) != expected["sha256"]:
            raise ValueError(f"Dataset checksum mismatch: {name}")

        rows = [json.loads(line) for line in path.read_text().splitlines()]
        count = config.diagnostic_families * 4 if name.endswith("_diagnostics") else getattr(config, f"{name}_examples")
        if len(rows) != expected["rows"] or len(rows) != count or len({r["example_id"] for r in rows}) != count:
            raise ValueError(f"Incorrect unique example count: {name}")

        cohorts[name] = rows
        for row in rows:
            if row["metadata"]["split"] != name.split("_")[0]:
                raise ValueError("Incorrect split metadata")

            validate_row(row, config, tokenizer)
    if set(cohorts) != {*SPLITS, "val_diagnostics", "test_diagnostics"}:
        raise ValueError("Expected three main splits and separate validation/test diagnostics")

    keys_seen, documents_seen, families_seen, contexts_seen, fillers_seen = set(), set(), set(), set(), set()
    for split in SPLITS:
        rows = cohorts[split]
        keys = {r["metadata"]["query_key"] for r in rows}
        families = {r["metadata"]["family_id"] for r in rows}
        documents = {r["document_sha256"] for r in manifest["documents"][split]}
        contexts = {r["metadata"]["context_sha256"] for r in rows}
        fillers = {r["metadata"]["filler_sha256"] for r in rows}
        if keys & keys_seen or documents & documents_seen or families & families_seen or contexts & contexts_seen or fillers & fillers_seen:
            raise ValueError("Record, document, family or background overlap across splits")

        if len(contexts) != len(rows) or len(fillers) != len(rows) or any(not r["metadata"]["answerable"] for r in rows):
            raise ValueError("Main cohorts require unique background passages and answerable questions")

        for row in rows:
            if row["metadata"]["document_sha256"] not in documents:
                raise ValueError("Passage came from another split's document")

        for current, seen in ((keys, keys_seen), (families, families_seen),
                              (documents, documents_seen), (contexts, contexts_seen), (fillers, fillers_seen)):
            seen.update(current)
        if Counter(r["metadata"]["answer_kind"] for r in rows) != {"words": len(rows) // 2, "number": len(rows) // 2}:
            raise ValueError("Main cohorts must balance words and numbers")

    train_groups = defaultdict(list)
    for row in cohorts["train"]:
        train_groups[row["group_id"]].append(row)
    if any(len(rows) != 2 or rows[0]["answer"] == rows[1]["answer"] for rows in train_groups.values()):
        raise ValueError("Training must remap each key to two distinct values")

    for split in ("val", "test"):
        training_values = {row["answer"] for row in cohorts["train"]}
        for row in cohorts[split]:
            is_familiar = row["answer"] in training_values
            if is_familiar != (row["metadata"]["value_exposure"] == "familiar"):
                raise ValueError("Answer-vocabulary exposure is mislabeled")

        exposures = Counter(row["metadata"]["value_exposure"] for row in cohorts[split])
        if exposures != {"familiar": len(cohorts[split]) // 2, "held_out": len(cohorts[split]) // 2}:
            raise ValueError("Evaluation must balance familiar and held-out values")

        groups = defaultdict(dict)
        documents = {row["document_sha256"] for row in manifest["documents"][split]}
        originals = {r["example_id"]: r for r in cohorts[split]}
        for row in cohorts[f"{split}_diagnostics"]:
            metadata = row["metadata"]
            if metadata["document_sha256"] not in documents or metadata.get("prefix_document_sha256", metadata["document_sha256"]) not in documents:
                raise ValueError("Diagnostic passage came from another split's document")

            groups[row["group_id"]][row["metadata"]["variant"]] = row
        for variants in groups.values():
            if set(variants) != {"original", "remapped", "changed_filler", "missing"}:
                raise ValueError("Incomplete diagnostic family")

            original = variants["original"]
            if original != originals[original["example_id"]]:
                raise ValueError("Diagnostic original differs from its main example")

            for variant, row in variants.items():
                old, new = original["metadata"], row["metadata"]
                for field in ("prefact_text", "template", "question_template", "query_key"):
                    if old[field] != new[field]:
                        raise ValueError("Diagnostic changed a controlled prefix, fact template or question")

                if variant != "changed_filler" and old["filler_text"] != new["filler_text"]:
                    raise ValueError("Diagnostic changed the background text")

                if variant == "remapped" and (row["answer"] == original["answer"] or new["answer_token_count"] != old["answer_token_count"]):
                    raise ValueError("Remapping needs a distinct, token-length-matched answer")

                if variant == "changed_filler" and (row["answer"] != original["answer"] or new["filler_text"] == old["filler_text"]):
                    raise ValueError("Filler intervention must change only the intervening passage")

                if variant == "changed_filler" and new["verified_gap_tokens"] != old["verified_gap_tokens"]:
                    raise ValueError("Changed filler must preserve the exact token gap")

    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--arm", choices=CAMPAIGN_ARMS)
    args = parser.parse_args()
    manifest = check_inputs(args.root)
    print(json.dumps({"validated": {name: value["rows"] for name, value in manifest["files"].items()},
                      "recipes": check_recipes(args.arm)}, indent=2))
