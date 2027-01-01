"""Frozen, balanced familiar-value confirmation and matched fresh-arm data."""

import copy
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from evaluation.storage import atomic_json, file_sha256
from scripts.ruler_late_fact_data import insert_prefix
from scripts.ruler_recovery_transfer_data import transform
from scripts.ruler_word_recovery_data import VALUES, render

DESIGN = "presentation-matched-memory-v1"
GROUPS = (
    ("early160", 0, 160),
    ("early512", 0, 512),
    ("late160", 384, 160),
    ("late512", 384, 512),
)
FAMILIES_PER_GROUP = {"train": 8, "val": 2, "test": 32}
NEUTRAL_SENTENCES = (
    "A notebook lies beside a cup on the desk.",
    "The window faces a quiet courtyard.",
    "A visitor puts a coat on the chair.",
    "The hallway connects two empty rooms.",
    "Someone closes the door and sits down.",
    "Several books are arranged on a shelf.",
    "A clock hangs above the entrance.",
    "The curtains move in a gentle breeze.",
    "A small lamp illuminates the table.",
    "The floor has been swept this morning.",
    "An envelope rests under a sheet of paper.",
    "The cupboard contains plates and bowls.",
)


def remap_value(original, tokenizer, value, variant):
    row = copy.deepcopy(original)
    old_value = row["answer"]
    old_fragment = f"is: {old_value}.\n"
    if row["prompt"].count(old_fragment) != 1:
        raise ValueError("Fact must occur exactly once")
    prompt = row["prompt"].replace(old_fragment, f"is: {value}.\n")
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    target = tokenizer.encode(" " + value, add_special_tokens=False)
    start, end = row["metadata"]["value_token_span"]
    if (
        len(target) != 1
        or ids[start:end] != target
        or ids[:start] + ids[end:]
        != row["prompt_input_ids"][:start] + row["prompt_input_ids"][end:]
    ):
        raise ValueError("Counterfactual changed tokens outside the stored value")
    target += [tokenizer.eos_token_id]
    example_id = row["group_id"] + f"-assignment{variant}"
    row.update(
        example_id=example_id,
        index=example_id,
        prompt=prompt,
        input=prompt,
        answer=value,
        outputs=[value],
        prompt_input_ids=ids,
        input_ids=ids + target,
        labels=[-100] * len(ids) + target,
    )
    row["metadata"]["bindings"] = {row["metadata"]["query_key"]: value}
    return row


def make_split(tokenizer, split, namespace, seed, family_counts=None):
    rows = []
    for group_index, (group, prefix, gap) in enumerate(GROUPS):
        rng = random.Random(f"{seed}:{split}:{group}")
        values = []
        count = FAMILIES_PER_GROUP[split] if family_counts is None else family_counts[group]
        if count <= 0 or count % 2:
            raise ValueError("Each group needs positive even family counts for value balance")
        for family_index in range(count):
            if family_index % 2 == 0:
                values = list(VALUES)
                rng.shuffle(values)
            assignments = values[(family_index % 2) * 4 : (family_index % 2 + 1) * 4]
            identity = f"{namespace}-{split}-{group_index}-{family_index:03d}"
            family = identity + "-family"
            key = "RECORD" + hashlib.sha256(identity.encode()).hexdigest()[:12].upper()
            sentences = rng.sample(NEUTRAL_SENTENCES, 8)
            filler = f"Passage {identity}. " + " ".join(sentences) + "\n"
            if any(
                re.search(rf"\b{value}\b", filler, re.IGNORECASE) for value in VALUES
            ):
                raise ValueError("Answer inventory must not occur in filler")
            scaffold = "The passage describes a quiet room. A person sits beside the table and opens a book. Nothing else happens."
            base = render(tokenizer, key, assignments[0], scaffold, family, 0, split)
            base = transform(base, tokenizer, filler, gap)
            if prefix:
                base = insert_prefix(base, tokenizer, prefix, filler)
            for variant, value in enumerate(assignments):
                row = remap_value(base, tokenizer, value, variant)
                metadata = row["metadata"]
                metadata.update(
                    condition=group,
                    prefix_added_tokens=prefix,
                    filler_identity=identity,
                    value_exposure="shared-familiar-single-word-inventory",
                    gap_to_query_start=metadata["query_start_token"]
                    - metadata["value_token_span"][1],
                    prompt_c8_phase=len(row["prompt_input_ids"]) % 8,
                    independent_family_sampling_unit=family,
                )
                if (
                    metadata["gap_to_query_start"] != gap
                    or gap <= 128
                    or len(row["input_ids"]) > 1152
                    or len(re.findall(rf"\b{value}\b", row["prompt"], re.IGNORECASE))
                    != 1
                ):
                    raise ValueError(
                        "Gap, sequence capacity or answer uniqueness failed"
                    )
                rows.append(row)
    return rows


def validate(rows_by_split):
    identities = {"query_key": set(), "filler_identity": set(), "family_id": set()}
    for split, rows in rows_by_split.items():
        expected = FAMILIES_PER_GROUP[split] * 16
        if (
            len(rows) != expected
            or len({row["example_id"] for row in rows}) != expected
        ):
            raise ValueError("Wrong split size or duplicate example IDs")
        for field, seen in identities.items():
            current = {row["metadata"][field] for row in rows}
            if seen & current:
                raise ValueError(f"Split leakage in {field}")
            seen.update(current)
        for group, _, _ in GROUPS:
            selected = [row for row in rows if row["metadata"]["condition"] == group]
            if Counter(row["answer"] for row in selected) != Counter(
                {v: len(selected) // 8 for v in VALUES}
            ):
                raise ValueError("Value balance differs by context group")
        for offset in range(0, len(rows), 4):
            family = rows[offset : offset + 4]
            if (
                len({row["group_id"] for row in family}) != 1
                or len({row["answer"] for row in family}) != 4
            ):
                raise ValueError("Incomplete counterfactual family")
            masked = []
            for row in family:
                start, end = row["metadata"]["value_token_span"]
                masked.append(
                    tuple(
                        row["prompt_input_ids"][:start] + row["prompt_input_ids"][end:]
                    )
                )
            if len(set(masked)) != 1:
                raise ValueError("Counterfactual contexts differ")


def build(
    tokenizer,
    destination,
    namespace="confirmation-20261203",
    seed=20261203,
    historical_sources=(),
):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError("Never replace frozen confirmation data")
    splits = {
        split: make_split(tokenizer, split, namespace, seed)
        for split in FAMILIES_PER_GROUP
    }
    validate(splits)
    all_keys = {
        row["metadata"]["query_key"] for rows in splits.values() for row in rows
    }
    prior = []
    for source in map(Path, historical_sources):
        raw = source.read_text()
        if any(key in raw for key in all_keys) or namespace in raw:
            raise ValueError("New dataset collides with supplied historical source")
        prior.append({"path": str(source), "sha256": file_sha256(source)})
    destination.mkdir(parents=True)
    files = {}
    for split, rows in splits.items():
        path = destination / f"{split}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        files[split] = {"rows": len(rows), "sha256": file_sha256(path)}
    cohorts = {f"test_{i}": splits["test"][i * 128 : (i + 1) * 128] for i in range(4)}
    cohorts["val"] = splits["val"]
    cohorts["train_probe"] = [
        row for i in range(4) for row in splits["train"][i * 32 : i * 32 + 8]
    ]
    atomic_json(destination / "cohorts.json", cohorts)
    manifest = {
        "design_version": DESIGN,
        "generator_version": DESIGN,
        "generator_sha256": file_sha256(Path(__file__)),
        "namespace": namespace,
        "seed": seed,
        "config": {"kv_window": 128, "sequence_capacity": 1152},
        "inventory": list(VALUES),
        "files": files,
        "cohorts_sha256": file_sha256(destination / "cohorts.json"),
        "counts": {name: len(rows) for name, rows in cohorts.items()},
        "tokenizer_backend": json.loads(tokenizer.backend_tokenizer.to_str()),
        "special_tokens": tokenizer.special_tokens_map,
        "historical_disjointness_sources": prior,
        "design": {
            "groups": [
                {"name": name, "prefix": prefix, "gap": gap}
                for name, prefix, gap in GROUPS
            ],
            "train": "128 rows /32 families; same data and ordered family batches for all three fresh arms",
            "validation": "32 rows /8 disjoint families; diagnostic only, final step128 checkpoint selected in advance",
            "test": "512 rows /128 disjoint families; four remapped values per family;64 occurrences per answer",
            "training": {
                "updates": 128,
                "batch_size": 4,
                "presentations": 512,
                "epochs": 4,
                "lr": 0.0003,
            },
            "independence": "Family is the resampling unit; assignments within each family are correlated. All families share task/filler templates and familiar value inventory.",
            "selection": "Existing staged checkpoint fixed before generation; new arms use prespecified final128, not test-selected checkpoints",
            "test_policy": "No training or checkpoint selection using test outputs. If failures drive later changes, this test becomes development and a new final panel is required.",
            "metrics": [
                "exact_answer",
                "answer_containment",
                "complete_family",
                "paired_correctness",
                "family_bootstrap_interval",
                "EOS_vs_cap",
            ],
            "limits": "Controlled familiar-value task, not official RULER. Neutral generated filler excludes all answer words and differs from prior literal RULER-noise distribution. Fresh arms are matched to each other, not to the cumulative training of the existing staged checkpoint.",
        },
    }
    atomic_json(destination / "manifest.json", manifest)
    return manifest
