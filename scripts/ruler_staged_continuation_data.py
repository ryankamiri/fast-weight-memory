"""Training-only continuation arms and independent shared development panels."""

import copy
import json
from collections import Counter
from pathlib import Path

from evaluation.storage import atomic_json, file_sha256
from scripts.ruler_presentation_confirmation_data import DESIGN, GROUPS, make_split
from scripts.ruler_word_recovery_data import VALUES


def build(tokenizer, source, destination, parent_sha256):
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError("Never replace a submitted dataset")
    old_manifest = json.loads((source / "manifest.json").read_text())
    if file_sha256(source / "train.jsonl") != old_manifest["files"]["train"]["sha256"]:
        raise ValueError("Original staged training rows changed")
    old_train = [
        json.loads(line) for line in (source / "train.jsonl").read_text().splitlines()
    ]
    if len(old_train) != 128:
        raise ValueError("Expected original 128-row training set")
    val = make_split(
        tokenizer,
        "val",
        "continuation-dev-dec03",
        2026120306,
        {name: 8 for name, _, _ in GROUPS},
    )
    probe = [row for i in range(4) for row in val[i * 32 : i * 32 + 8]]
    targeted = make_split(
        tokenizer,
        "train",
        "continuation-targeted-dec03",
        2026120307,
        {"early160": 4, "early512": 4, "late160": 8, "late512": 16},
    )
    all_train = old_train + targeted
    val_keys = {r["metadata"]["query_key"] for r in val}
    if val_keys & {r["metadata"]["query_key"] for r in all_train}:
        raise ValueError("Train/validation key overlap")
    destination.mkdir(parents=True)
    for arm, train in (("a", old_train), ("b", targeted)):
        root = destination / arm
        root.mkdir()
        # Interleave B's conditions while retaining each complete B4 family.
        if arm == "b":
            import random

            families = [train[i : i + 4] for i in range(0, len(train), 4)]
            random.Random(2026120308).shuffle(families)
            train = [r for family in families for r in family]
        files = {}
        for split, rows in (("train", train), ("val", probe), ("audit_val", val)):
            path = root / (split + ".jsonl")
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            files[split] = {"rows": len(rows), "sha256": file_sha256(path)}
        manifest = copy.deepcopy(old_manifest)
        manifest.update(
            design_version=DESIGN,
            generator_version=DESIGN,
            continuation_design="staged-pressure-v1",
            generator_sha256=file_sha256(Path(__file__)),
            source_manifest_sha256=file_sha256(source / "manifest.json"),
            arm=arm,
            files=files,
            parent_metadata_sha256=parent_sha256,
            source_training_sha256=file_sha256(source / "train.jsonl"),
            tokenizer_backend=json.loads(tokenizer.backend_tokenizer.to_str()),
            special_tokens=tokenizer.special_tokens_map,
            config={"kv_window": 128, "sequence_capacity": 1152},
            description="A repeats original training; B changes mixture and fresh filler/key instances. Shared development only; no final test.",
        )
        atomic_json(root / "manifest.json", manifest)
    return destination


def validate_rows(rows, tokenizer, expected):
    if len(rows) != expected or len({r["example_id"] for r in rows}) != expected:
        raise ValueError("Incomplete or duplicate rows")
    for row in rows:
        ids = tokenizer.encode(row["prompt"], add_special_tokens=False)
        target = tokenizer.encode(" " + row["answer"], add_special_tokens=False) + [
            tokenizer.eos_token_id
        ]
        start, end = row["metadata"]["value_token_span"]
        query = row["metadata"]["query_start_token"]
        if (
            len(target) != 2
            or ids != row["prompt_input_ids"]
            or row["input_ids"] != ids + target
            or row["labels"] != [-100] * len(ids) + target
            or ids[start:end] != target[:1]
            or query - end <= 128
            or len(ids) + 16 > 1152
        ):
            raise ValueError("Tokenization, supervision or eviction differs")
    for i in range(0, expected, 4):
        family = rows[i : i + 4]
        if (
            len({r["group_id"] for r in family}) != 1
            or len({r["answer"] for r in family}) != 4
        ):
            raise ValueError("Incomplete counterfactual B4 family")
    if Counter(r["answer"] for r in rows) != Counter(
        {v: expected // 8 for v in VALUES}
    ):
        raise ValueError("Unbalanced answer inventory")
