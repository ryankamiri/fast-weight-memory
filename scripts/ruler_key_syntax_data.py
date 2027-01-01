"""Token-position-matched development key substitution, without training."""

import copy
import hashlib
import json
import re
from pathlib import Path

from evaluation.storage import atomic_json, file_sha256

DESIGN = "word-recovery-key-syntax-dev-v1"
KEYS = {
    "RECOVERYVAL0": "accurate-investigation",
    "RECOVERYVAL1": "painstaking-take-out",
}


def spans(text, key, offsets):
    result = []
    for match in re.finditer(re.escape(key), text):
        tokens = [
            i
            for i, (a, b) in enumerate(offsets)
            if b > match.start() and a < match.end()
        ]
        result.append(
            {
                "characters": [match.start(), match.end()],
                "tokens": [min(tokens), max(tokens) + 1],
            }
        )
    return result


def transform(original, tokenizer, key):
    row = copy.deepcopy(original)
    old_key = row["metadata"]["query_key"]
    old = tokenizer(
        row["prompt"], add_special_tokens=False, return_offsets_mapping=True
    )
    prompt = row["prompt"].replace(old_key, key)
    new = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    before = spans(row["prompt"], old_key, old["offset_mapping"])
    after = spans(prompt, key, new["offset_mapping"])
    if len(before) != 3 or [x["tokens"] for x in before] != [
        x["tokens"] for x in after
    ]:
        raise ValueError("Key token spans changed")
    key_positions = {i for span in before for i in range(*span["tokens"])}
    if len(old["input_ids"]) != len(new["input_ids"]) or any(
        a != b
        for i, (a, b) in enumerate(zip(old["input_ids"], new["input_ids"]))
        if i not in key_positions
    ):
        raise ValueError("Non-key tokens changed")
    if old["input_ids"] != original["prompt_input_ids"]:
        raise ValueError("Original tokens changed")
    target = original["input_ids"][len(old["input_ids"]) :]
    row.update(
        prompt=prompt,
        input=prompt,
        prompt_input_ids=new["input_ids"],
        input_ids=new["input_ids"] + target,
        labels=[-100] * len(new["input_ids"]) + target,
    )
    row["metadata"].update(
        query_key=key,
        bindings={key: row["answer"]},
        original_query_key=old_key,
        original_key_spans=before,
        key_spans=after,
        original_prompt_sha256=hashlib.sha256(original["prompt"].encode()).hexdigest(),
        transformed_prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
        non_key_tokens_identical=True,
        padding_tokens=0,
    )
    return row


def build(
    tokenizer,
    curriculum,
    upstream,
    ancestry_train_paths,
    parent_metadata_sha256,
    destination,
):
    curriculum, upstream, destination = (
        Path(curriculum),
        Path(upstream),
        Path(destination),
    )
    if destination.exists():
        raise FileExistsError("Never overwrite frozen panel")
    source = json.loads((curriculum / "manifest.json").read_text())
    if file_sha256(curriculum / "val.jsonl") != source["files"]["val"]["sha256"]:
        raise ValueError("Validation hash changed")
    upstream_manifest = json.loads((upstream / "manifest.json").read_text())
    if (
        file_sha256(upstream / "val.jsonl")
        != upstream_manifest["files"]["val"]["sha256"]
    ):
        raise ValueError("Key pool hash changed")
    pool = [
        json.loads(line)["metadata"]["query_key"]
        for line in (upstream / "val.jsonl").read_text().splitlines()
    ]
    if not set(KEYS.values()) <= set(pool):
        raise ValueError("Keys absent from validation pool")
    audit = []
    for path in [curriculum / "train.jsonl", *map(Path, ancestry_train_paths)]:
        text = path.read_text()
        if any(key in text for key in KEYS.values()):
            raise ValueError("Replacement key occurred in known ancestor training")
        audit.append(
            {
                "path": str(path),
                "sha256": file_sha256(path),
                "replacement_keys_absent": True,
            }
        )
    original = [
        json.loads(line) for line in (curriculum / "val.jsonl").read_text().splitlines()
    ][:32]
    rows = [
        transform(row, tokenizer, KEYS[row["metadata"]["query_key"]])
        for row in original
    ]
    if len(rows) != 32 or len({r["example_id"] for r in rows}) != 32:
        raise ValueError("Expected32 unique rows")
    for row in rows:
        m = row["metadata"]
        if m["query_start_token"] - m["value_token_span"][1] != 160:
            raise ValueError("Expected gap160")
    destination.mkdir(parents=True)
    atomic_json(destination / "cohorts.json", {"key_syntax160": rows})
    manifest = {
        "design_version": DESIGN,
        "source_manifest_sha256": file_sha256(curriculum / "manifest.json"),
        "source_val_sha256": file_sha256(curriculum / "val.jsonl"),
        "key_pool_val_sha256": file_sha256(upstream / "val.jsonl"),
        "parent_metadata_sha256": parent_metadata_sha256,
        "generator_sha256": file_sha256(Path(__file__)),
        "cohorts_sha256": file_sha256(destination / "cohorts.json"),
        "tokenizer_backend": json.loads(tokenizer.backend_tokenizer.to_str()),
        "counts": {"key_syntax160": 32},
        "replacement_keys": KEYS,
        "ancestry_training_audit": audit,
        "sealed_test_read": False,
        "hypothesis": "Unseen hyphenated key syntax may impair binding despite familiar singleton values and unchanged non-key tokens.",
        "limits": "Two lexical keys and eight correlated families; not broad benchmark generalization. Absence verified in supplied training artifacts, not pretraining. Original controls require exact IDs, prompt/reference and checkpoint matches.",
    }
    atomic_json(destination / "manifest.json", manifest)
    return manifest
