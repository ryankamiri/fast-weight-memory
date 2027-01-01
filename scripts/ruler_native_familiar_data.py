"""Fixed native-placement development panel with familiar singleton answers."""

import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

from evaluation.storage import atomic_json, file_sha256

DESIGN = "ruler-native-familiar-singletons-dev-v1"
VALUES = ("bronze", "candle", "coral", "star", "green", "castle", "cedar", "maple")


def transform(original, tokenizer, value):
    row = copy.deepcopy(original)
    old = original["answer"]
    if original["prompt"].count(old) != 1:
        raise ValueError("Expected exactly one original target occurrence")
    prompt = original["prompt"].replace(old, value)
    start = prompt.index(value, prompt.index("One of the special magic words"))
    stop = start + len(value)
    encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    offsets = encoded["offset_mapping"]
    support = [i for i, (a, b) in enumerate(offsets) if b > start and a < stop]
    span = [min(support), max(support) + 1]
    query = prompt.index("\nWhat is the special magic word")
    query_token = next(i for i, (_, b) in enumerate(offsets) if b > query)
    ids = encoded["input_ids"]
    target = tokenizer.encode(" " + value, add_special_tokens=False)
    if len(target) != 1 or ids[span[0] : span[1]] != target:
        raise ValueError("Answer is not one matching token")
    target += [tokenizer.eos_token_id]
    for field in ("input", "question"):
        if field in row:
            row[field] = row[field].replace(old, value)
    row.update(
        prompt=prompt,
        answer=value,
        outputs=[value],
        prompt_input_ids=ids,
        input_ids=ids + target,
        labels=[-100] * len(ids) + target,
    )
    m = row["metadata"]
    m.update(
        bindings={m["query_key"]: value},
        value_token_span=span,
        fact_token_spans=[span],
        query_start_token=query_token,
        verified_gap_tokens=len(ids) - span[1],
        gap_to_prompt_end=len(ids) - span[1],
        gap_to_query_start=query_token - span[1],
        beyond_kv128=span[1] <= len(ids) - 128,
        evicted_before_query=span[1] <= query_token - 128,
        answer_visible=span[0] >= len(ids) - 128,
        original_answer=old,
        original_prompt_sha256=hashlib.sha256(original["prompt"].encode()).hexdigest(),
        original_value_token_span=original["metadata"]["value_token_span"],
        prompt_token_delta=len(ids) - len(original["prompt_input_ids"]),
        query_c8_phase=query_token % 8,
        original_prompt_c8_phase=len(original["prompt_input_ids"]) % 8,
        prompt_c8_phase=len(ids) % 8,
        literal_answer_occurrences=prompt.count(value),
        green_filler_confound=value == "green",
        intervention="familiar singleton value substitution only; no padding",
        split="val",
    )
    return row


def build(tokenizer, native, curriculum, parent_metadata_sha256, destination):
    native, curriculum, destination = Path(native), Path(curriculum), Path(destination)
    if destination.exists():
        raise FileExistsError("Never replace a frozen panel")
    source = json.loads((native / "manifest.json").read_text())
    if file_sha256(native / "val.jsonl") != source["files"]["val"]["sha256"]:
        raise ValueError("Native validation changed")
    original = [
        json.loads(line) for line in (native / "val.jsonl").read_text().splitlines()
    ]
    if len(original) != 128 or len({r["example_id"] for r in original}) != 128:
        raise ValueError("Expected128 unique native validation rows")
    rows = [transform(row, tokenizer, VALUES[i % 8]) for i, row in enumerate(original)]
    cohorts = {f"native_familiar_{i}": rows[32 * i : 32 * (i + 1)] for i in range(4)}
    destination.mkdir(parents=True)
    atomic_json(destination / "cohorts.json", cohorts)
    manifest = {
        "design_version": DESIGN,
        "source_manifest_sha256": file_sha256(curriculum / "manifest.json"),
        "native_manifest_sha256": file_sha256(native / "manifest.json"),
        "native_val_sha256": file_sha256(native / "val.jsonl"),
        "parent_metadata_sha256": parent_metadata_sha256,
        "generator_sha256": file_sha256(Path(__file__)),
        "cohorts_sha256": file_sha256(destination / "cohorts.json"),
        "tokenizer_backend": json.loads(tokenizer.backend_tokenizer.to_str()),
        "counts": {k: len(v) for k, v in cohorts.items()},
        "values": VALUES,
        "assignment": "source-order cyclic; index modulo8; no stochastic sampling",
        "value_counts": dict(Counter(r["answer"] for r in rows)),
        "visibility": {
            "evicted_at_answer": sum(r["metadata"]["beyond_kv128"] for r in rows),
            "evicted_nongreen_at_answer": sum(
                r["metadata"]["beyond_kv128"] and r["answer"] != "green" for r in rows
            ),
            "evicted_before_query": sum(
                r["metadata"]["evicted_before_query"] for r in rows
            ),
        },
        "sealed_test_read": False,
        "hypothesis": "Current mixed model may transfer familiar singleton retrieval to native key/filler/placement distribution; combined shift can expose remaining distance/position limitations.",
        "limits": "Development familiar-inventory RULER variant, not official benchmark. Singleton native questions do not establish multi-fact query selection. Green is present in filler. Value replacement changes token length/phase; no padding. Primary nongreen fully evicted at answer, separately report eviction before query and visible cases.",
    }
    atomic_json(destination / "manifest.json", manifest)
    return manifest
