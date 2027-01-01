"""Matched early/late fact panels with token-verified prefact processing."""

import copy
import hashlib
import json
from pathlib import Path

from evaluation.storage import atomic_json, file_sha256
from scripts.ruler_recovery_transfer_data import RULER_NOISE, transform

DESIGN = "word-recovery-late-fact-dev-v1"


def insert_prefix(original, tokenizer, count=384, filler=RULER_NOISE):
    row = copy.deepcopy(original)
    prompt = row["prompt"]
    offset = prompt.index("One of the special magic words")
    old = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    fact_token = next(i for i, (_, b) in enumerate(old["offset_mapping"]) if b > offset)
    filler_text = filler
    filler_length = len(tokenizer.encode(filler_text, add_special_tokens=False))
    if not filler_length:
        raise ValueError("Prefix filler must contain tokens")
    repetitions = (count + 16) // filler_length + 2
    filler = tokenizer.encode(filler_text * repetitions, add_special_tokens=False)
    found = None
    for size in range(count - 8, count + 9):
        for separator in ("", "\n", " "):
            text = (
                prompt[:offset]
                + tokenizer.decode(filler[:size])
                + separator
                + prompt[offset:]
            )
            ids = tokenizer.encode(text, add_special_tokens=False)
            if (
                len(ids) - len(old["input_ids"]) == count
                and ids[:fact_token] == old["input_ids"][:fact_token]
                and ids[fact_token + count :] == old["input_ids"][fact_token:]
            ):
                found = text, ids
                break
        if found:
            break
    if not found:
        raise ValueError(
            "Cannot insert exact prefix without changing fact/query tokens"
        )
    text, ids = found
    target = row["input_ids"][len(old["input_ids"]) :]
    row.update(
        prompt=text,
        input=text,
        prompt_input_ids=ids,
        input_ids=ids + target,
        labels=[-100] * len(ids) + target,
    )
    m = row["metadata"]
    span = [x + count for x in m["value_token_span"]]
    m.update(
        value_token_span=span,
        fact_token_spans=[span],
        query_start_token=m["query_start_token"] + count,
        prefix_added_tokens=count,
        prefix_noise=filler_text,
        early_prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
        original_value_token_span=original["metadata"]["value_token_span"],
        gap_to_query_start=m["query_start_token"] + count - span[1],
        gap_to_prompt_end=len(ids) - span[1],
        prompt_c8_phase=len(ids) % 8,
    )
    return row


def build(tokenizer, curriculum, parent_metadata_sha256, destination):
    curriculum, destination = Path(curriculum), Path(destination)
    if destination.exists():
        raise FileExistsError("Never replace frozen panel")
    source = json.loads((curriculum / "manifest.json").read_text())
    if file_sha256(curriculum / "val.jsonl") != source["files"]["val"]["sha256"]:
        raise ValueError("Source rows changed")
    rows = [json.loads(x) for x in (curriculum / "val.jsonl").read_text().splitlines()][
        :32
    ]
    early = {
        str(gap): [transform(row, tokenizer, RULER_NOISE, gap) for row in rows]
        for gap in (160, 512)
    }
    cohorts = {
        f"late_fact_{i}": [insert_prefix(row, tokenizer) for row in early[str(gap)]]
        for i, gap in enumerate((160, 512))
    }
    for rs in cohorts.values():
        for row in rs:
            m = row["metadata"]
            if m["gap_to_query_start"] not in (160, 512) or m["value_token_span"] != [
                424,
                425,
            ]:
                raise ValueError("Wrong matched late fact")
    destination.mkdir(parents=True)
    atomic_json(destination / "cohorts.json", cohorts)
    atomic_json(destination / "early-controls.json", early)
    manifest = {
        "design_version": DESIGN,
        "source_manifest_sha256": file_sha256(curriculum / "manifest.json"),
        "source_val_sha256": file_sha256(curriculum / "val.jsonl"),
        "parent_metadata_sha256": parent_metadata_sha256,
        "cohorts_sha256": file_sha256(destination / "cohorts.json"),
        "early_controls_sha256": file_sha256(destination / "early-controls.json"),
        "generator_sha256": file_sha256(Path(__file__)),
        "tokenizer_backend": json.loads(tokenizer.backend_tokenizer.to_str()),
        "counts": {k: len(v) for k, v in cohorts.items()},
        "sealed_test_read": False,
        "hypothesis": "Adding384tokens before the fact may impair retrieval even at short160postfactgap, revealing sensitivity beyond retention-only.",
        "limits": "Prefix changes state history,totalcontext and absoluteposition together; not pure RoPE test. Green occurs in prefix/filler; report nongreen. Reuse early results only with exactprompt,reference,ID,checkpoint matches.",
    }
    atomic_json(destination / "manifest.json", manifest)
    return manifest
