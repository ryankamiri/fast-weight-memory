"""Matched recovery evaluation axes: filler identity or retention distance, never both."""

import copy
import json
from pathlib import Path

from evaluation.storage import atomic_json, file_sha256
from scripts.ruler_word_recovery_data import DESIGN

TRANSFER_DESIGN = "word-recovery-gap-filler-v1"
RULER_NOISE = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again.\n"


def transform(row, tokenizer, filler, gap):
    row = copy.deepcopy(row)
    text = row["prompt"]
    original_length = len(row["prompt_input_ids"])
    query_offset = text.index("\nWhat is the special magic word")
    fact_offset = text.index("One of the special magic words")
    fact_end = text.index(".\n", fact_offset) + 2
    prefix, query = text[:fact_end], text[query_offset:]
    start, end = row["metadata"]["value_token_span"]
    filler_ids = tokenizer.encode(filler * (gap + 1), add_special_tokens=False)
    found = False
    for separator in ("", " ", "\n"):
        for count in range(max(1, gap - 8), gap + 9):
            body = prefix + tokenizer.decode(filler_ids[:count]) + separator
            prompt = body + query
            encoded = tokenizer(
                prompt, add_special_tokens=False, return_offsets_mapping=True
            )
            ids = encoded["input_ids"]
            qstart = next(
                i for i, (_, b) in enumerate(encoded["offset_mapping"]) if b > len(body)
            )
            if qstart - end == gap:
                found = True
                break
        if found:
            break
    if not found:
        raise ValueError("Cannot obtain exact query gap without changing prefix/query")
    if ids[:end] != row["prompt_input_ids"][:end]:
        raise ValueError("Fact encoding changed")
    target = tokenizer.encode(" " + row["answer"], add_special_tokens=False) + [
        tokenizer.eos_token_id
    ]
    if len(target) != 2 or ids[start:end] != target[:1] or end > qstart - 128:
        raise ValueError("Expected one-token fully evicted value")
    row.update(
        prompt=prompt,
        input=prompt,
        prompt_input_ids=ids,
        input_ids=ids + target,
        labels=[-100] * len(ids) + target,
    )
    row["metadata"].update(
        verified_gap_tokens=gap,
        query_start_token=qstart,
        gap_to_prompt_end=len(ids) - end,
        transfer_parent_prompt_tokens=original_length,
        filler_text=filler,
        boundary_separator=separator,
        token_length_delta=len(ids) - original_length,
    )
    # Preserve exact row IDs for paired comparisons; the cohort identifies the intervention.
    return row


def build(tokenizer, source, upstream_words, destination):
    source, upstream_words, destination = (
        Path(source),
        Path(upstream_words),
        Path(destination),
    )
    if destination.exists():
        raise FileExistsError("Never replace a frozen panel")
    manifest = json.loads((source / "manifest.json").read_text())
    if manifest["design_version"] != DESIGN:
        raise ValueError("Wrong recovery dataset")
    if file_sha256(source / "val.jsonl") != manifest["files"]["val"]["sha256"]:
        raise ValueError("Recovery validation changed")
    rows = [json.loads(l) for l in (source / "val.jsonl").read_text().splitlines()][:32]
    if len(rows) != 32 or len({r["example_id"] for r in rows}) != 32:
        raise ValueError("Expected first32 validation rows")
    # Verify the literal noise string against an already frozen upstream-derived artifact.
    upstream = json.loads((upstream_words / "val.jsonl").read_text().splitlines()[0])
    upstream_manifest = json.loads((upstream_words / "manifest.json").read_text())
    if (
        file_sha256(upstream_words / "val.jsonl")
        != upstream_manifest["files"]["val"]["sha256"]
    ):
        raise ValueError("Upstream word validation changed")
    if RULER_NOISE * 2 not in upstream["prompt"]:
        raise ValueError("Noise is not in frozen upstream artifact")
    cohorts = {
        "base160": rows,
        "controlled512": [
            transform(r, tokenizer, r["metadata"]["filler_text"] + " ", 512)
            for r in rows
        ],
        "ruler_noise160": [transform(r, tokenizer, RULER_NOISE, 160) for r in rows],
    }
    for name, selected in cohorts.items():
        for offset in range(0, 32, 4):
            family = selected[offset : offset + 4]
            if (
                len({r["group_id"] for r in family}) != 1
                or len({r["answer"] for r in family}) != 4
            ):
                raise ValueError("Incomplete four-assignment family")
        for original, row in zip(rows, selected):
            if (
                row["example_id"] != original["example_id"]
                or row["answer"] != original["answer"]
                or row["metadata"]["query_key"] != original["metadata"]["query_key"]
            ):
                raise ValueError("Pairing changed")
            if (
                tokenizer.encode(row["prompt"], add_special_tokens=False)
                != row["prompt_input_ids"]
            ):
                raise ValueError("Tokenization mismatch")
            row["metadata"]["transfer_cohort"] = name
            row["metadata"]["literal_answer_occurrences"] = row["prompt"].count(
                row["answer"]
            )
    destination.mkdir(parents=True)
    atomic_json(destination / "cohorts.json", cohorts)
    result = {
        "design_version": TRANSFER_DESIGN,
        "source_manifest_sha256": file_sha256(source / "manifest.json"),
        "source_val_sha256": file_sha256(source / "val.jsonl"),
        "upstream_words_val_sha256": file_sha256(upstream_words / "val.jsonl"),
        "generator_sha256": file_sha256(Path(__file__)),
        "cohorts_sha256": file_sha256(destination / "cohorts.json"),
        "counts": {k: len(v) for k, v in cohorts.items()},
        "tokenizer_backend": json.loads(tokenizer.backend_tokenizer.to_str()),
        "hypothesis": "Same filler at longer distance tests distance sensitivity; new RULER noise at the original gap tests filler sensitivity.",
        "limits": "Controlled RULER-derived evaluation, not untouched official benchmark. Longer filler changes total context and update count. New filler changes hidden states and possibly C8 phase; no padding added. Same familiar eight-value inventory; not novel-value transfer.",
        "sealed_test_read": False,
        "planned_models": [
            "trained-reads-on",
            "trained-reads-off",
            "bare-full-attention",
            "bare-SW128",
        ],
    }
    atomic_json(destination / "manifest.json", result)
    return result
