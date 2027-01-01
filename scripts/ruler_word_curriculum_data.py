"""Matched gap curriculum with controlled filler or a balanced noise mixture."""

import copy
import functools
import json
import operator
from pathlib import Path

from evaluation.storage import atomic_json, file_sha256
from scripts.ruler_recovery_transfer_data import RULER_NOISE, TRANSFER_DESIGN, transform
from scripts.ruler_word_recovery_data import DESIGN as RECOVERY_DESIGN
from scripts.ruler_word_recovery_data import VALUES

DESIGN = "word-recovery-curriculum-v1"
GAPS = (160, 256, 384, 512)


def build(tokenizer, source, transfer, parent_metadata, destination, condition):
    source, transfer, destination = Path(source), Path(transfer), Path(destination)
    if condition not in ("controlled", "noise-mixture"):
        raise ValueError("Unknown curriculum condition")
    if destination.exists():
        raise FileExistsError("Never replace a frozen curriculum")
    original = json.loads((source / "manifest.json").read_text())
    panel_manifest = json.loads((transfer / "manifest.json").read_text())
    if (
        original["design_version"] != RECOVERY_DESIGN
        or panel_manifest["design_version"] != TRANSFER_DESIGN
    ):
        raise ValueError("Wrong source dataset")
    if panel_manifest["source_manifest_sha256"] != file_sha256(
        source / "manifest.json"
    ):
        raise ValueError("Transfer panels do not match recovery data")
    if file_sha256(transfer / "cohorts.json") != panel_manifest["cohorts_sha256"]:
        raise ValueError("Transfer panels changed")
    splits = {}
    for split in ("train", "val"):
        path = source / f"{split}.jsonl"
        if file_sha256(path) != original["files"][split]["sha256"]:
            raise ValueError("Source split changed")
        splits[split] = [json.loads(line) for line in path.read_text().splitlines()]
    if len(splits["train"]) != 32 or len(splits["val"]) != 128:
        raise ValueError("Expected recovery train32/val128")
    keys = list(dict.fromkeys(row["metadata"]["query_key"] for row in splits["train"]))
    if len(keys) != 4 or set(keys) & {
        row["metadata"]["query_key"] for row in splits["val"]
    }:
        raise ValueError("Expected four training keys disjoint from validation")
    train = []
    # Interleave distances between complete B4 families; both arms have identical order.
    for gap_index, gap in enumerate(GAPS):
        for offset in range(0, 32, 4):
            family = splits["train"][offset : offset + 4]
            key_index = keys.index(family[0]["metadata"]["query_key"])
            noise = condition == "noise-mixture" and (key_index + gap_index) % 2 == 0
            for original_row in family:
                filler = (
                    RULER_NOISE
                    if noise
                    else original_row["metadata"]["filler_text"] + " "
                )
                row = transform(original_row, tokenizer, filler, gap)
                suffix = f"-gap{gap}"
                row["example_id"] += suffix
                row["index"] = row["example_id"]
                row["group_id"] += suffix
                row["metadata"].update(
                    family_id=row["group_id"],
                    curriculum_condition=condition,
                    filler_kind="ruler-noise" if noise else "controlled",
                    source_example_id=original_row["example_id"],
                    literal_answer_occurrences=row["prompt"].count(row["answer"]),
                )
                train.append(row)
    panels = json.loads((transfer / "cohorts.json").read_text())
    cohorts = {name: panels[name] for name in ("controlled512", "ruler_noise160")}
    if {row["prompt"] for row in train} & {
        row["prompt"]
        for row in splits["val"] + functools.reduce(operator.iadd, cohorts.values(), [])
    }:
        raise ValueError("Training and evaluation prompts overlap")
    destination.mkdir(parents=True)
    for split, rows in (("train", train), ("val", splits["val"])):
        (destination / f"{split}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows)
        )
    atomic_json(destination / "cohorts.json", cohorts)
    manifest = copy.deepcopy(original)
    manifest.update(
        design_version=DESIGN,
        condition=condition,
        generator_sha256=file_sha256(Path(__file__)),
        source_manifest_sha256=file_sha256(source / "manifest.json"),
        transfer_manifest_sha256=file_sha256(transfer / "manifest.json"),
        parent_metadata_sha256=file_sha256(parent_metadata),
        cohorts_sha256=file_sha256(destination / "cohorts.json"),
        inventory=list(VALUES),
        gaps=list(GAPS),
        sealed_test_read=False,
        counts={"train": 128, "val": 128, "controlled512": 32, "ruler_noise160": 32},
        files={
            split: {
                "rows": len(rows),
                "sha256": file_sha256(destination / f"{split}.jsonl"),
            }
            for split, rows in (("train", train), ("val", splits["val"]))
        },
        scope="Development curriculum on familiar values; fixed validation reused for selection, not untouched test or official RULER.",
    )
    manifest.pop("regression_sha256", None)
    manifest.pop("parents", None)
    atomic_json(destination / "manifest.json", manifest)
    return manifest
