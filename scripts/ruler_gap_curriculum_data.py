"""Matched B continuations: preserve families, shorten selected long-gap fillers."""

import copy
import json
from pathlib import Path

from evaluation.storage import atomic_json, file_sha256
from scripts.ruler_recovery_transfer_data import transform
from scripts.ruler_staged_continuation_data import validate_rows


def build(tokenizer, source, destination, parent_sha256):
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError("Never replace submitted training data")
    manifest = json.loads((source / "manifest.json").read_text())
    splits = {}
    for split in ("train", "val", "audit_val"):
        path = source / f"{split}.jsonl"
        if file_sha256(path) != manifest["files"][split]["sha256"]:
            raise ValueError("Source split changed")
        splits[split] = [json.loads(line) for line in path.read_text().splitlines()]
    late = sorted(
        {
            r["group_id"]
            for r in splits["train"]
            if r["metadata"]["condition"] == "late512"
        }
    )
    if len(late) != 16:
        raise ValueError("Expected 16 complete late512 training families")
    gaps = {
        family: 256 if i < 6 else 384 if i < 12 else 512
        for i, family in enumerate(late)
    }
    val_keys = {r["metadata"]["query_key"] for r in splits["audit_val"]}
    if val_keys & {r["metadata"]["query_key"] for r in splits["train"]}:
        raise ValueError("Train/development key leakage")
    for arm in ("a", "b"):
        root = destination / arm
        root.mkdir(parents=True)
        files = {}
        for split, originals in splits.items():
            rows = copy.deepcopy(originals)
            if arm == "b" and split == "train":
                for i, row in enumerate(rows):
                    gap = gaps.get(row["group_id"], 512)
                    if row["group_id"] in gaps and gap != 512:
                        row = transform(
                            row, tokenizer, row["metadata"]["filler_text"], gap
                        )
                        row["metadata"].update(
                            condition=f"late{gap}",
                            gap_to_query_start=gap,
                            prompt_c8_phase=len(row["prompt_input_ids"]) % 8,
                        )
                        rows[i] = row
            validate_rows(
                rows, tokenizer, {"train": 128, "val": 32, "audit_val": 128}[split]
            )
            path = root / f"{split}.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            files[split] = {"rows": len(rows), "sha256": file_sha256(path)}
        current = copy.deepcopy(manifest)
        current.update(
            arm=arm,
            parent_metadata_sha256=parent_sha256,
            files=files,
            generator_sha256=file_sha256(Path(__file__)),
            source_manifest_sha256=file_sha256(source / "manifest.json"),
            description="Gentle A repeats prior B; curriculum B changes only 12 late512 family gaps to256/384. Same keys, values, family order and filler source. Development unchanged.",
        )
        atomic_json(root / "manifest.json", current)
    return destination
