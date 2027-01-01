"""Fixed development check of the trained noise-by-distance combination."""

import json
from pathlib import Path

from evaluation.storage import atomic_json, file_sha256
from scripts.ruler_recovery_transfer_data import RULER_NOISE, transform
from scripts.ruler_word_curriculum_data import DESIGN as CURRICULUM_DESIGN

DESIGN = "word-curriculum-joint-noise512-dev-v1"


def build(tokenizer, curriculum, parent_metadata_sha256, destination):
    curriculum, destination = Path(curriculum), Path(destination)
    if destination.exists():
        raise FileExistsError("Never replace a frozen development panel")
    source = json.loads((curriculum / "manifest.json").read_text())
    if (
        source["design_version"] != CURRICULUM_DESIGN
        or source["condition"] != "noise-mixture"
    ):
        raise ValueError("Expected matched noise-mixture curriculum")
    if file_sha256(curriculum / "val.jsonl") != source["files"]["val"]["sha256"]:
        raise ValueError("Development rows changed")
    original = [
        json.loads(line) for line in (curriculum / "val.jsonl").read_text().splitlines()
    ][:32]
    rows = [transform(row, tokenizer, RULER_NOISE, 512) for row in original]
    for old, row in zip(original, rows):
        row["metadata"].update(
            transfer_cohort="ruler_noise512",
            split="val",
            literal_answer_occurrences=row["prompt"].count(row["answer"]),
            parent_query_chunk_phase=old["metadata"]["query_start_token"] % 8,
            query_chunk_phase=row["metadata"]["query_start_token"] % 8,
        )
        if row["example_id"] != old["example_id"] or row["answer"] != old["answer"]:
            raise ValueError("Development pairing changed")
    if len(rows) != 32 or sum(row["answer"] == "green" for row in rows) != 4:
        raise ValueError("Expected fixed32 including four green answers")
    destination.mkdir(parents=True)
    atomic_json(destination / "cohorts.json", {"ruler_noise512": rows})
    manifest = {
        "design_version": DESIGN,
        "source_manifest_sha256": file_sha256(curriculum / "manifest.json"),
        "source_val_sha256": file_sha256(curriculum / "val.jsonl"),
        "parent_metadata_sha256": parent_metadata_sha256,
        "generator_sha256": file_sha256(Path(__file__)),
        "cohorts_sha256": file_sha256(destination / "cohorts.json"),
        "tokenizer_backend": json.loads(tokenizer.backend_tokenizer.to_str()),
        "counts": {"ruler_noise512": 32},
        "sealed_test_read": False,
        "scope": "In-distribution gap/filler development check with held-out keys and familiar values; not unseen-combination transfer or sealed test.",
        "hypothesis": "Long noise may expose remaining acquisition or termination failures despite separate controlled512 and noise160 successes.",
    }
    atomic_json(destination / "manifest.json", manifest)
    return manifest
