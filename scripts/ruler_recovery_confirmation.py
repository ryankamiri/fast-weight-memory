"""Freeze a confirmatory protocol before explicitly opening the recovery test split.

Importing and freeze_protocol never open test.jsonl. unseal_panels requires the
reviewed protocol SHA and writes a separate immutable evidence bundle.
"""

import hashlib
import json
from pathlib import Path
import re

from evaluation.storage import atomic_json, file_sha256
from scripts.ruler_recovery_transfer_data import RULER_NOISE, transform
from scripts.ruler_word_recovery_data import DESIGN

PROTOCOL = "recovery-confirmation-v1"


def freeze_protocol(checkpoint, metadata_sha256, weights_sha256, source, destination):
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError("Protocol already frozen")
    if any(
        not re.fullmatch("[0-9a-f]{64}", digest)
        for digest in (metadata_sha256, weights_sha256)
    ):
        raise ValueError("Exact immutable checkpoint SHA256 fingerprints required")
    if not checkpoint or Path(checkpoint).name in ("final", "current", "best"):
        raise ValueError("Name an immutable selected checkpoint")
    manifest = json.loads((source / "manifest.json").read_text())
    if manifest["design_version"] != DESIGN or manifest["files"]["test"]["rows"] != 128:
        raise ValueError("Expected untouched128-row recovery test split")
    protocol = {
        "design_version": PROTOCOL,
        "status": "frozen-before-unseal",
        "checkpoint": checkpoint,
        "checkpoint_metadata_sha256": metadata_sha256,
        "checkpoint_weights_sha256": weights_sha256,
        "source_manifest_sha256": file_sha256(source / "manifest.json"),
        "sealed_test_sha256": manifest["files"]["test"]["sha256"],
        "selection": "All128 base rows; transfer eight families, one per sorted query key, cyclic sorted filler index key_index%4, allfour assignments. Require8keys x4fillers x4assignments.",
        "panels": {"base160": 128, "controlled512": 32, "ruler_noise160": 32},
        "evaluation": {
            "trained-on": ["base160", "controlled512", "ruler_noise160"],
            "trained-off": ["controlled512", "ruler_noise160"],
            "bare-full": ["controlled512", "ruler_noise160"],
            "bare-SW128": ["controlled512", "ruler_noise160"],
        },
        "planned_generations": 384,
        "generation": {
            "precision": "fp32",
            "batch_size": 4,
            "execution_block_size": 128,
            "max_new_tokens": 128,
            "do_sample": False,
            "seed": 42,
            "save_traces": True,
        },
        "hypothesis": "The final fixed mixed-gap/filler checkpoint retains association-sensitive retrieval on unseen keys and controlled filler identifiers, including longer distance and RULER noise.",
        "primary_metrics": [
            "Exact-answer and official containment counts with denominators",
            "Complete four-assignment family accuracy",
            "Paired on-minus-off and trained-minus-bare differences",
            "RULER noise non-green subset and all32 separately",
            "EOS versus max-token cap counts",
        ],
        "limits": [
            "Same familiar eight-value vocabulary; not novel-value transfer.",
            "Controlled RULER-derived examples, not an untouched official benchmark.",
            "Test fillers share a generation template with training; unseen filler identities are not arbitrary-domain transfer.",
            "No new base-test fullattention/SW comparison; do not borrow transfer baselines for it.",
            "Eight correlated transfer families; questions are not32 independent replications.",
        ],
        "stopping_rule": "One evaluation of this selected checkpoint. No parameter, prompt, selection, scoring or decoding changes after viewing test results. Never train on these test examples. Subsequent adaptive checkpoint selection against this split must label it development and require a new untouched test.",
        "test_payload_read": False,
    }
    atomic_json(destination, protocol)
    return file_sha256(destination)


def select_families(rows):
    by_key = {}
    for row in rows:
        m = row["metadata"]
        by_key.setdefault(m["query_key"], {}).setdefault(m["family_id"], []).append(row)
    if len(rows) != 128 or len(by_key) != 8:
        raise ValueError("Expected128 rows across8 test keys")
    selected = []
    for index, key in enumerate(sorted(by_key)):
        families = by_key[key]
        if len(families) != 4:
            raise ValueError("Expected4 filler families per key")
        for group in families.values():
            if len(group) != 4 or len({r["answer"] for r in group}) != 4:
                raise ValueError("Incomplete counterfactual family")
        selected.extend(
            sorted(families[sorted(families)[index % 4]], key=lambda r: r["example_id"])
        )
    return selected


def unseal_panels(
    tokenizer, source, protocol_path, expected_protocol_sha256, destination
):
    source, protocol_path, destination = (
        Path(source),
        Path(protocol_path),
        Path(destination),
    )
    if destination.exists():
        raise FileExistsError("Never overwrite confirmation evidence")
    if file_sha256(protocol_path) != expected_protocol_sha256:
        raise ValueError("Protocol is not the reviewed frozen version")
    protocol = json.loads(protocol_path.read_text())
    if (
        protocol["design_version"] != PROTOCOL
        or protocol["status"] != "frozen-before-unseal"
    ):
        raise ValueError("Missing frozen protocol")
    if file_sha256(source / "manifest.json") != protocol["source_manifest_sha256"]:
        raise ValueError("Source manifest changed")
    # First access to test payload occurs only after every protocol guard above.
    raw = (source / "test.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != protocol["sealed_test_sha256"]:
        raise ValueError("Sealed test fingerprint changed")
    rows = [json.loads(line) for line in raw.decode().splitlines()]
    if len({r["example_id"] for r in rows}) != 128:
        raise ValueError("Expected128 unique test IDs")
    for row in rows:
        if (
            row["metadata"]["split"] != "test"
            or tokenizer.encode(row["prompt"], add_special_tokens=False)
            != row["prompt_input_ids"]
        ):
            raise ValueError("Invalid frozen test tokenization/split")
    selected = select_families(rows)
    cohorts = {
        "base160": rows,
        "controlled512": [
            transform(r, tokenizer, r["metadata"]["filler_text"] + " ", 512)
            for r in selected
        ],
        "ruler_noise160": [transform(r, tokenizer, RULER_NOISE, 160) for r in selected],
    }
    destination.mkdir(parents=True)
    (destination / "protocol.json").write_bytes(protocol_path.read_bytes())
    atomic_json(destination / "cohorts.json", cohorts)
    atomic_json(
        destination / "manifest.json",
        {
            "design_version": PROTOCOL,
            "protocol_sha256": expected_protocol_sha256,
            "cohorts_sha256": file_sha256(destination / "cohorts.json"),
            "source_manifest_sha256": protocol["source_manifest_sha256"],
            "test_payload_sha256": protocol["sealed_test_sha256"],
            "selected_transfer_ids": [r["example_id"] for r in selected],
            "counts": {k: len(v) for k, v in cohorts.items()},
            "checkpoint": protocol["checkpoint"],
            "checkpoint_metadata_sha256": protocol["checkpoint_metadata_sha256"],
            "checkpoint_weights_sha256": protocol["checkpoint_weights_sha256"],
            "tokenizer_backend": json.loads(tokenizer.backend_tokenizer.to_str()),
            "test_payload_read": True,
        },
    )
    return cohorts
