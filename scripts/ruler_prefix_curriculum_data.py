"""Prefix-diverse continuation of frozen mixed recovery; no sealed-test access."""

import copy
import json
from collections import Counter
from pathlib import Path

from evaluation.storage import atomic_json, file_sha256
from scripts.ruler_late_fact_data import DESIGN as LATE_DESIGN
from scripts.ruler_late_fact_data import insert_prefix
from scripts.ruler_word_curriculum_data import DESIGN as MIXED_DESIGN
from scripts.ruler_word_curriculum_data import GAPS

DESIGN = "word-recovery-prefix-curriculum-v1"
PREFIXES = (0, 128, 256, 384)


def build(
    tokenizer,
    source,
    late_panel,
    parent_metadata,
    destination,
    condition="prefix-diversity",
    prefixes=PREFIXES,
    parent_training_manifest=None,
):
    if condition not in (
        "prefix-diversity",
        "continuation-control",
        "small-prefix-mixture",
        "large-prefix-mixture",
    ):
        raise ValueError("Unknown continuation condition")
    prefixes = tuple(prefixes)
    if prefixes not in (PREFIXES, (0, 32, 64, 96), (0, 64, 128, 192)):
        raise ValueError("Unknown frozen prefix schedule")
    if (condition == "small-prefix-mixture") != (
        prefixes in ((0, 32, 64, 96), (0, 64, 128, 192))
    ):
        raise ValueError("Condition and prefix schedule disagree")
    if condition == "large-prefix-mixture" and prefixes != PREFIXES:
        raise ValueError("Large stage requires exact large prefix schedule")
    source, late_panel, destination = map(Path, (source, late_panel, destination))
    parent_metadata = Path(parent_metadata)
    if destination.exists():
        raise FileExistsError("Never overwrite frozen curriculum")
    manifest = json.loads((source / "manifest.json").read_text())
    late = json.loads((late_panel / "manifest.json").read_text())
    parent = json.loads(parent_metadata.read_text())
    if (
        manifest["design_version"] != MIXED_DESIGN
        or manifest["condition"] != "noise-mixture"
    ):
        raise ValueError("Expected existing mixed training curriculum")
    source_sha = file_sha256(source / "manifest.json")
    parent_training_sha = source_sha
    original_parent_sha = parent["metadata_sha256"]
    if prefixes == (0, 64, 128, 192) or condition == "large-prefix-mixture":
        if parent_training_manifest is None:
            raise ValueError(
                "Staged continuation requires frozen preceding-stage training manifest"
            )
        parent_path = Path(parent_training_manifest)
        small = json.loads(parent_path.read_text())
        if (
            small["design_version"] != DESIGN
            or small["condition"] != "small-prefix-mixture"
            or small["prefixes"]
            != (
                [0, 64, 128, 192]
                if condition == "large-prefix-mixture"
                else [0, 32, 64, 96]
            )
            or small["source_manifest_sha256"] != source_sha
            or small.get("pretraining_parent_probe") is not True
            or (
                condition == "large-prefix-mixture"
                and (
                    small.get("stage_purpose") != "medium-after-small"
                    or small["late_manifest_sha256"]
                    != file_sha256(late_panel / "manifest.json")
                )
            )
        ):
            raise ValueError("Parent training is not matched small-prefix stage")
        for split in ("train", "val"):
            if (
                file_sha256(parent_path.parent / f"{split}.jsonl")
                != small["files"][split]["sha256"]
            ):
                raise ValueError("Frozen small-stage rows changed")
        parent_training_sha = file_sha256(parent_path)
        original_parent_sha = (
            late["parent_metadata_sha256"]
            if condition == "large-prefix-mixture"
            else small["parent_metadata_sha256"]
        )
    elif parent_training_manifest is not None:
        raise ValueError(
            "Parent training override only supported for staged continuation"
        )
    if (
        parent["progress"]["step"] != 128
        or parent["data_state"]["identity"]["manifest_sha256"] != parent_training_sha
    ):
        raise ValueError("Parent is not the matched completed128 checkpoint")
    if (
        late["design_version"] != LATE_DESIGN
        or late["source_manifest_sha256"] != source_sha
        or late["parent_metadata_sha256"] != original_parent_sha
    ):
        raise ValueError("Late development panel or checkpoint differs")
    if (
        json.loads(tokenizer.backend_tokenizer.to_str())
        != manifest["tokenizer_backend"]
    ):
        raise ValueError("Tokenizer changed")
    splits = {}
    for split in ("train", "val"):
        path = source / f"{split}.jsonl"
        if file_sha256(path) != manifest["files"][split]["sha256"]:
            raise ValueError("Frozen source rows changed")
        splits[split] = [json.loads(line) for line in path.read_text().splitlines()]
    for path, expected in (
        (source / "cohorts.json", manifest["cohorts_sha256"]),
        (late_panel / "cohorts.json", late["cohorts_sha256"]),
        (late_panel / "early-controls.json", late["early_controls_sha256"]),
    ):
        if file_sha256(path) != expected:
            raise ValueError("Frozen development cohorts changed")
    if len(splits["train"]) != 128 or len(splits["val"]) != 128:
        raise ValueError("Expected128 train and128 development rows")
    train = []
    seen = Counter()
    for offset in range(0, 128, 4):
        family = splits["train"][offset : offset + 4]
        gap = family[0]["metadata"]["verified_gap_tokens"]
        filler = family[0]["metadata"]["filler_kind"]
        if (
            gap not in GAPS
            or len({r["metadata"]["family_id"] for r in family}) != 1
            or len({r["answer"] for r in family}) != 4
        ):
            raise ValueError("Incomplete four-assignment family")
        # Four families per gap/filler cell: one at each prefix, rotate across gaps.
        prefix = prefixes[(seen[(gap, filler)] + GAPS.index(gap)) % 4]
        seen[(gap, filler)] += 1
        for original in family:
            row = (
                insert_prefix(original, tokenizer, prefix)
                if prefix
                else copy.deepcopy(original)
            )
            before, after = original["metadata"], row["metadata"]
            if after["query_start_token"] - after["value_token_span"][1] != gap:
                raise ValueError("Postfact gap changed")
            if (
                row["input_ids"][len(row["prompt_input_ids"]) :]
                != original["input_ids"][len(original["prompt_input_ids"]) :]
            ):
                raise ValueError("Answer or EOS supervision changed")
            if (
                len(row["input_ids"]) > 1024
                or len(row["prompt_input_ids"]) % 8
                != len(original["prompt_input_ids"]) % 8
            ):
                raise ValueError("Sequence budget or C8 phase changed")
            suffix = f"-prefix{prefix}"
            row["example_id"] += suffix
            row["index"] = row["example_id"]
            row["group_id"] += suffix
            after.update(
                family_id=row["group_id"],
                prefix_added_tokens=prefix,
                source_example_id=original["example_id"],
                curriculum_condition=condition,
                original_value_token_span=before["value_token_span"],
            )
            train.append(row)
    if set(seen.values()) != {4} or len(seen) != 8:
        raise ValueError("Unexpected gap/filler family balance")
    cohorts = json.loads((source / "cohorts.json").read_text())
    cohorts.update(json.loads((late_panel / "cohorts.json").read_text()))
    early = json.loads((late_panel / "early-controls.json").read_text())
    cohorts["early_noise512"] = early["512"]
    # Two held-out keys and complementary four-value families; fixed before training.
    probes = {
        "early160": early["160"][:4] + early["160"][20:24],
        "early512": early["512"][:4] + early["512"][20:24],
        "late160": cohorts["late_fact_0"][:4] + cohorts["late_fact_0"][20:24],
        "late512": cohorts["late_fact_1"][:4] + cohorts["late_fact_1"][20:24],
    }
    if condition in ("small-prefix-mixture", "large-prefix-mixture"):
        cohorts["late3841608"] = probes["late160"]
        cohorts["late3845128"] = probes["late512"]
        base = probes["early160"]
        probes = {
            f"prefix{prefix}-gap160": [
                insert_prefix(row, tokenizer, prefix) if prefix else copy.deepcopy(row)
                for row in base
            ]
            for prefix in prefixes
        }
    train_keys = {r["metadata"]["query_key"] for r in train}
    if train_keys & {r["metadata"]["query_key"] for r in splits["val"]}:
        raise ValueError("Training/development keys overlap")
    cohorts["base128"] = splits["val"]
    validation = []
    for panel, records in probes.items():
        for original in records:
            row = copy.deepcopy(original)
            row["example_id"] += "-probe-" + panel
            row["index"] = row["example_id"]
            row["group_id"] += "-probe-" + panel
            row["metadata"].update(
                family_id=row["group_id"],
                probe_panel=panel,
                source_example_id=original["example_id"],
                split="val",
            )
            validation.append(row)
    if condition == "continuation-control":
        train = splits["train"]
    destination.mkdir(parents=True)
    for split, records in (("train", train), ("val", validation)):
        (destination / f"{split}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in records)
        )
    atomic_json(destination / "cohorts.json", cohorts)
    atomic_json(destination / "probes.json", probes)
    result = copy.deepcopy(manifest)
    result.update(
        design_version=DESIGN,
        condition=condition,
        prefixes=list(prefixes),
        source_manifest_sha256=source_sha,
        parent_training_manifest_sha256=parent_training_sha,
        original_parent_metadata_sha256=original_parent_sha,
        late_manifest_sha256=file_sha256(late_panel / "manifest.json"),
        parent_metadata_sha256=parent["metadata_sha256"],
        parent_receipt_sha256=file_sha256(parent_metadata),
        parent_checkpoint=parent["checkpoint"],
        generator_sha256=file_sha256(Path(__file__)),
        prefix_helper_sha256=file_sha256(Path(insert_prefix.__code__.co_filename)),
        cohorts_sha256=file_sha256(destination / "cohorts.json"),
        probes_sha256=file_sha256(destination / "probes.json"),
        counts={
            "train": 128,
            "val": 32,
            **{k: len(v) for k, v in cohorts.items()},
            "probes": 32,
        },
        files={
            s: {
                "rows": 128 if s == "train" else 32,
                "sha256": file_sha256(destination / f"{s}.jsonl"),
            }
            for s in ("train", "val")
        },
        sealed_test_read=False,
        hypothesis="Prefix diversity may restore current-fact acquisition after longer state history; require nongreen remapping and native development improvement.",
        limits="Adds pre-fact state history,total length,absolute position jointly;128 additional updates confound mechanistic attribution without matched continuation. Green occurs in prefixnoise.",
        training_recipe={
            "updates": 128,
            "batch_size": 4,
            "precision": "fp32",
            "chunk_size": 8,
            "kv_window": 128,
            "lr": 3e-4,
            "optimizer": "fresh Adam",
        },
    )
    if condition in ("small-prefix-mixture", "large-prefix-mixture"):
        result.update(
            pretraining_parent_probe=True,
            stage_purpose="large-after-medium"
            if condition == "large-prefix-mixture"
            else "medium-after-small"
            if prefixes == (0, 64, 128, 192)
            else "small-prefix-acquisition",
            probe_protocol="Fixed2heldoutkeys/all8values per manifestprefix atgap160; selectedparent evaluated beforetraining; late384panels remain separate",
        )
    atomic_json(destination / "manifest.json", result)
    return result
