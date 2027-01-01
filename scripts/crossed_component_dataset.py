"""Crossed component continuation data with untouched ancestry-excluded holdouts."""

import argparse
import copy
import json
from pathlib import Path

from transformers import AutoTokenizer

from evaluation.storage import atomic_json, file_sha256
from scripts.word_counterbalanced_dataset import render_cell

CROSSED = (
    "coral candle",
    "bronze star",
    "distant castle",
    "green maple",
    "green basket",
    "cedar bell",
    "crimson lantern",
    "coral stone",
)


def build(tokenizer, stage2, recombination, output):
    stage2, recombination, output = map(Path, (stage2, recombination, output))
    if output.exists():
        raise FileExistsError("Frozen component dataset already exists")
    spec = json.loads((stage2 / "specification.json").read_text())
    old = json.loads((stage2 / "cohorts.json").read_text())
    recomb = json.loads((recombination / "cohorts.json").read_text())
    ancestry = json.loads((recombination / "ancestry.json").read_text())
    for source in ancestry["sources"]:
        if file_sha256(Path(source["path"])) != source["sha256"]:
            raise ValueError("Ancestry source changed")
    ancestors = set(ancestry["unique_task_answers"])
    anchors = spec["values"]
    held = {row["answer"] for row in recomb["recombined_values"]}
    if held & (ancestors | set(CROSSED) | set(anchors)):
        raise ValueError("Held phrases leaked into task ancestry/training")
    first = {v.split()[0] for v in anchors}
    second = {v.split()[1] for v in anchors}
    for value in CROSSED:
        a, b = value.split()
        if a not in first or b not in second:
            raise ValueError("Unknown component")
        ids = tokenizer.encode(" " + value, add_special_tokens=False)
        expected = [
            tokenizer.encode(" " + a, add_special_tokens=False)[0],
            tokenizer.encode(" " + b, add_special_tokens=False)[0],
        ]
        if len(ids) != 2 or ids != expected:
            raise ValueError("Component tokenization changed")
    train = []
    new_rows = []
    # Each B4 update contains two anchors and two crossed phrases from one context.
    order = [
        (kind, j)
        for i in range(0, 8, 2)
        for kind, j in [
            ("anchor", i),
            ("anchor", i + 1),
            ("crossed", i),
            ("crossed", i + 1),
        ]
    ]
    for k in range(4):
        for kind, j in order:
            value = (anchors if kind == "anchor" else CROSSED)[j]
            row = render_cell(
                tokenizer,
                spec["keys"][k],
                value,
                spec["fillers"][k],
                f"component-train-context{k}",
                f"{kind}{j}",
                "train",
                "component-crossing",
            )
            row["metadata"].update(
                component_condition=kind, ancestor_phrase=value in ancestors
            )
            if row["metadata"]["verified_gap_tokens"] != 192:
                raise ValueError("Gap changed")
            train.append(row)
            if kind == "crossed":
                new_rows.append(row)
    cohorts = {
        **old,
        "familiar_controls": recomb["familiar_controls"],
        "recombined_values": recomb["recombined_values"],
        "crossed_acquisition": new_rows,
    }
    if len(train) != 64 or sum(map(len, cohorts.values())) != 256:
        raise ValueError("Expected64train/256audit")
    output.mkdir(parents=True)
    manifest = copy.deepcopy(json.loads((stage2 / "manifest.json").read_text()))
    manifest.update(
        design_version="crossed-components-v1",
        files={},
        component_stage={
            "anchors": anchors,
            "crossed": CROSSED,
            "held": sorted(held),
            "crossed_already_in_ancestry": sorted(set(CROSSED) & ancestors),
            "ancestry_sha256": file_sha256(recombination / "ancestry.json"),
            "stage2_manifest_sha256": file_sha256(stage2 / "manifest.json"),
            "recombination_manifest_sha256": file_sha256(
                recombination / "manifest.json"
            ),
            "batch_policy": "Fixed4contexts; two anchors and two crossed answers perB4, fixedorderacrossepochs",
        },
    )
    for name, rows in [("train", train), ("val", old["new_keys"])]:
        path = output / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        manifest["files"][name] = {"rows": len(rows), "sha256": file_sha256(path)}
    for name, data in [
        ("cohorts", cohorts),
        ("baseline", recomb),
        ("ancestry", ancestry),
    ]:
        path = output / f"{name}.json"
        atomic_json(path, data)
        manifest["files"][name] = {"sha256": file_sha256(path)}
    atomic_json(output / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage2", type=Path)
    parser.add_argument("recombination", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(
        "Qwen/Qwen3-0.6B-Base",
        revision="da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
        local_files_only=True,
    )
    build(tokenizer, args.stage2, args.recombination, args.output)
