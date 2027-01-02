"""Recount independent questions, complete passages and retained state on matched inputs."""

import csv
import io
from collections import defaultdict
from statistics import median

import numpy as np
from tokenizers import Tokenizer

from evaluation.conam.archive import COMPARISON, EXTENSION, Archive
from evaluation.conam.metrics import (
    complete,
    compound,
    decode,
    interval,
    layout_groups,
    percent,
    require,
    story_hit,
    stratified,
    tenth,
)

LENGTHS = (1, 2, 4, 8, 16)
MODELS = {
    "Full": "Full attention",
    "SWA512": "SWA (512)",
    "SWA1024": "SWA (1,024)",
    "pure": "Gated DeltaNet",
    "hybrid": "Qwen3.5 hybrid",
    "CoNAM": "CoNAM",
}
WORD = ("single", "multi", "complete")
STORY = ("qa1", "qa2", "qa3")


def state_bytes(model: str, tokens: int, fast_elements: int) -> int:
    """FP32 passage state immediately before the question, including convolution buffers."""
    if model == "CoNAM":
        return 4 * fast_elements
    if model == "pure":
        return 4 * 24 * (8 * 256 * 256 + 6144 * 4)
    if model == "hybrid":
        return 4 * (6 * 2 * 4 * 128 * tokens + 18 * (16 * 128 * 128 + 6144 * 4))
    window = {"Full": tokens, "SWA512": 512, "SWA1024": 1024}[model]
    return 4 * 28 * 2 * 8 * 128 * min(tokens, window)


def benchmarks(archive: Archive, tok: Tokenizer, fast_elements: int) -> dict:
    locked = archive.load(f"{COMPARISON}/locked.gz")
    cases = {case["id"]: case for case in locked}
    require(len(cases) == len(locked) == 1120, "Expected 1,120 unique locked passages")
    short = {case["id"] for case in archive.load(f"{COMPARISON}/pure.gz")}
    require(short <= cases.keys(), "Unknown short-context passage")
    responses = defaultdict(dict)
    sizes = defaultdict(list)
    # Study 264 saved decoded generations for all six systems, including the 263 subset.
    # Recompute hits using the independent locked questions. Stored hits are audit targets.
    stream = io.StringIO(archive.read(f"{EXTENSION}/predictions.csv").decode(), newline="")
    for row in csv.DictReader(stream):
        m, pid, j = row["model"], row["pid"], int(row["j"])
        case = cases[pid]
        key = m, pid
        require(0 <= j < len(case["rows"]), f"Invalid question index {key} {j}")
        question = case["rows"][j]
        gold, response = question["gold"].lower(), row["generated"]
        require(m in MODELS and j not in responses[key], f"Invalid/duplicate {key} {j}")
        require(row["gold"] == gold and row["k"] == case["k"], f"Target mismatch {key} {j}")
        if case["story"]:
            hit = story_hit(case["k"][:3], question["text"], gold, response)
        else:
            hit = compound(response) == gold
            if j == 0:
                size = state_bytes(m, int(row["native_tokens"]), fast_elements)
                require(size == int(row["state_bytes"]), f"Retained state mismatch {key}")
                sizes[m, case["n"]].append(size)
        require(int(row["hit"]) == int(hit), f"Scoring disagreement {key} {j}")
        responses[key][j] = hit

    panels = defaultdict(list)
    for model in MODELS:
        for pid, case in cases.items():
            hits = responses[model, pid]
            require(hits.keys() == set(range(len(case["rows"]))), f"Missing {model} {pid}")
            if case["story"]:
                task = case["k"][:3]
            else:
                require(len(hits) in (1, 4), f"Wrong number of keys for {pid}")
                task = "multi" if len(hits) == 4 else "single"
            for subset in (False, True) if pid in short else (False,):
                panels[model, task, case["n"], subset].extend(hits.values())
                if task == "multi":
                    panels[model, "complete", case["n"], subset].append(complete(hits))

    def score(m, task, *lengths):
        values = [x for n in lengths for x in panels[m, task, n, False]]
        per_length = 128 if task in STORY else (192 if task == "multi" else 48)
        require(len(values) == per_length * len(lengths), f"Unexpected denominator {m} {task} {lengths}")
        return percent(sum(values), len(values))

    def fraction(m, task):
        values = panels[m, task, 2, True]
        return f"{sum(values)}/{len(values)}"

    def memory(m, n):
        values = sizes[m, n]
        require(len(values) == 96, f"Missing retained-state observations for {m}, {n}K")
        return tenth(median(values) / 1e6)

    main = {k: v for k, v in MODELS.items() if k != "SWA512"}
    return {
        "ruler": {name: [score(m, t, n) for t in WORD for n in LENGTHS] for m, name in main.items()},
        "babilong": {
            name: [score(m, t, *ns) for t in STORY[:2] for ns in ((1,), (2,), (1, 2))] + [score(m, "qa3", 2)]
            for m, name in main.items()
        },
        "retained-memory": {name: [memory(m, n) for n in LENGTHS] for m, name in main.items()},
        "swa-windows": {
            f"{n}K": [sum(panels[m, t, n, False]) for t in WORD for m in ("SWA512", "SWA1024")]
            for n in LENGTHS
        },
        "recurrent-subset": {name: [fraction(m, t) for t in WORD + STORY] for m, name in MODELS.items()},
        "ruler-complete-sets": complete_sets(archive, tok, panels),
    }


def complete_sets(archive: Archive, tok: Tokenizer, panels: dict) -> dict:
    """Keep the second draw and new layouts separate from the primary passages."""

    def primary(lengths):
        return np.array(
            [[panels[m, "complete", n, False] for n in lengths] for m in ("Full", "CoNAM")], dtype=int
        )

    def hit(rows, predictions):
        values = [
            compound(decode(tok, pred[:9])) == decode(tok, row["y"]).lower()
            for row, pred in zip(rows, predictions, strict=True)
        ]
        require(len(values) == 4, "Expected four independent questions")
        return all(values)

    def summarize(pair, bounds):
        full, conam = pair.reshape(2, -1).sum(1).tolist()
        n = pair[0].size
        return [f"{full}/{n}", f"{conam}/{n}", percent(conam - full, n), *[tenth(v) for v in bounds]]

    short = primary((1, 2, 4))
    groups = np.arange(144).reshape(3, 48).tolist()
    short_ci = stratified((short[1] - short[0]).flatten(), groups, 242, 10000)

    cases = archive.load("review_2026-12-17/cases.json")["multi"]["224-4k"]
    full = archive.load("review_2026-12-17/full-native.json")["answers"]["multi/224-4k"]
    word = archive.load("224_frozen/frozen-word-length.json")["out"]["niah_multikey_1-4k"]
    second = np.array(
        [
            [hit(b["rows"], pred) for b, pred in zip(cases, answers, strict=True)]
            for answers in (full, [[x[0] for x in passage] for passage in word])
        ],
        dtype=int,
    )[:, None, :]
    # Study 224 drew indices for designated, individual and complete retrieval in that
    # order, first for the second 4K draw, then jointly for the two long lengths.
    rng = np.random.default_rng(1217)

    def original_interval(pair):
        delta = pair[1] - pair[0]
        picks = rng.integers(0, 48, size=(3, 10000, *delta.shape))[-1]
        return interval(np.take_along_axis(delta[None], picks, axis=2).mean((1, 2)))

    second_ci = original_interval(second)
    long = primary((8, 16))
    long_ci = original_interval(long)

    layouts = archive.load("253_write_controls/cases.json")["C"]

    def rescore(model, shards):
        records = {}
        for i in range(shards):
            items = archive.load(f"253_write_controls/C-{model}-{i}.json")["items"]
            require(records.keys().isdisjoint(items), "Overlapping layout shards")
            records.update(items)
        return [hit(case["rows"], records[str(i)]["plain"]) for i, case in enumerate(layouts)]

    fresh = np.array([rescore("full", 3), rescore("neural", 1)], dtype=int)
    fresh_ci = stratified(fresh[1] - fresh[0], layout_groups(layouts), 253, 20000)
    return {
        "Primary 1K-4K": summarize(short, short_ci),
        "Primary 8K-16K": summarize(long, long_ci),
        "Second draw 4K": summarize(second, second_ci),
        "New layouts 8K-16K": summarize(fresh, fresh_ci),
    }
