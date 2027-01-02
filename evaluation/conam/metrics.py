"""Scoring contracts for the CoNAM paper. The benchmark and intervention scores differ."""

import re
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
from tokenizers import Tokenizer

from evaluation.shared.vendor.babilong.metrics import TASK_LABELS, compare_answers

COMPOUND = re.compile(r"(?<![a-z0-9_-])[a-z]+(?:-[a-z]+)+(?![a-z0-9_-])")
EOS = (151643, 151645)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def tenth(value: float | Decimal) -> str:
    return str(Decimal(str(value)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def percent(correct: int, total: int) -> str:
    return tenth(Decimal(100 * correct) / total)


def compound(response: str) -> str:
    match = COMPOUND.search(response.lower())
    return match[0] if match else ""


def story_hit(task: str, question: str, gold: str, response: str) -> bool:
    return bool(compare_answers(gold, response, question.strip(), TASK_LABELS[task]))


def decode(tok: Tokenizer, ids: list[int]) -> str:
    return tok.decode([x for x in ids if x not in EOS]).strip()


def complete(hits: dict[int, bool]) -> bool:
    require(hits.keys() == set(range(4)), "Incomplete four-key passage")
    return all(hits.values())


def interval(samples: np.ndarray) -> list[float]:
    return (np.quantile(samples, [0.025, 0.975]) * 100).tolist()


def stratified(values: np.ndarray, groups: list[list[int]], seed: int, draws: int) -> list[float]:
    """Resample whole passages within the original strata. Values can be paired deltas."""
    rng = np.random.default_rng(seed)
    indices = np.hstack([rng.choice(group, (draws, len(group))) for group in groups])
    return interval(values[indices].mean(axis=1))


def layout_groups(cases: list[dict]) -> list[list[int]]:
    groups = {}
    for i, case in enumerate(cases):
        key = case["source"], len(case["variants"][0]["ctx"]) // 6000
        groups.setdefault(key, []).append(i)
    return list(groups.values())
