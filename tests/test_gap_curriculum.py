"""Verify exact tokenizer eviction, family pairing, and development isolation."""

import json
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

from scripts.ruler_gap_curriculum_data import build
from training.config import TaalValidationConfig, TrainingConfig

ROOT = Path(__file__).resolve().parents[1]


def test_matched_gap_dataset(tmp_path):
    tokenizer = AutoTokenizer.from_pretrained(
        "Qwen/Qwen3-0.6B-Base",
        revision="da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
        local_files_only=True,
    )
    source = ROOT / "experiment_results/taal/66_staged_pressure_2026-12-03/prepared/b"
    destination = build(tokenizer, source, tmp_path / "prepared", "a" * 64)
    read = lambda p: [json.loads(line) for line in p.read_text().splitlines()]
    a, b = (read(destination / arm / "train.jsonl") for arm in ("a", "b"))
    assert a == read(source / "train.jsonl")
    assert Counter(r["metadata"]["condition"] for r in b) == {
        "early160": 16,
        "early512": 16,
        "late160": 32,
        "late256": 24,
        "late384": 24,
        "late512": 16,
    }
    for left, right in zip(a, b):
        assert (left["example_id"], left["answer"], left["group_id"]) == (
            right["example_id"],
            right["answer"],
            right["group_id"],
        )
        end = left["metadata"]["value_token_span"][1]
        assert left["prompt_input_ids"][:end] == right["prompt_input_ids"][:end]
        if left["metadata"]["condition"] != "late512":
            assert left == right
    for split in ("val", "audit_val"):
        assert (destination / "a" / f"{split}.jsonl").read_bytes() == (
            destination / "b" / f"{split}.jsonl"
        ).read_bytes()
        assert read(destination / "a" / f"{split}.jsonl") == read(
            source / f"{split}.jsonl"
        )


def test_old_recipe_identity_unchanged():
    config = TrainingConfig(validation=TaalValidationConfig())
    assert "include_train_probe" not in config.to_dict()["validation"]
    config.validation.include_train_probe = False
    assert config.to_dict()["validation"]["include_train_probe"] is False
