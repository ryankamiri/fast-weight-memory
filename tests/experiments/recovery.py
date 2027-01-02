"""Shared word-recovery parents, tokenizer and sealed evaluation data."""

import json
import shutil

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from evaluation.storage import atomic_json, file_sha256
from scripts.ruler_word_recovery_data import VALUES, build
from tests.experiments.cpu_workers import train_on_cpu
from tests.experiments.test_acquisition32 import fixture


def recovery_data(root, source):
    parent, _, _, _ = fixture(root)
    tokens = """A special magic word is hidden within the following text . One of words for :
                The passage describes a quiet room person sits beside table and opens book
                Nothing else happens What mentioned in provided ? train val test"""
    words = dict.fromkeys(["[UNK]", "[EOS]", *VALUES, *tokens.split()])
    vocab = {word: i for i, word in enumerate(words)}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw, unk_token="[UNK]", eos_token="[EOS]", pad_token="[UNK]"
    )
    tokenizer.save_pretrained(parent)
    parents = {}
    for name, step in [("successful-word", 1920), ("numeric-adapted", 256)]:
        path = root / name
        shutil.copytree(parent, path)
        metadata = json.loads((path / "training_metadata.json").read_text())
        metadata["progress"]["step"] = step
        state = torch.load(path / "trainer_state.pt", weights_only=False)
        state["progress"]["step"] = step
        torch.save(state, path / "trainer_state.pt")
        cfg = json.loads((path / "config.json").read_text())
        cfg["eos_token_id"] = 1
        cfg["pad_token_id"] = 0
        atomic_json(path / "config.json", cfg)
        metadata["files"] = {
            p.name: file_sha256(p)
            for p in path.iterdir()
            if p.is_file() and p.name != "training_metadata.json"
        }
        atomic_json(path / "training_metadata.json", metadata)
        parents[name] = path

    phrases = root / "phrases.json"
    rows = json.loads((source / "broader-components/prepared/cohorts.json").read_text())["regression"][:8]
    for row in rows:
        ids = tokenizer.encode(row["prompt"], add_special_tokens=False)
        answer = tokenizer.encode(" " + row["answer"], add_special_tokens=False) + [1]
        row.update(prompt_input_ids=ids, input_ids=ids + answer, labels=[-100] * len(ids) + answer)
    atomic_json(phrases, {"regression": rows})
    dataset = root / "recovery-data"
    build(
        tokenizer,
        parents["successful-word"] / "training_metadata.json",
        parents["numeric-adapted"] / "training_metadata.json",
        phrases,
        dataset,
    )
    (dataset / "test.jsonl").write_text("SEALED POISON")
    return tokenizer, parents, dataset


def recovery_training(tokenizer):
    def train(recipe, name, output, deadline, attempt, initial_checkpoint=None, probe_policy="recipe"):
        state = torch.load(initial_checkpoint / "trainer_state.pt", weights_only=False)
        assert state["optimizer"]["state"] == {}
        assert state["progress"]["step"] == 0
        return train_on_cpu(tokenizer, recipe, name, initial_checkpoint, "recipe")

    return train
