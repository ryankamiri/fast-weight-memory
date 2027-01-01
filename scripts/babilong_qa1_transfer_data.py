"""Pinned untouched QA1-1K development panel; no recovery-test access."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
from huggingface_hub import hf_hub_download
from evaluation.shared.benchmarks import BabilongBenchmark
from evaluation.shared.contracts import Prompt
from evaluation.storage import atomic_json, file_sha256
from scripts.external_retrieval_panel_data import BABILONG_REVISION, MODEL_REVISION

DESIGN = "babilong-qa1-mixed-transfer-v1"
CUE_DESIGN = "babilong-qa1-mixed-answer-cue-v1"


class AnswerCueBenchmark(BabilongBenchmark):
    def __init__(self):
        super().__init__("qa1")
        self.prompt_version += "-custom-newline-answer-cue-v1"

    def prepare(self, row, tokenizer):
        original = super().prepare(row, tokenizer)
        text = (
            self.prompts.get_formatted_input(
                row["input"], row["question"], **self.prompts.DEFAULT_PROMPTS["qa1"]
            )
            + "\nAnswer:"
        )
        return replace(
            original,
            prompt=Prompt(tuple(tokenizer.encode(text, add_special_tokens=False))),
        )


TRAIN_REPO = "RMT-team/babilong-train-5k-samples"
TRAIN_REVISION = "b3513ef7c25c54ce706054530d47668c532019d6"
MOTION = re.compile(
    r"\b(?P<person>Mary|John|Daniel|Sandra) (?:went|journeyed|travelled|traveled|moved) (?:back )?to the (?P<location>bathroom|bedroom|garden|hallway|kitchen|office)\."
)


def annotate(raw, index, tokenizer, split="development"):
    benchmark = BabilongBenchmark("qa1")
    row = dict(raw, example_id=f"babilong-qa1-1k-{index:03d}")
    example = benchmark.prepare(row, tokenizer)
    text = benchmark.prompts.get_formatted_input(
        raw["input"], raw["question"], **benchmark.prompts.DEFAULT_PROMPTS["qa1"]
    )
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if encoded["input_ids"] != list(example.prompt.token_ids):
        raise ValueError("Official tokenization mismatch")
    person = re.fullmatch(r"Where is (\w+)\?\s*", raw["question"])
    if person is None:
        raise ValueError("Unsupported QA1 question")
    moves = list(MOTION.finditer(raw["input"]))
    queried = [m for m in moves if m["person"] == person[1]]
    if not queried or queried[-1]["location"] != raw["target"].strip():
        raise ValueError("Cannot verify latest support against gold")
    last = queried[-1]
    offset = text.index(raw["input"].strip()) - (
        len(raw["input"]) - len(raw["input"].lstrip())
    )

    def span(a, b):
        positions = [
            i
            for i, (left, right) in enumerate(encoded["offset_mapping"])
            if right > a and left < b
        ]
        if not positions:
            raise ValueError("Missing evidence span")
        return [positions[0], positions[-1] + 1]

    support = span(offset + last.start(), offset + last.end())
    value = span(offset + last.start("location"), offset + last.end("location"))
    query_start = span(text.rfind(raw["question"].strip()), len(text))[0]
    end = len(example.prompt.token_ids)
    visible = (
        "evicted"
        if value[1] <= end - 128
        else ("visible" if value[0] >= end - 128 else "partial")
    )
    fact_signature = "\n".join(m[0] for m in moves) + "\n" + raw["question"].strip()
    return row | {
        "prompt": text,
        "prompt_input_ids": list(example.prompt.token_ids),
        "answer": raw["target"].strip(),
        "metadata": {
            "split": split,
            "raw_index": index,
            "query_person": person[1],
            "support_sentence": last[0],
            "support_token_span": support,
            "value_token_span": value,
            "query_start_token": query_start,
            "value_end_to_query_tokens": query_start - value[1],
            "value_end_to_prompt_tokens": end - value[1],
            "support_visibility": visible,
            "fully_evicted_before_query": value[1] <= query_start - 128,
            "motion_fact_count": len(moves),
            "queried_person_updates": len(queried),
            "story_question_sha256": hashlib.sha256(
                fact_signature.encode()
            ).hexdigest(),
            "context_sha256": hashlib.sha256(raw["input"].encode()).hexdigest(),
            "prompt_policy": "Unmodified bundled official completion prompt; no added answer cue",
        },
    }


def build(tokenizer, raw_path, destination):
    raw_path, destination = Path(raw_path), Path(destination)
    if destination.exists():
        raise FileExistsError("Never overwrite frozen panel")
    raw = json.loads(raw_path.read_text())
    if len(raw) != 100:
        raise ValueError("Expected pinned100-row QA1 evaluation file")
    selected = [annotate(raw[i], i, tokenizer) for i in range(64, 96)]
    if len({r["metadata"]["context_sha256"] for r in selected}) != 32:
        raise ValueError("Duplicate context selected")
    destination.mkdir(parents=True)
    atomic_json(destination / "development.json", selected)
    manifest = {
        "design_version": DESIGN,
        "source": {
            "repository": "RMT-team/babilong",
            "revision": BABILONG_REVISION,
            "filename": "data/qa1/1k.json",
            "sha256": file_sha256(raw_path),
        },
        "selection": "Fixed indices64:96 before new outcomes; public evaluation rows designated development, not claimed untouched test.",
        "counts": {"development": 32},
        "development_sha256": file_sha256(destination / "development.json"),
        "tokenizer_revision": MODEL_REVISION,
        "tokenizer_backend": json.loads(tokenizer.backend_tokenizer.to_str()),
        "generator_sha256": file_sha256(Path(__file__)),
        "official_prompt_version": BabilongBenchmark("qa1").prompt_version,
        "official_scorer_version": BabilongBenchmark("qa1").scorer_version,
        "recovery_sealed_test_accessed": False,
        "training_gate": {
            "full_attention_min_correct": 24,
            "full_attention_evicted_min_fraction": 0.75,
        },
        "training_plan": {
            "upstream_story_repo": TRAIN_REPO,
            "upstream_story_revision": TRAIN_REVISION,
            "file": "data/qa1/0k.json",
            "background_required": "Separately pinned PG19 train split, not public evaluation backgrounds",
            "rows": 128,
            "updates": 128,
            "batch_size": 4,
            "optimizer": "fresh Adam",
            "lr": 3e-4,
            "precision": "fp32",
            "C": 8,
            "KV": 128,
            "supervision": "Official prompt then leading-space location plus EOS only",
            "status": "Conditional only; baseline gate and separately verified training provenance required",
        },
    }
    atomic_json(destination / "manifest.json", manifest)
    return manifest


def prepare(tokenizer, destination):
    raw = hf_hub_download(
        "RMT-team/babilong",
        "data/qa1/1k.json",
        revision=BABILONG_REVISION,
        repo_type="dataset",
    )
    return build(tokenizer, raw, destination)


def build_answer_cue(tokenizer, source, destination):
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError("Never overwrite frozen panel")
    manifest = json.loads((source / "manifest.json").read_text())
    if (
        manifest["design_version"] != DESIGN
        or file_sha256(source / "development.json") != manifest["development_sha256"]
    ):
        raise ValueError("Original frozen panel changed")
    if (
        json.loads(tokenizer.backend_tokenizer.to_str())
        != manifest["tokenizer_backend"]
    ):
        raise ValueError("Tokenizer changed")
    original = json.loads((source / "development.json").read_text())
    rows = []
    for row in original:
        updated = dict(row)
        updated["prompt"] = row["prompt"] + "\nAnswer:"
        updated["prompt_input_ids"] = tokenizer.encode(
            updated["prompt"], add_special_tokens=False
        )
        end = row["metadata"]["value_token_span"][1]
        if updated["prompt_input_ids"][:end] != row["prompt_input_ids"][:end]:
            raise ValueError("Cue changed evidence prefix")
        count = len(updated["prompt_input_ids"])
        start = row["metadata"]["value_token_span"][0]
        updated["metadata"] = dict(
            row["metadata"],
            value_end_to_prompt_tokens=count - end,
            support_visibility="evicted"
            if end <= count - 128
            else ("visible" if start >= count - 128 else "partial"),
            prompt_policy="Custom official completion text plus newline Answer:; full text retokenized",
            original_prompt_tokens=len(row["prompt_input_ids"]),
        )
        if (
            list(AnswerCueBenchmark().prepare(updated, tokenizer).prompt.token_ids)
            != updated["prompt_input_ids"]
        ):
            raise ValueError("Custom adapter mismatch")
        rows.append(updated)
    destination.mkdir(parents=True)
    atomic_json(destination / "development.json", rows)
    manifest.update(
        design_version=CUE_DESIGN,
        parent_manifest_sha256=file_sha256(source / "manifest.json"),
        development_sha256=file_sha256(destination / "development.json"),
        generator_sha256=file_sha256(Path(__file__)),
        official_prompt_version=AnswerCueBenchmark().prompt_version,
        prompt_intervention="Only append newline Answer:; unmodified input/question/target, same32IDs. Not official prompt.",
    )
    atomic_json(destination / "manifest.json", manifest)
    return manifest
