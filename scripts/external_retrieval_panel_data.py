"""Freeze a small untouched official RULER/BABILong panel, without sibling repos.

Run with: uv run --with nltk==3.9.1 --with wonderwords==2.2.0 python -m scripts.external_retrieval_panel_data OUTPUT
"""

import argparse
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.request import urlopen

from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoTokenizer

from evaluation.shared.benchmarks import BabilongBenchmark, RulerBenchmark
from evaluation.storage import atomic_json, file_sha256

RULER_REVISION = "db43f92ff634bbce1c33d1fb15858aec4bba509a"
BABILONG_REVISION = "ee0d588794c7ac098062ee0d247c733d62e94fe2"
MODEL_REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"


def evidence_distance(row, tokenizer, task):
    benchmark = (
        RulerBenchmark("niah_single_1") if task == "ruler" else BabilongBenchmark("qa1")
    )
    prompt = benchmark.prepare(row, tokenizer)
    if task == "ruler":
        text = row["input"] + row.get("answer_prefix", "")
        start = row["input"].find(row["outputs"][0])
        end = start + len(row["outputs"][0]) if start >= 0 else None
        method = "First literal gold occurrence in official input; matches upstream answer-position convention"
    else:
        text = benchmark.prompts.get_formatted_input(
            row["input"], row["question"], **benchmark.prompts.DEFAULT_PROMPTS["qa1"]
        )
        person = re.fullmatch(r"Where is (\w+)\?\s*", row["question"])
        matches = (
            []
            if person is None
            else list(
                re.finditer(
                    r"\b"
                    + re.escape(person[1])
                    + r" (?:went|journeyed|travelled|traveled|moved) (?:back )?to the (bathroom|bedroom|garden|hallway|kitchen|office)\.",
                    row["input"],
                )
            )
        )
        last = matches[-1] if matches else None
        if last is not None and last[1] == row["target"].strip():
            end = (
                text.index(row["input"].strip())
                + last.end()
                - (len(row["input"]) - len(row["input"].lstrip()))
            )
        else:
            end = None
        method = "Latest explicit queried-person motion sentence, only if location equals gold; otherwise unknown, not assumed evicted"
    gap = (
        None
        if end is None
        else len(prompt.prompt.token_ids)
        - len(tokenizer.encode(text[:end], add_special_tokens=False))
    )
    spans = None
    if task == "ruler" and end is not None:
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        if encoded["input_ids"] != list(prompt.prompt.token_ids):
            raise ValueError("Evidence tokenizer differs from official prompt")
        indices = [i for i, (a, b) in enumerate(encoded["offset_mapping"]) if b > start and a < end]
        if not indices:
            raise ValueError("Missing gold token span")
        spans = {"character": [start, end], "token": [indices[0], indices[-1] + 1]}
        gap = len(prompt.prompt.token_ids) - indices[-1] - 1
    return {
        "support_span": spans,
        "prompt_tokens": len(prompt.prompt.token_ids),
        "evidence_end_to_query_tokens": gap,
        "beyond_kv128": None if gap is None else gap > 128,
        "method": method,
    }


def prepare(output, ruler_only=False, max_seq_length=4096, seed=42):
    if ruler_only and (max_seq_length != 1024 or seed == 42):
        raise ValueError("Short screen requires independent seed and length1024")
    output = Path(output)
    if output.exists():
        raise FileExistsError("Panel is immutable")
    output.mkdir(parents=True)
    upstream = output / "upstream-ruler"
    paths = [
        "scripts/data/synthetic/niah.py",
        "scripts/data/synthetic/constants.py",
        "scripts/data/tokenizer.py",
        "scripts/data/manifest_utils.py",
        "scripts/synthetic.yaml",
        "scripts/data/template.py",
        "LICENSE",
    ]
    for name in paths:
        destination = upstream / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(
            urlopen(
                f"https://raw.githubusercontent.com/NVIDIA/RULER/{RULER_REVISION}/{name}",
                timeout=30,
            ).read()
        )
    model = snapshot_download(
        "Qwen/Qwen3-0.6B-Base",
        revision=MODEL_REVISION,
        allow_patterns=[
            "tokenizer*",
            "special_tokens_map.json",
            "config.json",
            "vocab.json",
            "merges.txt",
        ],
    )
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    spec = importlib.util.spec_from_file_location(
        "official_ruler_constants", upstream / "scripts/data/synthetic/constants.py"
    )
    constants = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(constants)
    template = (
        constants.TASKS["niah"]["template"] + constants.TASKS["niah"]["answer_prefix"]
    )
    command = [
        sys.executable,
        str(upstream / "scripts/data/synthetic/niah.py"),
        "--save_dir",
        str(output / "generated"),
        "--save_name",
        "niah_single_1",
        "--subset",
        "validation",
        "--tokenizer_path",
        model,
        "--tokenizer_type",
        "hf",
        "--max_seq_length",
        str(max_seq_length),
        "--tokens_to_generate",
        "128",
        "--num_samples",
        "16",
        "--random_seed",
        str(seed),
        "--template",
        template,
        "--type_haystack",
        "noise",
        "--type_needle_k",
        "words",
        "--type_needle_v",
        "numbers",
        "--num_needle_k",
        "1",
        "--num_needle_v",
        "1",
        "--num_needle_q",
        "1",
    ]
    subprocess.run(command, check=True)
    ruler = [
        json.loads(line)
        for line in (output / "generated/niah_single_1/validation.jsonl")
        .read_text()
        .splitlines()
    ]
    original = None
    babilong = []
    if not ruler_only:
        original = Path(
            hf_hub_download(
                "RMT-team/babilong",
                "data/qa1/1k.json",
                revision=BABILONG_REVISION,
                repo_type="dataset",
            )
        )
        babilong = [
            dict(row, example_id=f"babilong-qa1-1k-{i:03d}")
            for i, row in enumerate(json.loads(original.read_text())[:16])
        ]
    manifest = {
        "schema": "external-retrieval-panel-v1",
        "selection": f"RULER16seed{seed}; " + ("RULER only" if ruler_only else "BABILong first16 original rows") + "; no outcome selection",
        "ruler_max_seq_length": max_seq_length,
        "ruler_seed": seed,
        "tokenizer_revision": MODEL_REVISION,
        "upstream_files": {
            p.relative_to(upstream).as_posix(): file_sha256(p)
            for p in upstream.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts
        },
        "ruler_command": command,
        "babilong_original_sha256": file_sha256(original) if original else None,
        "files": {},
        "panels": {},
    }
    panels = [("ruler", ruler, RULER_REVISION, 128)]
    if not ruler_only:
        panels.append(("babilong", babilong, BABILONG_REVISION, 64))
    for name, rows, revision, max_new in panels:
        path = output / f"{name}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        manifest["files"][name] = {"rows": len(rows), "sha256": file_sha256(path)}
        manifest["panels"][name] = {
            "revision": revision,
            "task": "niah_single_1" if name == "ruler" else "qa1",
            "max_new_tokens": max_new,
            "evidence": [evidence_distance(row, tokenizer, name) for row in rows],
        }
    atomic_json(output / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ruler-only", action="store_true")
    parser.add_argument("--max-seq-length", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare(args.output, args.ruler_only, args.max_seq_length, args.seed)
