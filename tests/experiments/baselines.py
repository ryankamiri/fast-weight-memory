"""CPU baselines for prediction and transfer audits."""

import json

import torch

from evaluation.storage import atomic_json, file_sha256

from architectures.taal.qwen.configuration import TaalQwen3Config
from architectures.ttcd.qwen.causal_lm import TTCDQwen3ForCausalLM
from scripts.retrieval_parallel_audit import baseline_config


def panel_baseline(parent, tokenizer, calls):
    def load(name, device, output, parity_row, precision):
        calls.append(name)
        config = baseline_config(TaalQwen3Config.from_pretrained(parent), 4096 if name == "u_full" else 128)
        config.execution_precision = "fp32"
        config._attn_implementation = "sdpa"
        metadata = dict(
            checkpoint="tiny-untouched", tokenizer="tiny", revision="fixture", precision=precision
        )
        return TTCDQwen3ForCausalLM(config).to(device).eval(), tokenizer, metadata

    return load


def zero_baseline(model, tokenizer, calls):
    def load(name, device, output, parity_row=None, precision="bf16"):
        calls.append(name)
        config = baseline_config(model.config, 4096 if name == "u_full" else 128)
        baseline = TTCDQwen3ForCausalLM(config)
        with torch.no_grad():
            for param in baseline.parameters():
                param.zero_()
        return baseline.eval(), tokenizer, {"checkpoint": "cpu-bare", "tokenizer": "cpu-tokenizer"}

    return load


def retrieval_panel(root):
    source = root / "panel"
    source.mkdir()
    ruler = [
        {
            "index": i,
            "input": "Magic number for KEY is 123. Question: KEY?",
            "answer_prefix": " Answer:",
            "outputs": ["123"],
            "length": 128,
            "token_position_answer": 24,
        }
        for i in range(16)
    ]
    babi = [
        {
            "example_id": str(i),
            "input": "Mary went to the kitchen. John moved to the garden.",
            "question": "Where is Mary?",
            "target": "kitchen",
        }
        for i in range(16)
    ]
    manifest = {
        "schema": "external-retrieval-panel-v1",
        "files": {},
        "panels": {},
    }
    for name, rows, task, budget in [
        ("ruler", ruler, "niah_single_1", 128),
        ("babilong", babi, "qa1", 64),
    ]:
        path = source / f"{name}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        manifest["files"][name] = {"rows": 16, "sha256": file_sha256(path)}
        manifest["panels"][name] = {
            "task": task,
            "max_new_tokens": budget,
            "revision": "fixture",
        }
    return source, manifest, ruler, babi


def frozen_recovery(root, model, tokenizer):
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
    source = root / "recovery-step128-immutable"
    model.save_pretrained(source)
    tokenizer.save_pretrained(source)
    torch.save({"data": {"identity": {"manifest_sha256": "a" * 64}}}, source / "trainer_state.pt")
    progress = dict(
        step=128, skipped_updates=0, nan_losses=0, nan_gradients=0, infinite_losses=0, infinite_gradients=0
    )
    files = {p.name: file_sha256(p) for p in source.iterdir() if p.is_file()}
    atomic_json(source / "training_metadata.json", dict(progress=progress, files=files))
    return source, {**files, "training_metadata.json": file_sha256(source / "training_metadata.json")}
