"""Backbones and checkpoint identity shared by training and inference."""

import hashlib
import json
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from utils.hashing import digest

HOST = {
    "config.json": "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
    "model.safetensors": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
}


def load_host(model_dir: Path, device: str):
    for filename, expected in HOST.items():
        if digest(model_dir / filename) != expected:
            raise ValueError(f"Unexpected Qwen3-0.6B {filename}")
    torch.backends.cuda.matmul.allow_tf32 = False
    return Qwen3ForCausalLM.from_pretrained(
        model_dir,
        local_files_only=True,
        dtype=torch.float32,
        attn_implementation="sdpa",
        use_safetensors=True,
    ).to(device)


def tiny_host(config):
    torch.manual_seed(config["seed"])
    return Qwen3ForCausalLM(
        Qwen3Config(
            hidden_size=32,
            head_dim=8,
            intermediate_size=64,
            num_attention_heads=8,
            num_key_value_heads=4,
            num_hidden_layers=2,
            vocab_size=128,
            eos_token_id=config["eos"],
            bos_token_id=1,
        )
    )


def fingerprint(obj: object) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def run_id(stage: dict) -> str:
    """The original study name is stable across changes to the readable filename."""
    return stage.get("run_id", stage["name"])


def recipe_fingerprint(config: dict) -> str:
    """Reconstruct the pinned recipe without changing the archived hashes."""
    stages = []
    for stage in config["stages"]:
        original = stage.copy()
        original["name"] = original.pop("run_id", stage["name"])
        stages.append(original)
    return fingerprint(dict(config, stages=stages))
