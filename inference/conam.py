"""Load a completed CoNAM curriculum and answer tokenized questions on one passage."""

import json
from pathlib import Path

import torch
from jaxtyping import Int

from architectures.conam.checkpoint import (
    load_host,
    recipe_fingerprint,
    run_id,
    tiny_host,
)
from architectures.conam.model import CoNAM
from architectures.conam.shapes import Weights


def load_model(run: Path, model_dir: Path | None = None, device: str = "cpu") -> CoNAM:
    """Restore the final stage of a local training run without loading optimizer state onto the device."""
    config = json.loads((run / "recipe.json").read_text())
    final = config["stages"][-1]
    name = final["name"]
    if not name or Path(name).name != name:
        raise ValueError("Invalid final stage name")
    path = run / f"{name}.pt"
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (
        state.get("recipe") != recipe_fingerprint(config)
        or state.get("index") != len(config["stages"]) - 1
        or state.get("stage") != run_id(final)
    ):
        raise ValueError("Expected a completed final stage matching recipe.json")

    if config["checkpoint"] == "example":
        host = tiny_host(config).to(device)
    elif model_dir is None:
        raise ValueError("Supply the pinned Qwen3-0.6B model directory")
    else:
        host = load_host(model_dir, device)
    net = CoNAM(host, config)
    # The early controller is inactive. The separately optimized decoder
    # supersedes the frozen direct.weight from the first curriculum stage.
    weights = {k: v for k, v in state["net"].items() if not k.startswith("controller.")}
    weights["direct.weight"] = state["head"]
    if any(k.startswith("model.") for k in weights):
        raise ValueError("Checkpoint cannot replace the frozen backbone")
    missing, extra = net.load_state_dict(weights, strict=False)
    if extra or any(not k.startswith("model.") for k in missing):
        raise ValueError("Incomplete or unexpected CoNAM parameters")
    return net.eval().requires_grad_(False)


@torch.inference_mode()
def prefill(net: CoNAM, passage: list[int]) -> list[Weights]:
    """Write one passage. Its weights can be reused for independent questions."""
    ids: Int[torch.Tensor, "1 T"] = torch.tensor(
        [passage], device=net.vocab.device, dtype=torch.long
    )
    banks, _ = net.write(ids)
    return banks


@torch.inference_mode()
def answer(
    net: CoNAM,
    banks: list[Weights],
    question: list[int],
    max_tokens: int = 9,
) -> list[int]:
    """Greedy token IDs, including EOS if the stop head fires."""
    if not question or max_tokens < 1:
        raise ValueError("Expected a nonempty question and a positive token limit")
    if len(banks) != len(net.mem) or any(
        w.size(0) != 1 for pair in banks for w in pair
    ):
        raise ValueError("Expected one passage's memory for each layer")
    ids: Int[torch.Tensor, "1 S"] = torch.tensor(
        [question], device=net.vocab.device, dtype=torch.long
    )
    generated = []
    for step in range(max_tokens):
        x, base, _ = net.retrieve(ids, 1, banks, [], 1)
        scores, _, halt = net.decode(x, base, net.direct.weight, start=step)
        token = torch.where(halt > 0, net.eos, scores.argmax(-1))
        generated.append(token.item())
        if generated[-1] == net.eos:
            break
        ids = torch.cat((ids, token), dim=1)
    return generated
