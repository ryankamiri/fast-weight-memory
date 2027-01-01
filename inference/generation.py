"""Generation results and next-token sampling for stateful inference."""

from dataclasses import dataclass
from typing import Generic, Literal, TypeVar

import torch
from jaxtyping import Bool, Float, Float32, Int

from architectures.shared.qwen.state import QwenSessionState


StateT = TypeVar("StateT", bound=QwenSessionState)


@dataclass
class GenerationOutput(Generic[StateT]):
    # New tokens only, including EOS when emitted. The prompt is not repeated.
    token_ids: Int[torch.Tensor, "1 S_generated"]
    state: StateT
    stop_reason: Literal["eos", "max_new_tokens"]


def sample_token(
    logits: Float[torch.Tensor, "1 vocab_size"],
    do_sample: bool,
    temperature: float,
    top_k: int,
    top_p: float,
    generator: torch.Generator | None,
) -> Int[torch.Tensor, "1 1"]:
    if not torch.isfinite(logits).all():
        raise ValueError("Cannot generate from non-finite logits")
    if not do_sample:
        return logits.argmax(dim=-1, keepdim=True)

    scores: Float32[torch.Tensor, "1 vocab_size"] = logits.float() / temperature
    if top_k > 0:
        cutoff: Float32[torch.Tensor, "1 1"] = scores.topk(min(top_k, scores.shape[-1]), dim=-1).values[
            :, -1:
        ]
        scores = scores.masked_fill(scores < cutoff, -torch.inf)
    if top_p < 1.0:
        sorted_scores: Float32[torch.Tensor, "1 vocab_size"]
        indices: Int[torch.Tensor, "1 vocab_size"]
        sorted_scores, indices = scores.sort(dim=-1, descending=True)
        cumulative: Float32[torch.Tensor, "1 vocab_size"] = sorted_scores.softmax(dim=-1).cumsum(dim=-1)
        remove: Bool[torch.Tensor, "1 vocab_size"] = cumulative > top_p
        # Keep the first token that crosses the threshold, and at least one.
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        remove = torch.zeros_like(remove).scatter(1, indices, remove)
        scores = scores.masked_fill(remove, -torch.inf)
    return torch.multinomial(scores.softmax(dim=-1), 1, generator=generator)
