"""Training objectives for TaaL retrieval episodes."""

import math

import torch
from jaxtyping import Bool, Float, Int
from torch import nn

from architectures.shared.qwen.causal_lm import causal_lm_loss


def weighted_token_loss(
    lm_head: nn.Linear,
    hidden_states: Float[torch.Tensor, "N D_model"],
    labels: Int[torch.Tensor, "B S"],
    eos_token_id: int | None,
    eos_weight: float,
) -> Float[torch.Tensor, ""]:
    """Adjust the EOS coefficient while retaining the original token denominator."""
    base: Float[torch.Tensor, ""] = causal_lm_loss(lm_head, hidden_states, labels)
    if eos_weight == 1.0:
        return base

    eos: Bool[torch.Tensor, "B S"] = labels == eos_token_id
    count: Int[torch.Tensor, ""] = eos[:, 1:].sum()
    if not bool(count):
        return base
    eos_loss: Float[torch.Tensor, ""] = causal_lm_loss(lm_head, hidden_states, labels.masked_fill(~eos, -100))
    return base + (eos_weight - 1.0) * eos_loss * count / (labels[:, 1:] != -100).sum()


def retrieval_loss(
    lm_head: nn.Linear,
    hidden_states: Float[torch.Tensor, "N D_model"],
    labels: Int[torch.Tensor, "B S"],
    eos_token_id: int | None = None,
    eos_weight: float = 1.0,
    loss_reduction: str = "token_mean",
) -> Float[torch.Tensor, ""]:
    """Average over supervised tokens or give each retrieval episode equal weight."""
    if not math.isfinite(eos_weight) or eos_weight < 0:
        raise ValueError("eos_weight must be finite and nonnegative")
    if eos_weight != 1.0 and eos_token_id is None:
        raise ValueError("EOS weighting requires an EOS token ID")
    if loss_reduction == "token_mean":
        return weighted_token_loss(lm_head, hidden_states, labels, eos_token_id, eos_weight)
    if loss_reduction != "example_mean":
        raise ValueError("loss_reduction must be token_mean or example_mean")
    if not (labels[:, 1:] != -100).any(dim=1).all():
        raise ValueError("example_mean requires supervised next tokens in every example")

    # Match independent B=1 losses even when answers have different lengths.
    batch, length = labels.shape
    rows: Float[torch.Tensor, "B S-1 D_model"] = hidden_states.reshape(
        batch, length - 1, hidden_states.shape[-1]
    )
    losses: list[Float[torch.Tensor, ""]] = [
        weighted_token_loss(lm_head, rows[i], labels[i:i + 1], eos_token_id, eos_weight)
        for i in range(batch)
    ]
    return torch.stack(losses).mean()
