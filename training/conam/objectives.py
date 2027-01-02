"""Losses active on the selected path to each specialist."""

import torch
import torch.nn.functional as F
from jaxtyping import Bool, Float, Int

from architectures.taal.qwen import memory_shapes as ms

Targets = Int[torch.Tensor, "R S_target"]
Scalar = Float[torch.Tensor, ""]


def early_loss(
    mode,
    scores: ms.Logits,
    direct: ms.Logits,
    y: Targets,
    match: Scalar | None,
    errors: Float[torch.Tensor, "R D_model"],
) -> Scalar:
    nll = F.cross_entropy(scores.flatten(0, 1), y.flatten(), reduction="none").view_as(
        y
    )
    first = F.cross_entropy(direct[:, 0], y[:, 0])
    if mode == "micro":
        return nll.mean() + 0.2 * first + 0.25 * (2 - 2 * match)
    if mode == "decoder":
        return nll.mean() + 0.2 * first
    if mode == "partners":
        # The selected edit head compared each replay passage to its fresh partner.
        edit = (errors[::4] - errors[2::4]).square().sum(-1).mean()
        edit = edit + (errors[1::4] - errors[3::4]).square().sum(-1).mean()
        return 0.5 * nll.mean(0).sum() + 0.2 * first + edit
    edits = (
        2 * errors.view(-1, 2, 2, errors.size(-1)).diff(dim=1).square().sum(-1).mean()
    )
    if mode == "reversal":
        return F.cross_entropy(scores.flatten(0, 1), y.flatten()) + 0.2 * first + edits
    return 0.5 * nll[:, 0].mean() + 0.2 * first + 0.5 * nll[:, 1].mean() + edits


def word_loss(
    scores: ms.Logits,
    halt: Float[torch.Tensor, "R S_target"],
    y: Targets,
    mask: Bool[torch.Tensor, "R S_target"],
    eos: int,
    endpoint: bool,
) -> Scalar:
    valid = mask & (y != eos)
    token = F.cross_entropy(scores[valid], y[valid])
    stop = F.binary_cross_entropy_with_logits(halt[mask], (y[mask] == eos).float())
    if not endpoint:
        return token + stop
    end = halt[mask & (y == eos)]
    hardest = halt.masked_fill(~valid, -torch.inf).max(1).values
    return token + stop + 0.5 * (F.softplus(1 - end) + F.softplus(1 + hardest)).mean()


def fact_loss(
    scores: ms.Logits,
    direct: ms.Logits,
    halt: Float[torch.Tensor, "R 2"],
    y: Targets,
    rooms: list[int],
    questions: int,
    phase: int | None,
    eos: int,
) -> Scalar:
    z = direct[:, 0, rooms]
    label = (y[:, 0, None] == torch.tensor(rooms, device=y.device)).long().argmax(1)
    # Match the same question in a different assignment of rooms.
    shift = (1 if phase == 1 else 2) * questions if phase else questions
    contrast = F.softplus(
        1 - (z - z.roll(shift, 0)).gather(1, label[:, None])
    ).flatten()
    ce = F.cross_entropy(scores[:, 0], y[:, 0], reduction="none")
    stop = F.binary_cross_entropy_with_logits(
        halt, (y == eos).float(), reduction="none"
    )
    margin = 0.5 * (F.softplus(1 - halt[:, 1]) + F.softplus(1 + halt[:, 0]))
    if phase:
        return (ce + (stop.mean(1) + margin) + 0.5 * contrast).mean()
    return ce.mean() + (stop.mean() + margin.mean()) + 0.5 * contrast.mean()
