"""CoNAM local addresses, fast weights and blockwise writes."""

import torch
import torch.nn.functional as F
from jaxtyping import Float, Int
from torch import nn
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from architectures.conam import shapes as ms


def adapter(inp: int, out: int, rank: int) -> nn.Sequential:
    a = nn.Linear(inp, rank, bias=False)
    b = nn.Linear(rank, out, bias=False)
    nn.init.zeros_(b.weight)
    return nn.Sequential(a, b)


def widen(weights: ms.Weights) -> ms.Weights:
    """Study 206 doubled the hidden width again, sharing the learned parameters."""
    a, b = weights
    return torch.cat((a, a.roll(1, -2)), -1), F.normalize(
        torch.cat((b, b.roll(1, -1)), -2), dim=-2
    )


def update(
    state: ms.WriteState,
    key: ms.WriteVectors,
    value: ms.WriteVectors,
    strength: ms.WriteStrength,
    beta: ms.MomentumCoefficient,
) -> ms.WriteState:
    """Apply one block-averaged dot-product update with per-head momentum."""
    (a, b), momentum = state
    u: Float[torch.Tensor, "B H C d_f"] = key @ a
    sig: Float[torch.Tensor, "B H C d_f"] = u.sigmoid()
    hidden: Float[torch.Tensor, "B H C d_f"] = u * sig
    target: ms.WriteVectors = value * strength / key.size(-2)
    back: Float[torch.Tensor, "B H C d_f"] = target @ b.transpose(-1, -2)
    grad: ms.Weights = (
        key.transpose(-1, -2) @ (back * sig * (1 + u * (1 - sig))),
        hidden.transpose(-1, -2) @ target,
    )
    velocity: ms.Weights = tuple(
        beta * prev + delta for prev, delta in zip(momentum, grad, strict=True)
    )
    return (
        F.normalize(a + velocity[0], dim=-2),
        F.normalize(b + velocity[1], dim=-2),
    ), velocity


WINDOW = 12
TOKEN_SCALE = 10
LOCAL_WEIGHT = 0.15


class Address(nn.Module):
    """Pool the preceding tokens, excluding the current token, for writes and reads."""

    code: Float[torch.Tensor, "vocab_size d_m"]

    def __init__(self, vocab: Float[torch.Tensor, "vocab_size D_model"], width: int):
        super().__init__()
        self.value: Float[torch.Tensor, "d_m d_m"] = nn.Parameter(
            torch.eye(width, device=vocab.device)
        )
        codes = torch.randn(
            len(vocab), width, generator=torch.Generator().manual_seed(196)
        )
        self.register_buffer(
            "code", F.normalize(codes, dim=-1).to(vocab.device), persistent=False
        )
        self.where = nn.Linear(vocab.size(1), 1, bias=False, device=vocab.device)
        nn.init.zeros_(self.where.weight)
        self.proj: Float[torch.Tensor, "d_m d_m"] = nn.Parameter(
            torch.eye(width, device=vocab.device)
        )

    def forward(
        self,
        tokens: Int[torch.Tensor, "B S"],
        vocab: Float[torch.Tensor, "vocab_size D_model"],
    ) -> Float[torch.Tensor, "B 1 S d_m"]:
        raw: Float[torch.Tensor, "B S d_m"] = self.code[tokens]
        scores: Float[torch.Tensor, "B S"] = (
            self.where(vocab[tokens]).squeeze(-1) * TOKEN_SCALE
        )
        weights: Float[torch.Tensor, "B S w"] = (
            F.pad(scores, (WINDOW, 0), value=-100.0)
            .unfold(1, WINDOW, 1)[:, :-1]
            .softmax(-1)
        )
        pool: Float[torch.Tensor, "B S d_m"] = (
            F.pad(raw, (0, 0, WINDOW, 0)).unfold(1, WINDOW, 1)[:, :-1]
            * weights.unsqueeze(2)
        ).sum(-1)
        return F.normalize(pool @ self.proj, dim=-1)[:, None]


class HeadMemory(nn.Module):
    """One layer's parallel two-matrix MLPs, with MoNe-style projection adapters."""

    def __init__(self, att, rank, heads):
        super().__init__()
        d = att.k_proj.out_features
        self.heads = heads
        self.head_dim = att.head_dim
        if heads <= 0 or d % heads:
            raise ValueError("The memory heads must evenly divide the KV width")
        if d != att.v_proj.out_features or d != att.q_proj.in_features:
            raise ValueError("CoNAM requires equal KV and Transformer hidden widths")
        self.width = d // heads
        self.lora = nn.ModuleList(
            adapter(t.in_features, t.out_features, rank)
            for t in (att.q_proj, att.k_proj, att.v_proj)
        )
        # Draw in the historical order for seeded training. Only two matrices
        # belong to each CoNAM head. They expand once all layers are initialized.
        draw: Float[torch.Tensor, "3 H d_m d_m"] = F.normalize(
            torch.randn(3, heads, self.width, self.width), dim=-2
        )
        self.scale: Float[torch.Tensor, "2 D_model"] = nn.Parameter(torch.ones(2, d))
        self.bias: Float[torch.Tensor, "2 D_model"] = nn.Parameter(torch.zeros(2, d))
        self.lr = nn.Linear(d, heads)
        self.decay = nn.Linear(d, heads)
        self.gate = nn.Linear(d, heads)
        self.initial = nn.ParameterList([draw[0].clone(), draw[2].clone()])

    def address(
        self, z: Float[torch.Tensor, "B S D_model"], i
    ) -> Float[torch.Tensor, "B H S d_m"]:
        return F.normalize(
            F.silu(z * self.scale[i] + self.bias[i])
            .view(*z.shape[:2], self.heads, self.width)
            .transpose(1, 2),
            dim=-1,
        )

    def widen_initial(self) -> None:
        a, b = (weight.detach() for weight in self.initial)
        x = torch.cat((a, F.normalize(torch.randn_like(a), dim=-2)), dim=-1)
        y = torch.cat((b, F.normalize(torch.randn_like(b), dim=-2)), dim=-2)
        self.initial = nn.ParameterList([x, F.normalize(y, dim=-2)])

    def query(
        self, raw: Float[torch.Tensor, "R S D_q"], u: Float[torch.Tensor, "R S D_model"]
    ) -> ms.HeadRead:
        z: Float[torch.Tensor, "R S D_q"] = raw + self.lora[0](u)
        grouped: Float[torch.Tensor, "R S H_kv groups d_head"] = z.reshape(
            *z.shape[:2], self.heads * self.width // self.head_dim, -1, self.head_dim
        )
        return self.address(grouped.mean(3).flatten(2), 0)

    def write_block(
        self,
        attention,
        u: Float[torch.Tensor, "B C D_model"],
        rope,
        state: ms.WriteState,
        local: Float[torch.Tensor, "B 1 C d_m"] | None,
        adapter: Address | None,
    ):
        batch, size, _ = u.shape
        raw_key: Float[torch.Tensor, "B C D_kv"] = attention.k_proj(u)
        raw_value: Float[torch.Tensor, "B C D_kv"] = attention.v_proj(u)
        key: Float[torch.Tensor, "B H_kv C d_head"] = (
            (raw_key + self.lora[1](u))
            .view(batch, size, -1, self.head_dim)
            .transpose(1, 2)
        )
        _, key = apply_rotary_pos_emb(key, key, *rope)
        k: ms.WriteVectors = self.address(key.transpose(1, 2).flatten(2), 1)
        v: ms.WriteVectors = (
            F.silu(raw_value + self.lora[2](u))
            .view(batch, size, self.heads, self.width)
            .transpose(1, 2)
        )
        eta: ms.WriteStrength = F.softplus(self.lr(u)).transpose(1, 2).unsqueeze(-1)
        beta: ms.MomentumCoefficient = self.decay(u.mean(1)).sigmoid()[:, :, None, None]
        if adapter is not None:
            k = F.normalize(k + LOCAL_WEIGHT * local, dim=-1)
            v = v @ adapter.value
        return update(state, k, v, eta, beta), v


def read(q: ms.HeadRead, weights: ms.Weights) -> ms.HeadRead:
    return F.silu(q @ weights[0]) @ weights[1]
