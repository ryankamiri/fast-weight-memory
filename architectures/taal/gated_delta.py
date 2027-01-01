"""Same-host gated delta-rule adapter, not a replacement for Qwen attention.

Single-head adaptation of Yang et al. (2025), https://arxiv.org/abs/2412.06464.
The recurrence matches FLA's gated_delta_rule reference (state stored K x V).
Short causal convolutions, L2 q/k normalization and gated RMS output follow
https://github.com/fla-org/flash-linear-attention/blob/main/fla/layers/gated_deltanet.py.
Pure PyTorch block solves compute the exact token recurrence; unlike Titans,
block size changes execution grouping, never when the state is updated.
"""

from dataclasses import dataclass
import math

import torch
from jaxtyping import Bool, Float, Float32
from torch import nn
from torch.nn import functional as F

from architectures.shared.causal_conv import CausalDepthwiseConv1d
from architectures.taal.baselines import BaselineAdapter


@dataclass
class GatedDeltaState:
    matrix: Float32[torch.Tensor, "B D_key D_value"]
    query_conv_history: Float[torch.Tensor, "B D S_history"] | None = None
    key_conv_history: Float[torch.Tensor, "B D S_history"] | None = None
    value_conv_history: Float[torch.Tensor, "B D S_history"] | None = None

    def detach(self):
        return GatedDeltaState(
            self.matrix.detach(),
            None if self.query_conv_history is None else self.query_conv_history.detach(),
            None if self.key_conv_history is None else self.key_conv_history.detach(),
            None if self.value_conv_history is None else self.value_conv_history.detach(),
        )


def gated_delta_rule(
    queries: Float32[torch.Tensor, "B S D_key"],
    keys: Float32[torch.Tensor, "B S D_key"],
    values: Float32[torch.Tensor, "B S D_value"],
    beta: Float32[torch.Tensor, "B S"],
    log_decay: Float32[torch.Tensor, "B S"],
    matrix: Float32[torch.Tensor, "B D_key D_value"],
    block_size: int = 64,
) -> tuple[Float32[torch.Tensor, "B S D_value"], Float32[torch.Tensor, "B D_key D_value"]]:
    """S_t = alpha_t S_(t-1) + beta_t k_t (v_t - alpha_t k_t S_(t-1))."""
    if type(block_size) is not int or block_size < 1:
        raise ValueError("block_size must be positive")
    B, S, D = keys.shape
    if queries.shape != keys.shape or beta.shape != (B, S) or log_decay.shape != (B, S):
        raise ValueError("q/k and beta/decay shapes must agree")
    if values.shape[:2] != (B, S) or matrix.shape != (B, D, values.shape[-1]):
        raise ValueError("value/state shapes must agree")
    if S == 0:
        raise ValueError("The gated delta recurrence requires at least one token")
    outputs: list[Float32[torch.Tensor, "B C D_value"]] = []
    for start in range(0, S, block_size):
        end = min(start + block_size, S)
        q: Float32[torch.Tensor, "B C D_key"]
        k: Float32[torch.Tensor, "B C D_key"]
        v: Float32[torch.Tensor, "B C D_value"]
        q, k, v = queries[:, start:end] / math.sqrt(D), keys[:, start:end], values[:, start:end]
        b: Float32[torch.Tensor, "B C 1"] = beta[:, start:end, None]
        g: Float32[torch.Tensor, "B C"] = log_decay[:, start:end].cumsum(dim=1)
        C = end - start
        # Only past-to-present decays are exponentiated, avoiding overflow in
        # the unused upper triangle when forgetting is strong.
        decay: Float32[torch.Tensor, "B C C"] = (g[:, :, None] - g[:, None, :]).tril().exp().tril()
        transition: Float32[torch.Tensor, "B C C"] = (b * (k @ k.transpose(-1, -2)) * decay).tril(diagonal=-1)
        transition = transition + torch.eye(C, dtype=k.dtype, device=k.device)
        rhs: Float32[torch.Tensor, "B C D_value"] = b * (v - g.exp().unsqueeze(-1) * (k @ matrix))
        updates: Float32[torch.Tensor, "B C D_value"] = torch.linalg.solve_triangular(
            transition, rhs, upper=False, unitriangular=True
        )
        outputs.append(g.exp().unsqueeze(-1) * (q @ matrix) + ((q @ k.transpose(-1, -2)) * decay) @ updates)
        matrix = g[:, -1, None, None].exp() * matrix + (k * (g[:, -1:] - g).exp().unsqueeze(-1)).transpose(-1, -2) @ updates
    return torch.cat(outputs, dim=1), matrix


class GatedDeltaAdapter(BaselineAdapter):
    def __init__(self, model_dim: int, memory_dim: int, conv_kernel_size: int = 4):
        super().__init__()
        self.memory_dim = memory_dim
        self.query_projection = nn.Linear(model_dim, memory_dim, bias=False)
        self.key_projection = nn.Linear(model_dim, memory_dim, bias=False)
        self.value_projection = nn.Linear(model_dim, memory_dim, bias=False)
        self.output_gate = nn.Linear(model_dim, memory_dim, bias=False)
        self.decay_projection = nn.Linear(model_dim, 1, bias=False)
        self.beta_projection = nn.Linear(model_dim, 1, bias=False)
        self.query_conv = CausalDepthwiseConv1d(memory_dim, conv_kernel_size)
        self.key_conv = CausalDepthwiseConv1d(memory_dim, conv_kernel_size)
        self.value_conv = CausalDepthwiseConv1d(memory_dim, conv_kernel_size)
        self.output_projection = nn.Linear(memory_dim, model_dim, bias=False)
        self.output_norm = nn.RMSNorm(memory_dim, eps=1e-6)
        self.A_log: Float[torch.Tensor, ""] = nn.Parameter(torch.empty(()))
        self.dt_bias: Float[torch.Tensor, ""] = nn.Parameter(torch.empty(()))
        self.residual_gate: Float[torch.Tensor, ""] = nn.Parameter(torch.zeros(()))
        self.reset_controls()
        self.reads_enabled = True

    @torch.no_grad()
    def reset_controls(self):
        # Deterministic log-spaced midpoint of FLA's dt initialization range;
        # the decay projection learns token-dependent rates from this start.
        self.A_log.fill_(math.log(8.0))
        dt = 0.01
        self.dt_bias.fill_(dt + math.log(-math.expm1(-dt)))
        self.output_norm.weight.fill_(1)
        self.residual_gate.zero_()

    def initial_state(self, B: int) -> GatedDeltaState:
        return GatedDeltaState(torch.zeros(B, self.memory_dim, self.memory_dim, device=self.residual_gate.device, dtype=torch.float32))

    def forward(
        self,
        inputs: Float[torch.Tensor, "B S D_model"],
        state: GatedDeltaState | None = None,
        write_mask: Bool[torch.Tensor, "B S"] | None = None,
        memory_read_scale: float = 1.0,
        prepend_memory_tokens: bool = True,
    ) -> tuple[Float[torch.Tensor, "B S D_model"], GatedDeltaState]:
        B, S, _ = inputs.shape
        if state is None:
            state = self.initial_state(B)
        if not isinstance(state, GatedDeltaState):
            raise TypeError("Gated DeltaNet requires GatedDeltaState")
        if state.matrix.shape != (B, self.memory_dim, self.memory_dim):
            raise ValueError("Gated delta state must match this batch and memory width")
        q: Float[torch.Tensor, "B S D"]
        q_history: Float[torch.Tensor, "B D S_history"]
        q, q_history = self.query_conv(self.query_projection(inputs), state.query_conv_history)
        k: Float[torch.Tensor, "B S D"]
        k_history: Float[torch.Tensor, "B D S_history"]
        k, k_history = self.key_conv(self.key_projection(inputs), state.key_conv_history)
        v: Float[torch.Tensor, "B S D"]
        v_history: Float[torch.Tensor, "B D S_history"]
        v, v_history = self.value_conv(self.value_projection(inputs), state.value_conv_history)
        q, k = F.normalize(F.silu(q).float(), dim=-1), F.normalize(F.silu(k).float(), dim=-1)
        v = F.silu(v).float()
        beta: Float32[torch.Tensor, "B S"] = self.beta_projection(inputs).float().squeeze(-1).sigmoid()
        log_decay: Float32[torch.Tensor, "B S"] = -self.A_log.float().exp() * F.softplus(
            self.decay_projection(inputs).float().squeeze(-1) + self.dt_bias.float()
        )
        if write_mask is not None:
            if write_mask.shape != (B, S) or write_mask.dtype != torch.bool:
                raise ValueError("write_mask must be bool[B, S]")
            beta = beta * write_mask
        read: Float32[torch.Tensor, "B S D"]
        matrix: Float32[torch.Tensor, "B D D"]
        read, matrix = gated_delta_rule(q, k, v, beta, log_decay, state.matrix)
        correction: Float[torch.Tensor, "B S D_model"] = self.output_projection(
            self.output_norm(read.to(inputs.dtype)) * F.silu(self.output_gate(inputs))
        )
        scale = memory_read_scale if self.reads_enabled else 0.0
        return inputs + scale * self.residual_gate.tanh() * correction, GatedDeltaState(matrix, q_history, k_history, v_history)
