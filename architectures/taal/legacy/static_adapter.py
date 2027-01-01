"""Parameter-matched, stateless control for the recurrent TaaL branch."""

import torch
from jaxtyping import Bool, Float
from torch import nn
from torch.nn import functional as F

from architectures.taal.baselines import BaselineAdapter


class StaticResidualAdapter(BaselineAdapter):
    def __init__(self, model_dim: int, width: int):
        super().__init__()
        self.projection_in = nn.Linear(model_dim, width, bias=False)
        self.projection_out = nn.Linear(width, model_dim, bias=False)
        self.residual_gate: Float[torch.Tensor, ""] = nn.Parameter(torch.zeros(()))

    @torch.no_grad()
    def reset_controls(self) -> None:
        self.residual_gate.zero_()

    def forward(
        self,
        inputs: Float[torch.Tensor, "B S D_model"],
        state: None = None,
        write_mask: Bool[torch.Tensor, "B S"] | None = None,
        memory_read_scale: float = 1.0,
        prepend_memory_tokens: bool = True,
    ) -> tuple[Float[torch.Tensor, "B S D_model"], None]:
        if state is not None or memory_read_scale != 1.0:
            raise ValueError("Static adapters do not support memory interventions")
        # Padded batches provide a mask, but this adapter has no writes to suppress.
        if write_mask is not None and (write_mask.dtype != torch.bool or write_mask.shape != inputs.shape[:2]):
            raise ValueError("write_mask must be bool[B, S]")
        values: Float[torch.Tensor, "B S D_adapter"] = F.silu(self.projection_in(inputs))
        correction: Float[torch.Tensor, "B S D_model"] = self.projection_out(values)
        return inputs + self.residual_gate.tanh() * correction, None
