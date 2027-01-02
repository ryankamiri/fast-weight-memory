"""Low-rank attention updates with unchanged pretrained weight keys."""
import math
import torch
from jaxtyping import Float
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Linear):
    def __init__(self, in_features, out_features, rank, alpha, bias=False):
        super().__init__(in_features, out_features, bias=bias)
        self.rank = rank
        self.scaling = alpha / rank
        self.lora_A: Float[torch.Tensor, "rank D_in"] = nn.Parameter(torch.empty(rank, in_features))
        self.lora_B: Float[torch.Tensor, "D_out rank"] = nn.Parameter(torch.empty(out_features, rank))
        self.reset_lora_parameters()

    def reset_lora_parameters(self):
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, inputs: Float[torch.Tensor, "*batch D_in"]) -> Float[torch.Tensor, "*batch D_out"]:
        return F.linear(inputs, self.weight, self.bias) + self.scaling * F.linear(
            F.linear(inputs, self.lora_A), self.lora_B)
