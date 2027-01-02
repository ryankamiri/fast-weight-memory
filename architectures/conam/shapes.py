"""Tensor contracts for the one-bank CoNAM model.

B counts passages. R counts question rows after expanding each passage's
state for its questions. S includes the query and any generated prefix.
S_logits is the number of positions scored, which can be smaller than S.
"""

from typing import TypeAlias

import torch
from jaxtyping import Float

# Each layer contains H independent MLPs. A common initialization [H, ...]
# broadcasts on the first write. Subsequent updates are per passage [B, H, ...].
InputWeight: TypeAlias = Float[torch.Tensor, "*batch H d_m d_f"]
OutputWeight: TypeAlias = Float[torch.Tensor, "*batch H d_f d_m"]
Weights: TypeAlias = tuple[InputWeight, OutputWeight]
Momentum: TypeAlias = Weights | tuple[float, float]
WriteState: TypeAlias = tuple[Weights, Momentum]

# k and v are written together for C tokens. The block's momentum coefficient
# is shared across both matrix axes. Each token has its own write strength.
WriteVectors: TypeAlias = Float[torch.Tensor, "B H C d_m"]
WriteStrength: TypeAlias = Float[torch.Tensor, "B H C 1"]
MomentumCoefficient: TypeAlias = Float[torch.Tensor, "B H 1 1"]

HeadRead: TypeAlias = Float[torch.Tensor, "R H S d_m"]
LayerRead: TypeAlias = Float[torch.Tensor, "R S H*d_m"]
Logits: TypeAlias = Float[torch.Tensor, "R S_logits vocab_size"]
