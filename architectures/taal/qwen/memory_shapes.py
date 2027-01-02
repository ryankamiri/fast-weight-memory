"""Tensor contracts shared by the CoNAM study variants.

B counts passages. R counts question rows after expanding each passage's
state for its questions. S includes the query and any generated prefix.
S_logits is the number of positions scored, which can be smaller than S.
"""

from typing import TypeAlias

import torch
from jaxtyping import Bool, Float, Int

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

# A write intervention extracts a single answer span from one passage.
# The last axis of the strength tensor broadcasts over the feature axis.
SpanWrite: TypeAlias = tuple[
    Float[torch.Tensor, "1 H S_value d_m"],  # keys
    Float[torch.Tensor, "1 H S_value d_m"],  # values
    Float[torch.Tensor, "1 H S_value 1"],  # strengths
]
StrengthProfile: TypeAlias = Float[torch.Tensor, "L 1 H S_max 1"]

HeadRead: TypeAlias = Float[torch.Tensor, "R H S d_m"]
LayerRead: TypeAlias = Float[torch.Tensor, "R S H*d_m"]
Logits: TypeAlias = Float[torch.Tensor, "R S_logits vocab_size"]
Readout: TypeAlias = tuple[
    Logits,  # combined scores
    Logits,  # direct decoder scores
    Float[torch.Tensor, "R S_logits D_model"],  # retrieved embedding
    Int[torch.Tensor, "R S_target"],  # targets
    Bool[torch.Tensor, "R S_target"],  # valid targets
    Float[torch.Tensor, "R S_logits"] | None,  # stopping logits
    Float[torch.Tensor, "R S_logits H*d_m"],  # mean read over layers
]
