from dataclasses import dataclass, field
from typing import TypeAlias

from architectures.shared.qwen.state import QwenSessionState
from architectures.titans.state import NeuralMemoryState
from architectures.taal.gated_delta import GatedDeltaState


NeuralMemoryStates: TypeAlias = dict[int, NeuralMemoryState | GatedDeltaState]


@dataclass
class TaalModelState(QwenSessionState):
    """Bounded K/V and one independent recurrent adapter state per Qwen layer."""

    memory_states: NeuralMemoryStates = field(default_factory=dict)
