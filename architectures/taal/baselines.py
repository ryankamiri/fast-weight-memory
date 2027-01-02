"""Comparison adapters used by the matched TaaL experiments."""

from abc import ABC, abstractmethod

from torch import nn


class BaselineAdapter(nn.Module, ABC):
    @abstractmethod
    def reset_controls(self) -> None:
        """Initialize missing gates and controls when loading a base checkpoint."""


def validate_adapter(adapter_type: str, num_persistent_tokens: int, static_adapter_width: int) -> None:
    if adapter_type not in ("memory", "static", "gated_delta"):
        raise ValueError("adapter_type must be memory, static, or gated_delta")
    if adapter_type != "memory" and num_persistent_tokens != 0:
        raise ValueError("Baseline adapters cannot have persistent tokens")
    if type(static_adapter_width) is not int or static_adapter_width < 1:
        raise ValueError("static_adapter_width must be a positive integer")


def build_baseline(config) -> BaselineAdapter:
    if config.adapter_type == "gated_delta":
        from architectures.taal.gated_delta import GatedDeltaAdapter

        return GatedDeltaAdapter(config.hidden_size, config.memory_dim, config.memory_conv_kernel_size)
    if config.adapter_type == "static":
        try:
            from architectures.taal.legacy.static_adapter import StaticResidualAdapter
        except ModuleNotFoundError as exc:
            if not exc.name.startswith("architectures.taal.legacy"):
                raise
            raise RuntimeError("The static baseline requires the local architectures/taal/legacy archive") from exc

        return StaticResidualAdapter(config.hidden_size, config.static_adapter_width)
    raise ValueError(f"Unknown baseline adapter: {config.adapter_type}")
