import torch
from beartype import beartype
from jaxtyping import Bool, Float, Int, jaxtyped
from typing_extensions import Unpack
from transformers.cache_utils import Cache
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer
from transformers.utils.generic import TransformersKwargs

from architectures.taal.qwen.lora import LoRALinear
from architectures.taal.configuration import TaalLayerConfig
from architectures.taal.layer import TaalLayer
from architectures.taal.baselines import build_baseline
from architectures.taal.gated_delta import GatedDeltaState
from architectures.titans.state import NeuralMemoryState


class TaalQwen3DecoderLayer(Qwen3DecoderLayer):
    """Qwen3 decoder preceded by one stateful Titans-as-a-Layer adapter."""

    def __init__(
        self,
        config: Qwen3Config,
        layer_idx: int,
        taal_config: TaalLayerConfig | None,
    ):
        if taal_config is not None and taal_config.model_dim != config.hidden_size:
            raise ValueError(
                "taal_config.model_dim must equal the Qwen hidden size"
            )
        super().__init__(config, layer_idx)
        if getattr(config, "lora_rank", 0):
            for name in ("q_proj", "v_proj"):
                original = getattr(self.self_attn, name)
                setattr(self.self_attn, name, LoRALinear(
                    original.in_features, original.out_features, config.lora_rank,
                    config.lora_alpha, bias=original.bias is not None))
        adapter_type = getattr(config, "adapter_type", "memory")
        if adapter_type != "memory":
            self.taal = build_baseline(config)
        else:
            if taal_config is None:
                raise ValueError("Memory adapters require TaalLayerConfig")
            self.taal = TaalLayer(taal_config)

    def forward_memory(
        self,
        hidden_states: Float[torch.Tensor, "B S D_model"],
        memory_state: NeuralMemoryState | GatedDeltaState | None = None,
        write_mask: Bool[torch.Tensor, "B S"] | None = None,
        memory_read_scale: float = 1.0,
        prepend_memory_tokens: bool = True,
    ) -> tuple[Float[torch.Tensor, "B S D_model"], NeuralMemoryState | GatedDeltaState | None]:
        """Run the explicit differentiable memory update and residual read."""
        return self.taal(
            hidden_states,
            state=memory_state,
            write_mask=write_mask,
            memory_read_scale=memory_read_scale,
            prepend_memory_tokens=prepend_memory_tokens,
        )

    def forward_decoder(
        self,
        hidden_states: Float[torch.Tensor, "B S D_model"],
        attention_mask: (
            Float[torch.Tensor, "#B #H S S_kv"]
            | Bool[torch.Tensor, "#B #H S S_kv"]
            | None
        ) = None,
        position_ids: Int[torch.Tensor, "#B S"] | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool = False,
        cache_position: Int[torch.Tensor, "S"] | None = None,
        position_embeddings: tuple[
            Float[torch.Tensor, "#B S D_head"],
            Float[torch.Tensor, "#B S D_head"],
        ]
        | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Float[torch.Tensor, "B S D_model"]:
        """Run the ordinary Qwen body, which is safe to checkpoint alone."""
        return super().forward(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        hidden_states: Float[torch.Tensor, "B S D_model"],
        attention_mask: (
            Float[torch.Tensor, "#B #H S S_kv"]
            | Bool[torch.Tensor, "#B #H S S_kv"]
            | None
        ) = None,
        position_ids: Int[torch.Tensor, "#B S"] | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool = False,
        cache_position: Int[torch.Tensor, "S"] | None = None,
        position_embeddings: tuple[
            Float[torch.Tensor, "#B S D_head"],
            Float[torch.Tensor, "#B S D_head"],
        ]
        | None = None,
        memory_state: NeuralMemoryState | GatedDeltaState | None = None,
        write_mask: Bool[torch.Tensor, "B S"] | None = None,
        memory_read_scale: float = 1.0,
        prepend_memory_tokens: bool = True,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[Float[torch.Tensor, "B S D_model"], NeuralMemoryState | GatedDeltaState | None]:
        # Memory changes the representation entering both the ordinary Qwen
        # residual path and attention. Its persistent tokens stay inside TaaL.
        hidden_states, next_memory_state = self.forward_memory(
            hidden_states,
            memory_state=memory_state,
            write_mask=write_mask,
            memory_read_scale=memory_read_scale,
            prepend_memory_tokens=prepend_memory_tokens,
        )
        hidden_states = self.forward_decoder(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        return hidden_states, next_memory_state
