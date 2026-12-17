from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from architectures.taal.configuration import TaalLayerConfig
from architectures.titans.configuration import NeuralMemoryConfig


class TaalQwen3Config(Qwen3Config):
    """Serializable Qwen and Titans-as-a-Layer architecture settings."""

    model_type = "taal_qwen3"

    def __init__(
        self,
        adapter_type: str = "memory",
        lora_rank: int = 0,
        lora_alpha: float = 16.0,
        static_adapter_width: int = 169,
        execution_precision: str = "bf16",
        working_memory_size: int = 4096,
        max_persistent_kv_tokens: int = 512,
        memory_dim: int = 256,
        memory_depth: int = 2,
        memory_conv_kernel_size: int = 4,
        memory_chunk_size: int = 1,
        memory_initial_forget: float = 0.01,
        memory_initial_momentum: float = 0.9,
        memory_initial_write_strength: float = 0.1,
        memory_pre_rmsnorm: bool = False,
        memory_mlp_output_layernorm: bool = False,
        memory_read_layernorm: bool = False,
        memory_norm_learned_scale: bool = False,
        memory_norm_residual: bool = False,
        memory_normalization_eps: float = 1e-6,
        memory_max_write_grad_norm: float | None = None,
        num_persistent_tokens: int = 8,
        persistent_init_std: float = 0.02,
        **kwargs,
    ):
        kwargs.pop("model_type", None)
        super().__init__(**kwargs)
        if type(working_memory_size) is not int or working_memory_size < 1:
            raise ValueError("working_memory_size must be a positive integer")
        if (
            type(max_persistent_kv_tokens) is not int
            or max_persistent_kv_tokens < 0
        ):
            raise ValueError(
                "max_persistent_kv_tokens must be a nonnegative integer"
            )

        if adapter_type not in ("memory", "static", "gated_delta"):
            raise ValueError("adapter_type must be memory, static, or gated_delta")
        if type(static_adapter_width) is not int or static_adapter_width < 1:
            raise ValueError("static_adapter_width must be positive")
        if execution_precision not in ("bf16", "fp32"):
            raise ValueError("execution_precision must be bf16 or fp32")
        if adapter_type in ("static", "gated_delta") and num_persistent_tokens != 0:
            raise ValueError("Static and gated-delta adapters have no persistent memory tokens")
        if type(lora_rank) is not int or lora_rank < 0:
            raise ValueError("lora_rank must be a nonnegative integer")
        if not 0 < lora_alpha < float("inf"):
            raise ValueError("lora_alpha must be finite and positive")
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.adapter_type = adapter_type
        self.static_adapter_width = static_adapter_width
        self.execution_precision = execution_precision

        memory = NeuralMemoryConfig(
            dim=memory_dim,
            depth=memory_depth,
            conv_kernel_size=memory_conv_kernel_size,
            chunk_size=memory_chunk_size,
            initial_forget=memory_initial_forget,
            initial_momentum=memory_initial_momentum,
            initial_write_strength=memory_initial_write_strength,
            pre_rmsnorm=memory_pre_rmsnorm,
            mlp_output_layernorm=memory_mlp_output_layernorm,
            read_layernorm=memory_read_layernorm,
            norm_learned_scale=memory_norm_learned_scale,
            norm_residual=memory_norm_residual,
            normalization_eps=memory_normalization_eps,
            max_write_grad_norm=memory_max_write_grad_norm,
        )
        if adapter_type == "memory":
            TaalLayerConfig(
                model_dim=self.hidden_size, memory=memory,
                num_persistent_tokens=num_persistent_tokens,
                persistent_init_std=persistent_init_std,
            )

        self.working_memory_size = working_memory_size
        # Qwen attention K/V retained outside the rolling working-memory
        # window. This is distinct from TaaL's internal learned prefix tokens.
        self.max_persistent_kv_tokens = max_persistent_kv_tokens
        self.memory_dim = memory.dim
        self.memory_depth = memory.depth
        self.memory_conv_kernel_size = memory.conv_kernel_size
        self.memory_chunk_size = memory.chunk_size
        self.memory_initial_forget = memory.initial_forget
        self.memory_initial_momentum = memory.initial_momentum
        self.memory_initial_write_strength = memory.initial_write_strength
        self.memory_pre_rmsnorm = memory.pre_rmsnorm
        self.memory_mlp_output_layernorm = memory.mlp_output_layernorm
        self.memory_read_layernorm = memory.read_layernorm
        self.memory_norm_learned_scale = memory.norm_learned_scale
        self.memory_norm_residual = memory.norm_residual
        self.memory_normalization_eps = memory.normalization_eps
        self.memory_max_write_grad_norm = memory.max_write_grad_norm
        self.num_persistent_tokens = num_persistent_tokens
        self.persistent_init_std = persistent_init_std

    def taal_layer_config(self) -> TaalLayerConfig:
        return TaalLayerConfig(
            model_dim=self.hidden_size,
            memory=NeuralMemoryConfig(
                dim=self.memory_dim,
                depth=self.memory_depth,
                conv_kernel_size=self.memory_conv_kernel_size,
                chunk_size=self.memory_chunk_size,
                initial_forget=self.memory_initial_forget,
                initial_momentum=self.memory_initial_momentum,
                initial_write_strength=self.memory_initial_write_strength,
                pre_rmsnorm=self.memory_pre_rmsnorm,
                mlp_output_layernorm=self.memory_mlp_output_layernorm,
                read_layernorm=self.memory_read_layernorm,
                norm_learned_scale=self.memory_norm_learned_scale,
                norm_residual=self.memory_norm_residual,
                normalization_eps=self.memory_normalization_eps,
                max_write_grad_norm=self.memory_max_write_grad_norm,
            ),
            num_persistent_tokens=self.num_persistent_tokens,
            persistent_init_std=self.persistent_init_std,
        )
