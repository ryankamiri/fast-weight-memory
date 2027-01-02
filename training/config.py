"""Typed experiment settings loaded from a single YAML file."""

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
from typing import Literal

import yaml


@dataclass
class RecordRange:
    start: int = 0
    end: int | None = None
    split: str = "train"


@dataclass
class BridgeMemoryRecordRange(RecordRange):
    conditions: list[str] | None = None
    query_variants: list[str] | None = None


@dataclass
class ModelConfig(ABC):
    model_id: str = "Qwen/Qwen3-0.6B-Base"
    revision: str | None = None
    max_persistent_kv_tokens: int = 512

    @property
    @abstractmethod
    def architecture(self) -> str:
        """Stateful model architecture selected by this concrete config type."""


@dataclass
class TTCDModelConfig(ModelConfig):
    fast_weight_layers: list[int] = field(default_factory=lambda: [0, 7, 14, 21])
    teacher_window_size: int = 8192
    student_window_size: int = 4096
    chunk_size: int = 4096
    fast_weight_lr: float = 0.3
    fast_weight_read_scale: float = 1.0
    use_projection: bool = True
    use_conv: bool = True
    conv_kernel_size: int = 5
    dynamic_beta: bool = True
    normalize_student_features: bool = False

    @property
    def architecture(self) -> Literal["ttcd"]:
        return "ttcd"


@dataclass
class TaalModelConfig(ModelConfig):
    lora_rank: int = 0
    lora_alpha: float = 16.0
    adapter_type: str = "memory"
    static_adapter_width: int = 169
    execution_precision: str = "bf16"
    working_memory_size: int = 2048
    memory_dim: int = 128
    memory_depth: int = 2
    memory_conv_kernel_size: int = 4
    memory_chunk_size: int = 1
    memory_initial_forget: float = 0.01
    memory_initial_momentum: float = 0.9
    memory_initial_write_strength: float = 0.1
    memory_pre_rmsnorm: bool = False
    memory_mlp_output_layernorm: bool = False
    memory_read_layernorm: bool = False
    memory_norm_learned_scale: bool = False
    memory_norm_residual: bool = False
    memory_normalization_eps: float = 1e-6
    memory_max_write_grad_norm: float | None = None
    num_persistent_tokens: int = 8
    persistent_init_std: float = 0.02

    @property
    def architecture(self) -> Literal["taal"]:
        return "taal"


@dataclass
class DataConfig(ABC):
    dataset_id: str = "ryankamiri/prolong-qwen"
    revision: str | None = None
    allow_train_val_overlap: bool = False
    batch_size: int = 1
    seq_len: int = 65536
    num_workers: int = 2
    shuffle_buffer_size: int = 128

    @property
    @abstractmethod
    def record_format(self) -> str:
        """Dataset row schema selected by this concrete config type."""


@dataclass
class CausalLMDataConfig(DataConfig):
    split_files: dict[str, str] = field(default_factory=dict)
    manifest_path: str | None = None
    variable_length: bool = False
    preserve_order: bool = False
    train: RecordRange = field(default_factory=lambda: RecordRange(64))
    val: RecordRange = field(default_factory=lambda: RecordRange(0, 64))

    @property
    def record_format(self) -> Literal["causal_lm"]:
        return "causal_lm"


@dataclass
class BridgeMemoryDataConfig(DataConfig):
    dataset_id: str = "ryankamiri/ttcd-bridge-memory"
    dataset_config: str = ""
    query_fresh_writes_enabled: bool = True
    train: BridgeMemoryRecordRange = field(default_factory=BridgeMemoryRecordRange)
    val: BridgeMemoryRecordRange = field(default_factory=BridgeMemoryRecordRange)

    @property
    def record_format(self) -> Literal["bridge_memory"]:
        return "bridge_memory"


@dataclass
class LossConfig(ABC):
    all_tokens_weight: float = 1.0

    @property
    @abstractmethod
    def objective(self) -> str:
        """Training objective selected by this concrete config type."""


@dataclass
class CausalLMLossConfig(LossConfig):
    eos_weight: float = 1.0
    reduction: str = "token_mean"
    prompt_weight: float = 0.0

    @property
    def objective(self) -> Literal["causal_lm"]:
        return "causal_lm"


@dataclass
class BridgeMemoryLossConfig(LossConfig):
    delayed_answer_weight: float = 0.0

    @property
    def objective(self) -> Literal["bridge_memory"]:
        return "bridge_memory"


@dataclass
class OptimizerConfig:
    lora_lr_multiplier: float = 1.0
    lr: float = 1e-5
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.1
    gate_lr_multiplier: float = 1.0
    gate_max_grad_norm: float | None = None


@dataclass
class SchedulerConfig:
    warmup_steps: int = 20
    schedule_steps: int = 10000
    final_lr: float = 1e-6


@dataclass
class LoopConfig:
    seed: int = 42
    max_steps: int = 10000
    gradient_accumulation_steps: int = 16
    gradient_checkpointing: bool = True
    max_grad_norm: float = 1.0
    eval_every_steps: int = 100
    eval_at_end: bool = True
    log_every_steps: int = 10
    trainable_parameters: str = "all"
    initial_taal_gate: float | None = None
    initialize_from_checkpoint: str | None = None
    early_stop_val_loss: float | None = None
    early_stop_accuracy_metric: str | None = None
    save_traces: bool = False


@dataclass
class ValidationConfig(ABC):
    @property
    @abstractmethod
    def read_scales(self) -> list[float]:
        """Architecture-specific memory-read scales used for validation."""


@dataclass
class TTCDValidationConfig(ValidationConfig):
    fast_weight_read_scales: list[float] = field(default_factory=lambda: [1.0, 0.5, 0.0])

    @property
    def read_scales(self) -> list[float]:
        return self.fast_weight_read_scales


@dataclass
class TaalValidationConfig(ValidationConfig):
    context_access: str = "evicted"
    include_train_probe: bool = True
    include_likelihood_probe: bool = True
    probe_families: int = 0
    train_probe_families: int | None = None
    probe_max_new_tokens: int = 8
    memory_read_scales: list[float] = field(default_factory=lambda: [1.0, 0.5, 0.0])

    @property
    def read_scales(self) -> list[float]:
        return self.memory_read_scales


@dataclass
class CheckpointConfig:
    save_training_state: bool = False
    output_dir: str = "checkpoints"
    save_best: bool = True
    save_final: bool = True
    save_steps: list[int] = field(default_factory=list)
    selection_metric: str = "val/loss"
    selection_mode: str = "min"


@dataclass
class WandbConfig:
    project: str = "fast-weight-memory"
    entity: str | None = None
    name: str | None = None


@dataclass
class TrainingConfig:
    model: TTCDModelConfig | TaalModelConfig = field(default_factory=TTCDModelConfig)
    data: CausalLMDataConfig | BridgeMemoryDataConfig = field(default_factory=CausalLMDataConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    loss: CausalLMLossConfig | BridgeMemoryLossConfig = field(default_factory=CausalLMLossConfig)
    training: LoopConfig = field(default_factory=LoopConfig)
    validation: TTCDValidationConfig | TaalValidationConfig = field(default_factory=TTCDValidationConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)
    checkpoints: CheckpointConfig = field(default_factory=CheckpointConfig)

    def to_dict(self):
        values = asdict(self)
        if isinstance(self.validation, TaalValidationConfig) and self.validation.include_train_probe:
            values["validation"].pop("include_train_probe")
        if isinstance(self.validation, TaalValidationConfig) and self.validation.include_likelihood_probe:
            values["validation"].pop("include_likelihood_probe")
        if isinstance(self.validation, TaalValidationConfig) and self.validation.train_probe_families is None:
            values["validation"].pop("train_probe_families")
        # Fresh-training manifests predate warm starts. Keep their unchanged
        # recipe identity so existing checkpoint audits still match exactly.
        if self.training.initialize_from_checkpoint is None:
            values["training"].pop("initialize_from_checkpoint")
        if not self.checkpoints.save_training_state:
            values["checkpoints"].pop("save_training_state")
        if isinstance(self.data, CausalLMDataConfig) and not self.data.split_files:
            values["data"].pop("split_files")
            values["data"].pop("manifest_path")
        if isinstance(self.validation, TaalValidationConfig) and not self.validation.probe_families:
            values["validation"].pop("probe_families")
            values["validation"].pop("probe_max_new_tokens")
        if isinstance(self.validation, TaalValidationConfig) and self.validation.context_access == "evicted":
            values["validation"].pop("context_access")
        if values["model"].get("lora_rank") == 0:
            values["model"].pop("lora_rank", None)
            values["model"].pop("lora_alpha", None)
        if values["optimizer"].get("lora_lr_multiplier") == 1.0:
            values["optimizer"].pop("lora_lr_multiplier", None)
        # Preserve the identity of historical recipes when new controls are unused.
        for name, default in (("adapter_type", "memory"), ("static_adapter_width", 169), ("execution_precision", "bf16")):
            if values["model"].get(name) == default:
                values["model"].pop(name)
        if values["loss"].get("eos_weight") == 1.0:
            values["loss"].pop("eos_weight")
        if values["loss"].get("prompt_weight") == 0.0:
            values["loss"].pop("prompt_weight")
        if values["loss"].get("reduction") == "token_mean":
            values["loss"].pop("reduction")
        values["model"]["architecture"] = self.model.architecture
        values["data"]["record_format"] = self.data.record_format
        values["loss"]["objective"] = self.loss.objective
        return values

    def validate(self):
        if isinstance(self.loss, CausalLMLossConfig) and self.loss.reduction not in ("token_mean", "example_mean"):
            raise ValueError("Causal-LM reduction must be token_mean or example_mean")
        if isinstance(self.loss, CausalLMLossConfig) and (not math.isfinite(self.loss.eos_weight) or self.loss.eos_weight < 0):
            raise ValueError("eos_weight must be finite and nonnegative")
        if isinstance(self.model, TaalModelConfig):
            if type(self.model.static_adapter_width) is not int or self.model.static_adapter_width < 1:
                raise ValueError("static_adapter_width must be a positive integer")
            if self.model.execution_precision not in ("bf16", "fp32"):
                raise ValueError("execution_precision must be bf16 or fp32")
            if self.model.adapter_type not in ("memory", "static", "gated_delta"):
                raise ValueError("adapter_type must be memory, static, or gated_delta")
            if self.model.adapter_type in ("static", "gated_delta") and self.model.num_persistent_tokens != 0:
                raise ValueError("Static and gated-delta adapters cannot have persistent tokens")
        checkpoint = self.training.initialize_from_checkpoint
        if checkpoint is not None:
            if not isinstance(checkpoint, str) or not checkpoint.strip():
                raise ValueError("initialize_from_checkpoint must be a nonempty local path")
            if not isinstance(self.model, TaalModelConfig):
                raise ValueError("Checkpoint initialization currently supports TaaL only")
            if self.training.initial_taal_gate is not None:
                raise ValueError("Checkpoint initialization must preserve learned gates")
        threshold = self.training.early_stop_val_loss
        accuracy = self.training.early_stop_accuracy_metric
        if (threshold is None) != (accuracy is None):
            raise ValueError("Early stopping requires both a loss threshold and accuracy metric")
        if threshold is not None and (
            type(threshold) not in (int, float) or not math.isfinite(threshold)
            or threshold <= 0 or not isinstance(accuracy, str) or not accuracy.startswith("val/")
        ):
            raise ValueError("Early stopping requires a positive finite loss and val/ accuracy metric")
        split_data = isinstance(self.data, CausalLMDataConfig) and bool(self.data.split_files)
        if isinstance(self.loss, CausalLMLossConfig):
            if not math.isfinite(self.loss.prompt_weight) or self.loss.prompt_weight < 0:
                raise ValueError("prompt_weight must be finite and nonnegative")
            if self.loss.prompt_weight and (not split_data or self.loss.reduction != "example_mean"):
                raise ValueError("Prompt NTP requires retrieval splits and example_mean reduction")
        if split_data:
            if not isinstance(self.model, TaalModelConfig):
                raise ValueError("Retrieval training probes currently require TaaL")

            if set(self.data.split_files) != {"train", "val"} or not self.data.manifest_path:
                raise ValueError("Split-file training requires train/val files and a manifest")

            if self.data.num_workers != 0 or not self.data.variable_length:
                raise ValueError("Resumable retrieval requires variable_length and num_workers=0")
            if type(self.data.batch_size) is int and self.data.batch_size > 1 and (
                not isinstance(self.loss, CausalLMLossConfig) or self.loss.reduction != "example_mean"
            ):
                raise ValueError("Retrieval minibatches require example_mean to preserve equal episode weighting")

            if self.data.train != RecordRange(0, None, "train") or self.data.val != RecordRange(0, None, "val"):
                raise ValueError("Use complete retrieval splits; probe selection keeps families intact")

        if self.checkpoints.save_training_state and (not split_data or not isinstance(self.model, TaalModelConfig)):
            raise ValueError("Faithful resume currently requires manifest-backed split files")

        if isinstance(self.validation, TaalValidationConfig):
            if type(self.validation.include_likelihood_probe) is not bool:
                raise ValueError("include_likelihood_probe must be boolean")
            if not self.validation.include_likelihood_probe and (not self.validation.probe_families or self.checkpoints.selection_metric == "val/loss"):
                raise ValueError("Generation-only probes require a generation selection metric")
            if type(self.validation.include_train_probe) is not bool:
                raise ValueError("include_train_probe must be boolean")
            if self.validation.context_access not in {"evicted", "full_context"}:
                raise ValueError("Unknown retrieval context_access")

            train_count = self.validation.train_probe_families
            if train_count is not None and (type(train_count) is not int or train_count < 1
                                           or not self.validation.include_train_probe):
                raise ValueError("train_probe_families requires a positive integer and enabled training probes")

            if type(self.validation.probe_families) is not int or self.validation.probe_families < 0:
                raise ValueError("probe_families must be a nonnegative integer")

            if type(self.validation.probe_max_new_tokens) is not int or self.validation.probe_max_new_tokens < 1:
                raise ValueError("probe_max_new_tokens must be positive")

            if split_data and not self.validation.probe_families:
                raise ValueError("Retrieval training requires family-complete generation probes")

            if self.validation.probe_families and not split_data:
                raise ValueError("Retrieval probes require manifest-backed splits")

        if self.training.save_traces and (
            not isinstance(self.model, TaalModelConfig)
            or not (self.data.dataset_id.endswith(".jsonl") or split_data)
        ):
            raise ValueError("Training traces currently require local TaaL data")
        if self.training.save_traces and not self.checkpoints.save_final:
            raise ValueError("Training traces require a final checkpoint")
        if isinstance(self.data, CausalLMDataConfig):
            if type(self.data.variable_length) is not bool or type(self.data.preserve_order) is not bool:
                raise ValueError("Causal-LM data flags must be boolean")
            if self.data.variable_length and self.data.batch_size != 1 and not split_data:
                raise ValueError("Variable-length minibatches require a manifest-backed retrieval tokenizer")
        if isinstance(self.model, TaalModelConfig):
            cap = self.model.memory_max_write_grad_norm
            if cap is not None and (type(cap) not in (int, float) or not math.isfinite(cap) or cap <= 0):
                raise ValueError("memory_max_write_grad_norm must be finite and positive")
        if isinstance(self.data, CausalLMDataConfig) != isinstance(self.loss, CausalLMLossConfig):
            raise ValueError("Causal-LM data requires a causal-LM loss config")
        if isinstance(self.data, BridgeMemoryDataConfig) != isinstance(self.loss, BridgeMemoryLossConfig):
            raise ValueError("Bridge-memory data requires a bridge-memory loss config")
        scopes = {"all", "ttcd_only", "taal_only", "taal_lora"}
        if self.training.trainable_parameters not in scopes:
            raise ValueError(
                "training.trainable_parameters must be all, ttcd_only, taal_only, or taal_lora"
            )
        if isinstance(self.model, TTCDModelConfig):
            if not isinstance(self.validation, TTCDValidationConfig):
                raise ValueError("TTCD models require TTCD validation settings")
            if self.training.trainable_parameters in ("taal_only", "taal_lora"):
                raise ValueError("TTCD models cannot use taal_only training")
            if self.training.trainable_parameters == "ttcd_only" and not self.model.fast_weight_layers:
                raise ValueError("ttcd_only training requires fast-weight layers")
        elif isinstance(self.model, TaalModelConfig):
            for name in ("memory_pre_rmsnorm", "memory_mlp_output_layernorm", "memory_read_layernorm", "memory_norm_learned_scale", "memory_norm_residual"):
                if type(getattr(self.model, name)) is not bool:
                    raise ValueError(f"{name} must be a boolean")

            epsilon = self.model.memory_normalization_eps
            if type(epsilon) not in (int, float) or not math.isfinite(epsilon) or epsilon <= 0:
                raise ValueError("memory_normalization_eps must be finite and positive")

            if not isinstance(self.validation, TaalValidationConfig):
                raise ValueError("TaaL models require TaaL validation settings")
            if self.training.trainable_parameters == "ttcd_only":
                raise ValueError("TaaL models cannot use ttcd_only training")
            gate = self.training.initial_taal_gate
            if gate is not None and (
                type(gate) not in (int, float)
                or not math.isfinite(gate)
                or not 0 <= gate < 1
            ):
                raise ValueError("initial_taal_gate must be in [0, 1)")
            for name in (
                "working_memory_size",
                "memory_dim",
                "memory_depth",
                "memory_conv_kernel_size",
                "memory_chunk_size",
                "num_persistent_tokens",
            ):
                value = getattr(self.model, name)
                if name == "num_persistent_tokens" and type(value) is int and value == 0:
                    continue
                if type(value) is not int or value < 1:
                    raise ValueError(f"{name} must be a positive integer")
            for name in (
                "memory_initial_forget",
                "memory_initial_momentum",
                "memory_initial_write_strength",
            ):
                value = getattr(self.model, name)
                if (
                    type(value) not in (int, float)
                    or not math.isfinite(value)
                    or not 0 < value < 1
                ):
                    raise ValueError(
                        f"{name} must be finite and strictly between 0 and 1"
                    )
            if (
                type(self.model.persistent_init_std) not in (int, float)
                or not math.isfinite(self.model.persistent_init_std)
                or self.model.persistent_init_std <= 0
            ):
                raise ValueError("persistent_init_std must be finite and positive")
        elif self.training.initial_taal_gate is not None:
            raise ValueError("initial_taal_gate requires a TaaL model")
        weights = [("all_tokens_weight", self.loss.all_tokens_weight)]
        if isinstance(self.loss, BridgeMemoryLossConfig):
            weights.append(("delayed_answer_weight", self.loss.delayed_answer_weight))
        for name, value in weights:
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite nonnegative number")
        if isinstance(self.loss, CausalLMLossConfig) and self.loss.all_tokens_weight == 0:
            raise ValueError("Causal-LM all_tokens_weight must be positive")
        if isinstance(self.data, BridgeMemoryDataConfig):
            if type(self.data.query_fresh_writes_enabled) is not bool:
                raise ValueError("query_fresh_writes_enabled must be a boolean")
            if not self.data.query_fresh_writes_enabled and (
                not isinstance(self.model, TaalModelConfig) or self.model.memory_chunk_size != 1
            ):
                raise ValueError("No-fresh query training requires TaaL memory_chunk_size=1")
            if not self.data.dataset_config.strip():
                raise ValueError("bridge_memory data requires data.dataset_config")
            if self.loss.delayed_answer_weight == 0:
                raise ValueError("bridge_memory training requires delayed_answer_weight > 0")
        scales = self.validation.read_scales
        if not isinstance(scales, list) or not scales:
            raise ValueError("Validation read scales must be a nonempty list")
        training_read_scale = (
            self.model.fast_weight_read_scale
            if isinstance(self.model, TTCDModelConfig)
            else 1.0
        )
        for scale in [training_read_scale, *scales]:
            if type(scale) not in (int, float) or not math.isfinite(scale) or scale < 0:
                raise ValueError("Memory-read scales must be finite nonnegative numbers")
        if 1.0 not in scales or len(set(scales)) != len(scales):
            raise ValueError("Validation read scales must include 1.0 and have no duplicates")
        if not isinstance(self.checkpoints.output_dir, str) or not self.checkpoints.output_dir.strip():
            raise ValueError("checkpoints.output_dir must be a nonempty path")
        if not isinstance(self.checkpoints.selection_metric, str) or not self.checkpoints.selection_metric.startswith("val/"):
            raise ValueError("checkpoints.selection_metric must name a validation metric")
        if self.checkpoints.selection_mode not in {"min", "max"}:
            raise ValueError("checkpoints.selection_mode must be min or max")
        for name, flag in (
            ("allow_train_val_overlap", self.data.allow_train_val_overlap),
            ("gradient_checkpointing", self.training.gradient_checkpointing),
            ("eval_at_end", self.training.eval_at_end),
            ("save_traces", self.training.save_traces),
            ("save_training_state", self.checkpoints.save_training_state),
            ("save_best", self.checkpoints.save_best),
            ("save_final", self.checkpoints.save_final),
        ):
            if type(flag) is not bool:
                raise ValueError(f"{name} must be a boolean")
        positive_integers = {
            "max_steps": self.training.max_steps,
            "batch_size": self.data.batch_size,
            "seq_len": self.data.seq_len,
            "shuffle_buffer_size": self.data.shuffle_buffer_size,
            "gradient_accumulation_steps": self.training.gradient_accumulation_steps,
            "eval_every_steps": self.training.eval_every_steps,
            "log_every_steps": self.training.log_every_steps,
            "schedule_steps": self.scheduler.schedule_steps,
        }
        for name, value in positive_integers.items():
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        save_steps = self.checkpoints.save_steps
        if not isinstance(save_steps, list):
            raise ValueError("checkpoints.save_steps must be a list")
        if any(type(step) is not int or not 1 <= step <= self.training.max_steps for step in save_steps):
            raise ValueError("checkpoints.save_steps must contain positive steps within max_steps")
        if len(save_steps) != len(set(save_steps)):
            raise ValueError("checkpoints.save_steps must contain unique steps")
        if self.data.seq_len < 2:
            raise ValueError("seq_len must allow at least one next-token prediction")
        for name, value in (("num_workers", self.data.num_workers),
                            (
                                "max_persistent_kv_tokens",
                                self.model.max_persistent_kv_tokens,
                            ),
                            ("seed", self.training.seed),
                            ("warmup_steps", self.scheduler.warmup_steps)):
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.scheduler.warmup_steps >= self.scheduler.schedule_steps:
            raise ValueError("warmup_steps must be smaller than schedule_steps")
        for name, value in (("lr", self.optimizer.lr), ("eps", self.optimizer.eps),
                            ("max_grad_norm", self.training.max_grad_norm)):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(self.optimizer.gate_lr_multiplier) or self.optimizer.gate_lr_multiplier <= 0:
            raise ValueError("gate_lr_multiplier must be finite and positive")

        gate_clip = self.optimizer.gate_max_grad_norm
        if gate_clip is not None and (not math.isfinite(gate_clip) or gate_clip <= 0):
            raise ValueError("gate_max_grad_norm must be finite and positive")

        if isinstance(self.model, TaalModelConfig):
            if (self.model.memory_norm_learned_scale or self.model.memory_norm_residual) and not self.model.memory_mlp_output_layernorm:
                raise ValueError("Memory scale/residual requires normalized writes and reads")

        for value in (self.optimizer.beta1, self.optimizer.beta2):
            if not 0 <= value < 1:
                raise ValueError("AdamW betas must be in [0, 1)")
        if not math.isfinite(self.optimizer.weight_decay) or self.optimizer.weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative")
        if not 0 <= self.scheduler.final_lr <= self.optimizer.lr:
            raise ValueError("final_lr must be between zero and peak lr")
        for bounds in (self.data.train, self.data.val):
            if type(bounds.start) is not int or bounds.start < 0:
                raise ValueError("Record range start must be a nonnegative integer")
            if bounds.end is not None and (type(bounds.end) is not int or bounds.end <= bounds.start):
                raise ValueError("Record range end must be greater than start")
            if not isinstance(bounds.split, str) or not bounds.split:
                raise ValueError("Dataset split names must be nonempty strings")
            if isinstance(bounds, BridgeMemoryRecordRange):
                for name, values in (
                    ("conditions", bounds.conditions), ("query_variants", bounds.query_variants),
                ):
                    if values is not None and (
                        not isinstance(values, list) or not values
                        or any(not isinstance(value, str) or not value for value in values)
                        or len(values) != len(set(values))
                    ):
                        raise ValueError(f"{name} must be null or a nonempty list of unique strings")
        if not self.data.allow_train_val_overlap and self.data.train.split == self.data.val.split:
            train_end = self.data.train.end if self.data.train.end is not None else math.inf
            val_end = self.data.val.end if self.data.val.end is not None else math.inf
            if max(self.data.train.start, self.data.val.start) < min(train_end, val_end):
                raise ValueError("Training and validation record ranges must not overlap")


def load_config(path: str | Path) -> TrainingConfig:
    with Path(path).open() as source:
        return parse_config(yaml.safe_load(source))


def parse_config(sections: dict) -> TrainingConfig:
    if not isinstance(sections, dict):
        raise ValueError("Training YAML must contain a mapping")
    model_options = dict(sections.get("model", {}))
    architecture = model_options.pop("architecture", "ttcd")
    if architecture == "ttcd":
        model_type = TTCDModelConfig
        validation_type = TTCDValidationConfig
    elif architecture == "taal":
        model_type = TaalModelConfig
        validation_type = TaalValidationConfig
    else:
        raise ValueError("model.architecture must be ttcd or taal")
    section_types = {
        "optimizer": OptimizerConfig,
        "scheduler": SchedulerConfig,
        "training": LoopConfig, "wandb": WandbConfig,
        "checkpoints": CheckpointConfig,
        "validation": validation_type,
    }
    unknown = sections.keys() - (section_types.keys() | {"model", "data", "loss"})
    if unknown:
        raise ValueError(f"Unknown config sections: {sorted(unknown)}")
    data_options = dict(sections.get("data", {}))
    record_format = data_options.pop("record_format", "causal_lm")
    if record_format == "causal_lm":
        data_type = CausalLMDataConfig
        range_type = RecordRange
        loss_type = CausalLMLossConfig
    elif record_format == "bridge_memory":
        data_type = BridgeMemoryDataConfig
        range_type = BridgeMemoryRecordRange
        loss_type = BridgeMemoryLossConfig
    else:
        raise ValueError("data.record_format must be causal_lm or bridge_memory")
    for split in ("train", "val"):
        if split in data_options:
            data_options[split] = range_type(**data_options[split])

    values = {
        "model": model_type(**model_options),
        "data": data_type(**data_options),
        "loss": loss_type(**dict(sections.get("loss", {}))),
    }
    for name, section_type in section_types.items():
        options = dict(sections.get(name, {}))
        values[name] = section_type(**options)
    config = TrainingConfig(**values)
    config.validate()
    return config
