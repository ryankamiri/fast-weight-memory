"""Scoped evaluation policies and coherent, cloned partial-state interventions."""

from contextlib import contextmanager
from dataclasses import dataclass, replace
from itertools import product
from typing import Literal

import torch
from jaxtyping import Float, Float32

from architectures.taal.qwen.state import NeuralMemoryStates


StateSource = Literal["own", "donor"]


@dataclass(frozen=True)
class LayerStateSources:
    target_layer: int
    other_layers: StateSource
    target: StateSource


@dataclass(frozen=True)
class ReadCrossPolicy:
    layer: int
    weights: StateSource
    query: StateSource
    scope: Literal["whole_query", "prediction_token"]


@dataclass(frozen=True)
class ReadSnapshotPolicy:
    layer: int
    source: StateSource
    stage: Literal["label", "fact", "pre_query", "query"]
    query_index: int | None = None


@dataclass(frozen=True)
class WriterCrossPolicy:
    layer: int
    initial: StateSource
    inputs: StateSource


@dataclass(frozen=True)
class MemoryComponentSources:
    weights: StateSource = "own"
    momentum: StateSource = "own"
    convolution: StateSource = "own"


@dataclass(frozen=True)
class AuditCondition:
    name: str
    memory_source: str
    read_scale: float
    components: MemoryComponentSources | None = None
    snapshot_stage: str = "final"
    recipient_convolution: bool = False
    fresh_writes_enabled: bool = True
    momentum_enabled: bool = True
    forgetting_enabled: bool = True
    updates_enabled: bool = True
    read_layers: tuple[int, ...] | None = None
    replay_query_writes: bool = False
    layer_sources: LayerStateSources | None = None
    read_cross: ReadCrossPolicy | None = None
    read_snapshot: ReadSnapshotPolicy | None = None
    writer_cross: WriterCrossPolicy | None = None

    @property
    def uses_donor(self) -> bool:
        if self.read_snapshot is not None and self.read_snapshot.source == "donor":
            return True
        if self.writer_cross is not None and "donor" in (self.writer_cross.initial, self.writer_cross.inputs):
            return True
        if self.layer_sources is not None:
            return "donor" in (self.layer_sources.other_layers, self.layer_sources.target)
        if self.read_cross is not None and "donor" in (self.read_cross.weights, self.read_cross.query):
            return True
        return self.memory_source in ("swapped", "components")


AUDIT_CONDITIONS = (
    AuditCondition("correct_full", "correct", 1.0),
    AuditCondition("correct_half", "correct", 0.5),
    AuditCondition("reads_disabled", "correct", 0.0),
    AuditCondition("reset_initial", "reset", 1.0),
    AuditCondition("zeroed", "zeroed", 1.0),
    AuditCondition("swapped", "swapped", 1.0),
)


def audit_conditions(
    suite: str, *, layer_groups: dict[str, list[int]] | None = None,
    read_layers_off: list[int] | None = None, num_layers: int | None = None,
    target_layer: int | None = None,
    query_token_count: int | None = None,
) -> tuple[AuditCondition, ...]:
    if suite == "standard":
        return AUDIT_CONDITIONS
    if suite in ("layer_sources", "read_cross", "read_snapshots", "writer_cross"):
        if (type(num_layers) is not int or num_layers < 1
                or type(target_layer) is not int or target_layer != num_layers - 1):
            raise ValueError("Layer attribution requires the last checkpoint layer as target_layer")
        conditions = list(AUDIT_CONDITIONS)
        if suite == "read_snapshots":
            if type(query_token_count) is not int or query_token_count < 1:
                raise ValueError("Read snapshots require the selected query token count")
            snapshots = [(stage, None) for stage in ("label", "fact", "pre_query")]
            snapshots.extend(("query", index) for index in range(query_token_count))
            for background, source, (stage, index) in product(("own", "donor"), ("own", "donor"), snapshots):
                suffix = stage if index is None else f"query_{index:02d}"
                conditions.append(AuditCondition(
                    f"snapshot_context_{background}_weights_{source}_{suffix}",
                    "correct" if background == "own" else "swapped", 1.0,
                    replay_query_writes=True,
                    read_snapshot=ReadSnapshotPolicy(target_layer, source, stage, index),
                ))
        elif suite == "writer_cross":
            for background, initial, inputs in product(("own", "donor"), repeat=3):
                conditions.append(AuditCondition(
                    f"writer_context_{background}_initial_{initial}_inputs_{inputs}",
                    "correct" if background == "own" else "swapped", 1.0,
                    replay_query_writes=True,
                    writer_cross=WriterCrossPolicy(target_layer, initial, inputs),
                ))
        elif suite == "layer_sources":
            for other, target in product(("own", "donor"), repeat=2):
                conditions.append(AuditCondition(
                    f"layers_{other}_last_{target}",
                    "correct" if other == "own" else "swapped", 1.0,
                    replay_query_writes=True,
                    layer_sources=LayerStateSources(target_layer, other, target),
                ))
        else:
            for background, scope, weights, query in product(
                ("own", "donor"), ("whole_query", "prediction_token"),
                ("own", "donor"), ("own", "donor"),
            ):
                conditions.append(AuditCondition(
                    f"read_{scope}_context_{background}_weights_{weights}_query_{query}",
                    "correct" if background == "own" else "swapped", 1.0,
                    replay_query_writes=True,
                    read_cross=ReadCrossPolicy(target_layer, weights, query, scope),
                ))
        return tuple(conditions)
    if suite == "query_layer_reads":
        if type(num_layers) is not int or num_layers < 1:
            raise ValueError("query_layer_reads requires the checkpoint layer count")
        if (
            not isinstance(read_layers_off, list)
            or not read_layers_off
            or any(type(index) is not int or not 0 <= index < num_layers
                   for index in read_layers_off)
            or len(set(read_layers_off)) != len(read_layers_off)
        ):
            raise ValueError("query_read_layers_off must be a nonempty list of unique checkpoint layer indices")
        enabled_layers = tuple(index for index in range(num_layers)
                               if index not in read_layers_off)
        # Prefix reads are untouched. Native query writes evolve normally, then
        # replay under the mask so downstream write changes cannot confound it.
        return AUDIT_CONDITIONS + (
            AuditCondition("query_layers_off", "correct", 1.0,
                           read_layers=enabled_layers, replay_query_writes=True),
            AuditCondition("query_layers_off_swapped", "swapped", 1.0,
                           read_layers=enabled_layers, replay_query_writes=True),
        )
    if suite == "no_fresh_query":
        native = tuple(replace(condition, fresh_writes_enabled=False) for condition in AUDIT_CONDITIONS)
        return native + tuple(replace(condition, name=f"fresh_{condition.name}") for condition in (
            AUDIT_CONDITIONS[0], AUDIT_CONDITIONS[2], AUDIT_CONDITIONS[-1],
        ))
    baseline = (AUDIT_CONDITIONS[0], AUDIT_CONDITIONS[2])
    if suite == "layer_access":
        if not layer_groups or set(layer_groups) != {"lower", "middle", "upper"}:
            raise ValueError("layer_access requires lower/middle/upper layer groups")
        flattened = [index for group in layer_groups.values() for index in group]
        if (any(type(index) is not int or index < 0 for index in flattened)
                or len(set(flattened)) != len(flattened)
                or any(not group for group in layer_groups.values())):
            raise ValueError("Layer groups must be nonempty, disjoint integer lists")
        all_layers = tuple(sorted(flattened))
        masks = {"all": None, "none": ()}
        for name, group in layer_groups.items():
            masks[name] = tuple(sorted(group))
            masks[f"without_{name}"] = tuple(index for index in all_layers if index not in group)
        conditions = list(baseline) + [AUDIT_CONDITIONS[-1]]
        for stage in ("label", "fact", "final"):
            for mask, read_layers in masks.items():
                for source in ("correct", "swapped"):
                    conditions.append(AuditCondition(
                        f"{stage}_{mask}_{source}_fixed", source, 1.0,
                        snapshot_stage=stage, updates_enabled=False,
                        recipient_convolution=True, read_layers=read_layers,
                    ))
        return tuple(conditions)
    if suite == "encoding":
        conditions = list(baseline) + [AUDIT_CONDITIONS[-1]]
        conditions.append(AuditCondition("initial_fixed", "reset", 1.0, updates_enabled=False))
        for stage in ("label", "fact", "final"):
            for source in ("correct", "swapped"):
                conditions.append(AuditCondition(
                    f"{stage}_{source}_fixed", source, 1.0,
                    snapshot_stage=stage, updates_enabled=False, recipient_convolution=True,
                ))
        for source in ("correct", "swapped"):
            conditions.append(AuditCondition(
                f"fact_{source}_evolving", source, 1.0, snapshot_stage="fact",
                recipient_convolution=True,
            ))
        return tuple(conditions)
    if suite == "retention":
        conditions = list(baseline) + [AUDIT_CONDITIONS[-1]]
        for stage in ("fact", "middle", "final", "gap_frozen"):
            for source in ("correct", "swapped"):
                conditions.append(AuditCondition(
                    f"{stage}_{source}_fixed", source, 1.0,
                    snapshot_stage=stage, updates_enabled=False, recipient_convolution=True,
                ))
        for source in ("correct", "swapped"):
            conditions.append(AuditCondition(
                f"gap_frozen_{source}_evolving", source, 1.0,
                snapshot_stage="gap_frozen",
                recipient_convolution=True,
            ))
        return tuple(conditions)
    if suite == "query_transitions":
        conditions = list(baseline) + [AUDIT_CONDITIONS[-1]]
        # A 2^3 factorial separates fresh writes, carried momentum, forgetting,
        # and their interactions. It is distinct from freezing the entire state.
        for fresh, momentum, forgetting in product((True, False), repeat=3):
            if fresh and momentum and forgetting:
                continue
            disabled = [name for name, enabled in (
                ("fresh", fresh), ("momentum", momentum), ("forget", forgetting),
            ) if not enabled]
            policy = "no_" + "_".join(disabled)
            for source in ("correct", "swapped"):
                conditions.append(AuditCondition(
                    f"{policy}_{source}", source, 1.0,
                    fresh_writes_enabled=fresh, momentum_enabled=momentum,
                    forgetting_enabled=forgetting,
                ))
        for source in ("correct", "swapped"):
            conditions.append(AuditCondition(
                f"fixed_{source}", source, 1.0, updates_enabled=False,
            ))
        return tuple(conditions)
    if suite == "weights_vs_rest":
        return baseline + (
            AuditCondition(
                "weights_swapped", "components", 1.0,
                MemoryComponentSources(weights="donor"),
            ),
            AuditCondition(
                "remainder_swapped", "components", 1.0,
                MemoryComponentSources(momentum="donor", convolution="donor"),
            ),
            AUDIT_CONDITIONS[-1],
        )
    if suite == "factorial":
        conditions = list(baseline)
        names = ("weights", "momentum", "convolution")
        for sources in product(("own", "donor"), repeat=3):
            if sources == ("own", "own", "own"):
                continue
            if sources == ("donor", "donor", "donor"):
                conditions.append(AUDIT_CONDITIONS[-1])
                continue
            swapped_names = [
                name for name, source in zip(names, sources) if source == "donor"
            ]
            conditions.append(
                AuditCondition(
                    "_".join(swapped_names) + "_swapped", "components", 1.0,
                    MemoryComponentSources(*sources),
                )
            )
        return tuple(conditions)
    raise ValueError(f"Unknown audit_suite: {suite!r}")


def validate_component_boundary(states: NeuralMemoryStates) -> None:
    for layer, state in states.items():
        if (
            state.pending_count != 0
            or state.pending_gradient is not None
            or state.pending_input_sum is not None
        ):
            raise ValueError(f"Layer {layer}: component audit requires no pending writes")


def compose_memory_states(
    own: NeuralMemoryStates,
    donor: NeuralMemoryStates,
    sources: MemoryComponentSources,
) -> NeuralMemoryStates:
    """Choose each whole component at every layer; never alias either snapshot."""
    if set(own) != set(donor):
        raise ValueError("Own and donor memory layers must match")
    validate_component_boundary(own)
    validate_component_boundary(donor)
    for source in (sources.weights, sources.momentum, sources.convolution):
        if source not in ("own", "donor"):
            raise ValueError(f"Unknown component source: {source!r}")
    bank = {"own": own, "donor": donor}
    mixed = {}
    for layer, own_state in own.items():
        donor_state = donor[layer]
        for name in ("weights", "momentum"):
            left, right = getattr(own_state, name), getattr(donor_state, name)
            if set(left) != set(right) or any(
                left[key].shape != right[key].shape or left[key].dtype != right[key].dtype
                for key in left
            ):
                raise ValueError(f"Layer {layer}: incompatible {name}")
        histories = ("query_conv_history", "key_conv_history", "value_conv_history")
        for name in histories:
            left, right = getattr(own_state, name), getattr(donor_state, name)
            if (left is None) != (right is None) or (
                left is not None and (left.shape != right.shape or left.dtype != right.dtype)
            ):
                raise ValueError(f"Layer {layer}: incompatible {name}")
        conv_state = bank[sources.convolution][layer]
        history_values = {}
        for name in histories:
            history = getattr(conv_state, name)
            history_values[name] = None if history is None else history.detach().clone()
        mixed[layer] = replace(
            own_state,
            weights={
                name: value.detach().clone()
                for name, value in bank[sources.weights][layer].weights.items()
            },
            momentum={
                name: value.detach().clone()
                for name, value in bank[sources.momentum][layer].momentum.items()
            },
            **history_values,
        )
    return mixed


@contextmanager
def memory_execution_controls(
    model, *, persistent_writes_enabled: bool = True, updates_enabled: bool = True,
    momentum_enabled: bool = True, forgetting_enabled: bool = True,
    read_layers: tuple[int, ...] | None = None,
):
    """Restore runtime controls even on errors; never mutate checkpoint parameters."""
    if model.training:
        raise ValueError("Memory execution controls require model.eval()")
    if any(type(value) is not bool for value in (
        persistent_writes_enabled, updates_enabled, momentum_enabled, forgetting_enabled,
    )):
        raise ValueError("Memory execution controls must be boolean")
    layers = [layer.taal for layer in model.model.layers]
    if read_layers is not None and (
        any(type(index) is not int or not 0 <= index < len(layers) for index in read_layers)
        or len(set(read_layers)) != len(read_layers)
    ):
        raise ValueError("read_layers must contain unique, valid layer indices")
    if (not updates_enabled or not momentum_enabled or not forgetting_enabled) and any(
        layer.neural_memory.config.chunk_size != 1 for layer in layers
    ):
        raise ValueError("Transition controls require memory_chunk_size=1")
    previous = [
        (layer.persistent_writes_enabled, layer.neural_memory.updates_enabled,
         layer.neural_memory.momentum_enabled, layer.neural_memory.forgetting_enabled,
         layer.reads_enabled)
        for layer in layers
    ]
    try:
        for index, layer in enumerate(layers):
            layer.persistent_writes_enabled = persistent_writes_enabled
            layer.neural_memory.updates_enabled = updates_enabled
            layer.neural_memory.momentum_enabled = momentum_enabled
            layer.neural_memory.forgetting_enabled = forgetting_enabled
            layer.reads_enabled = read_layers is None or index in read_layers
        yield
    finally:
        for layer, (persistent, updates, momentum, forgetting, reads) in zip(layers, previous):
            layer.persistent_writes_enabled = persistent
            layer.neural_memory.updates_enabled = updates
            layer.neural_memory.momentum_enabled = momentum
            layer.neural_memory.forgetting_enabled = forgetting
            layer.reads_enabled = reads


def donor_label_scores(logits: Float[torch.Tensor, "vocab_size"], target: int, donor_target: int) -> dict:
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("Non-finite query logits in memory attribution audit")
    log_probabilities: Float32[torch.Tensor, "vocab_size"] = logits.float().log_softmax(dim=0)
    return {
        "donor_target_token_id": donor_target,
        "donor_target_log_probability": float(log_probabilities[donor_target].item()),
        "own_minus_donor_label_log_probability": float(
            (log_probabilities[target] - log_probabilities[donor_target]).item()
        ),
        "donor_target_vocabulary_top_1": int(logits.argmax().item()) == donor_target,
    }
