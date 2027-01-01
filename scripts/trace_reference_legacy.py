"""Frozen original trace recorder for the bounded efficiency comparison only.

Archived before deferred materialization; never imported by production evaluation.
"""
from contextlib import AbstractContextManager
import torch
from jaxtyping import Bool, Float
from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from architectures.titans.state import NeuralMemoryState
from evaluation.taal.trace_contract import InternalPrefix, ReadEvent, WriteEvent

def _parameter_norm(parameters: dict[str, Float[torch.Tensor, "*param"]]) -> Float[torch.Tensor, ""]:
    return torch.stack([value.float().square().sum() for value in parameters.values()]).sum().sqrt()

def _difference_norm(
    left: dict[str, Float[torch.Tensor, "*param"]], right: dict[str, Float[torch.Tensor, "*param"]]
) -> Float[torch.Tensor, ""]:
    return torch.stack([
        (left[name].float() - right[name].float()).square().sum()
        for name in left
    ]).sum().sqrt()

class _LayerRecorder:
    def __init__(self, layer: int, offset: int, chunk_size: int):
        self.layer = layer
        self.offset = offset
        self.chunk_size = chunk_size
        self.cursor = 0
        self.segment_index = -1
        self.writes: list[WriteEvent] = []
        self.reads: list[ReadEvent] = []
        self.prefixes: list[InternalPrefix] = []
        self._active = False
        self._prefix_start: dict[str, Float[torch.Tensor, "*param"]] | None = None
        self._pending_writes: list[Float[torch.Tensor, "7"]] = []
        self._pending_boundaries: list[bool] = []
        self._updates_enabled = True
        self._pending_prefix_change: Float[torch.Tensor, ""] | None = None

    def begin_call(self, *, text_length: int, persistent_count: int) -> None:
        if text_length < 1 or persistent_count < 0:
            raise ValueError("Invalid TaaL trace call lengths")
        if self._active:
            raise RuntimeError("A previous TaaL trace call was not completed")
        if persistent_count:
            self.segment_index += 1
        elif self.segment_index < 0:
            self.segment_index = 0
        self._active = True
        self._text_length = text_length
        self._persistent_count = persistent_count
        self._write_index = 0
        self._pending_writes = []
        self._pending_boundaries = []
        self._pending_prefix_change = None

    def record_write(
        self,
        before: NeuralMemoryState,
        token_gradients: dict[str, Float[torch.Tensor, "1 C *param"]],
        after: NeuralMemoryState,
        write_mask: Bool[torch.Tensor, "1 C"],
        write_strength: Float[torch.Tensor, "1 C"],
        *,
        updates_enabled: bool = True,
    ) -> None:
        if not self._active:
            raise RuntimeError("TaaL write arrived outside a trace call")
        self._updates_enabled = updates_enabled
        B, C = write_mask.shape
        if B != 1:
            raise ValueError("TaaL trace export currently requires one session per batch")
        if self._write_index + C > self._persistent_count + self._text_length:
            raise RuntimeError("More writes than memory input tokens")
        old: dict[str, Float[torch.Tensor, "*param"]] = {
            name: value[0].detach() for name, value in before.weights.items()
        }
        new: dict[str, Float[torch.Tensor, "*param"]] = {
            name: value[0].detach() for name, value in after.weights.items()
        }
        committed = after.pending_count == 0
        for token_index in range(C):
            index = self._write_index
            internal = index < self._persistent_count
            boundary = updates_enabled and committed and token_index == C - 1
            grad: dict[str, Float[torch.Tensor, "*param"]] = {
                name: value[0, token_index].detach()
                for name, value in token_gradients.items()
            }
            if internal and index == 0:
                self._prefix_start = {name: value.clone() for name, value in old.items()}
            with torch.no_grad():
                proposed: Float[torch.Tensor, ""] = _parameter_norm(grad)
                previous: Float[torch.Tensor, ""] = _parameter_norm(old)
                net: Float[torch.Tensor, ""] = (
                    _difference_norm(new, old) if boundary else proposed.new_zeros(())
                )
                if self.chunk_size == 1:
                    other: Float[torch.Tensor, ""] = torch.stack([
                        (new[name].float() - old[name].float() + grad[name].float())
                        .square().sum()
                        for name in old
                    ]).sum().sqrt()
                    dot: Float[torch.Tensor, ""] = torch.stack([
                        (-grad[name].float() * (new[name].float() - old[name].float())).sum()
                        for name in old
                    ]).sum()
                else:
                    # For a multi-token update, comparing one token's proposed
                    # gradient to the entire chunk's net movement is invalid.
                    other = proposed.new_full((), float("nan"))
                    dot = proposed.new_full((), float("nan"))
                # Transfer scalars together after the forward call, not once
                # per token, to avoid forcing repeated GPU synchronization.
                self._pending_writes.append(torch.stack((
                    proposed,
                    previous,
                    net,
                    other,
                    dot,
                    write_strength[0, token_index].detach().float(),
                    write_mask[0, token_index].detach().float(),
                )))
            self._pending_boundaries.append(boundary)
            if internal and index + 1 == self._persistent_count:
                assert self._prefix_start is not None
                end_weights: dict[str, Float[torch.Tensor, "*param"]] = new if boundary else old
                self._pending_prefix_change = _difference_norm(
                    end_weights, self._prefix_start
                )
                self._prefix_start = None
            self._write_index += 1

    def record_reads(
        self,
        incoming: Float[torch.Tensor, "1 S D_model"],
        injection: Float[torch.Tensor, "1 S D_model"],
        read_scale: float,
        residual_gate: Float[torch.Tensor, ""],
    ) -> None:
        if not self._active or self._write_index != self._persistent_count + self._text_length:
            raise RuntimeError("TaaL read/write trace lengths disagree")
        with torch.no_grad():
            write_metrics = torch.stack(self._pending_writes).cpu().tolist()
            incoming_norms: Float[torch.Tensor, "S"] = incoming[0].detach().float().norm(dim=-1)
            injected_norms: Float[torch.Tensor, "S"] = injection[0].detach().float().norm(dim=-1)
            magnitudes = torch.stack((incoming_norms, injected_norms), dim=-1).cpu().tolist()
        for index, metrics in enumerate(write_metrics):
            proposed, previous, net, other, dot, strength, mask = metrics
            internal = index < self._persistent_count
            alignment = (
                dot / (proposed * net)
                if self.chunk_size == 1 and proposed > 0 and net > 0
                else None
            )
            self.writes.append(WriteEvent(
                layer=self.layer,
                position=(
                    None if internal
                    else self.offset + self.cursor + index - self._persistent_count
                ),
                segment_index=self.segment_index,
                internal_index=index if internal else None,
                write_enabled=bool(mask),
                write_strength=strength,
                proposed_write_norm=proposed,
                previous_weight_norm=previous,
                net_weight_change_norm=net,
                other_movement_norm=other if self.chunk_size == 1 else None,
                write_to_net_alignment=alignment,
                chunk_size=self.chunk_size,
                chunk_boundary=self._pending_boundaries[index],
                updates_enabled=self._updates_enabled,
            ))
        if self._persistent_count:
            assert self._pending_prefix_change is not None
            self.prefixes.append(InternalPrefix(
                layer=self.layer,
                segment_index=self.segment_index,
                before_position=self.offset + self.cursor,
                count=self._persistent_count,
                net_weight_change_norm=float(self._pending_prefix_change.cpu().item()),
            ))
        gate = float(residual_gate.detach().float().cpu().item())
        for index, (incoming_norm, injected_norm) in enumerate(magnitudes):
            self.reads.append(ReadEvent(
                layer=self.layer,
                position=self.offset + self.cursor + index,
                segment_index=self.segment_index,
                enabled=read_scale != 0,
                read_scale=float(read_scale),
                residual_gate=gate,
                incoming_norm=incoming_norm,
                injected_norm=injected_norm,
                relative_injection=(
                    injected_norm / incoming_norm if incoming_norm > 0 else None
                ),
                state_timing=(
                    "post-write"
                    if self._pending_boundaries[self._persistent_count + index]
                    else "pre-write"
                ),
            ))
        self.cursor += self._text_length
        self._pending_writes = []
        self._pending_boundaries = []
        self._pending_prefix_change = None
        self._active = False

class TaalTraceRecorder(AbstractContextManager):
    """Attach only during one eval-mode, batch-one prompt/continuation."""

    def __init__(
        self,
        model: TaalQwen3ForCausalLM,
        layers: list[int],
        token_count: int,
        position_offset: int = 0,
    ):
        if model.training:
            raise ValueError("TaaL trace export requires model.eval()")
        if not layers or len(layers) != len(set(layers)):
            raise ValueError("Select one or more distinct TaaL layers")
        if token_count < 1 or position_offset < 0:
            raise ValueError("Trace token count must be positive and offset nonnegative")
        decoder_layers = model.model.layers
        if any(layer < 0 or layer >= len(decoder_layers) for layer in layers):
            raise ValueError("Trace layer index is out of range")
        self.model = model
        self.token_count = token_count
        self.recorders = {
            layer: _LayerRecorder(
                layer,
                position_offset,
                decoder_layers[layer].taal.neural_memory.config.chunk_size,
            )
            for layer in sorted(layers)
        }
        self._attached = False

    def __enter__(self):
        for layer in self.recorders:
            taal = self.model.model.layers[layer].taal
            if taal.trace_observer is not None or taal.neural_memory.trace_observer is not None:
                raise RuntimeError("A TaaL trace observer is already attached")
        for layer, recorder in self.recorders.items():
            taal = self.model.model.layers[layer].taal
            taal.trace_observer = recorder
            taal.neural_memory.trace_observer = recorder.record_write
        self._attached = True
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self._attached:
            for layer in self.recorders:
                taal = self.model.model.layers[layer].taal
                taal.trace_observer = None
                taal.neural_memory.trace_observer = None
            self._attached = False
        if exc_type is None:
            for recorder in self.recorders.values():
                if recorder._active or recorder.cursor != self.token_count:
                    raise RuntimeError("TaaL trace did not cover the declared token count")
        return False

    @property
    def writes(self) -> list[WriteEvent]:
        return [event for recorder in self.recorders.values() for event in recorder.writes]

    @property
    def reads(self) -> list[ReadEvent]:
        return [event for recorder in self.recorders.values() for event in recorder.reads]

    @property
    def internal_prefixes(self) -> list[InternalPrefix]:
        return [prefix for recorder in self.recorders.values() for prefix in recorder.prefixes]
