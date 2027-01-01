import gzip
import hashlib
import json
import os
import tempfile
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path

import torch
from jaxtyping import Bool, Float

from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from architectures.taal.qwen.state import TaalModelState
from architectures.titans.state import NeuralMemoryState
from evaluation.storage import atomic_json
from evaluation.taal.trace_contract import (
    SCHEMA_VERSION,
    InternalPrefix,
    ReadEvent,
    TraceComparison,
    TraceEpisode,
    TraceToken,
    WriteEvent,
)


def _parameter_norm(parameters: dict[str, Float[torch.Tensor, "*param"]]) -> Float[torch.Tensor, ""]:
    return torch.stack([value.float().square().sum() for value in parameters.values()]).sum().sqrt()


def _difference_norm(
    left: dict[str, Float[torch.Tensor, "*param"]], right: dict[str, Float[torch.Tensor, "*param"]]
) -> Float[torch.Tensor, ""]:
    return torch.stack([
        (left[name].float() - right[name].float()).square().sum()
        for name in left
    ]).sum().sqrt()


@dataclass(frozen=True)
class _TraceBlock:
    recorder: "_LayerRecorder"
    values: Float[torch.Tensor, "N_metrics"]
    cursor: int
    segment_index: int
    persistent_count: int
    text_length: int
    boundaries: tuple[bool, ...]
    updates_enabled: bool
    read_scale: float


class _TraceBuffer:
    """Bound device storage to scalar summaries, never hidden states or weights."""

    def __init__(self, deferred: bool, max_scalars: int, max_blocks: int):
        self.deferred = deferred
        self.max_scalars = max_scalars
        self.max_blocks = max_blocks
        self.blocks: list[_TraceBlock] = []
        self.scalar_count = 0
        self.peak_scalars = 0
        self.peak_blocks = 0
        self.flush_count = 0

    def append(self, block: _TraceBlock):
        size = block.values.numel()
        # Flush before exceeding the budget. An individually oversized call is
        # materialized immediately; extra device storage is bounded by the
        # configured budget plus one completed layer-call's scalar summary.
        if self.blocks and (self.scalar_count + size > self.max_scalars
                            or len(self.blocks) >= self.max_blocks
                            or self.blocks[0].values.device != block.values.device):
            self.flush()
        self.blocks.append(block)
        self.scalar_count += size
        self.peak_scalars = max(self.peak_scalars, self.scalar_count)
        self.peak_blocks = max(self.peak_blocks, len(self.blocks))
        if not self.deferred or self.scalar_count >= self.max_scalars:
            self.flush()

    def flush(self):
        if not self.blocks:
            return
        # A single host readback covers many layers/decode calls. Concatenation
        # only copies detached scalar summaries; no model graph survives here.
        values = torch.cat([block.values for block in self.blocks]).cpu().tolist()
        offset = 0
        for block in self.blocks:
            end = offset + block.values.numel()
            block.recorder.materialize(block, values[offset:end])
            offset = end
        self.blocks.clear()
        self.scalar_count = 0
        self.flush_count += 1


class _LayerRecorder:
    def __init__(self, layer: int, offset: int, chunk_size: int, buffer: _TraceBuffer):
        self.layer = layer
        self.offset = offset
        self.chunk_size = chunk_size
        self.cursor = 0
        self.segment_index = -1
        self._buffer = buffer
        self._writes: list[WriteEvent] = []
        self._reads: list[ReadEvent] = []
        self._prefixes: list[InternalPrefix] = []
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
            write_metrics: Float[torch.Tensor, "N_memory 7"] = torch.stack(self._pending_writes)
            incoming_norms: Float[torch.Tensor, "S"] = incoming[0].detach().float().norm(dim=-1)
            injected_norms: Float[torch.Tensor, "S"] = injection[0].detach().float().norm(dim=-1)
            magnitudes: Float[torch.Tensor, "S 2"] = torch.stack((incoming_norms, injected_norms), dim=-1)
            parts: list[Float[torch.Tensor, "N_part"]] = [write_metrics.reshape(-1), magnitudes.reshape(-1),
                     residual_gate.detach().float().reshape(1)]
            if self._persistent_count:
                assert self._pending_prefix_change is not None
                parts.append(self._pending_prefix_change.detach().reshape(1))
            # cat owns its storage: later mutations of gate/input tensors cannot
            # change already observed statistics, even before the host flush.
            values: Float[torch.Tensor, "N_metrics"] = torch.cat(parts).detach()
        block = _TraceBlock(self, values, self.cursor, self.segment_index,
                            self._persistent_count, self._text_length,
                            tuple(self._pending_boundaries), self._updates_enabled, float(read_scale))
        self._buffer.append(block)
        self.cursor += self._text_length
        self._pending_writes = []
        self._pending_boundaries = []
        self._pending_prefix_change = None
        self._active = False

    def materialize(self, block: _TraceBlock, values: list[float]):
        write_count = block.persistent_count + block.text_length
        read_start = write_count * 7
        gate = values[read_start + block.text_length * 2]
        for index in range(write_count):
            proposed, previous, net, other, dot, strength, mask = values[index * 7:(index + 1) * 7]
            internal = index < block.persistent_count
            alignment = (
                dot / (proposed * net)
                if self.chunk_size == 1 and proposed > 0 and net > 0
                else None
            )
            self._writes.append(WriteEvent(
                layer=self.layer,
                position=(None if internal else self.offset + block.cursor + index - block.persistent_count),
                segment_index=block.segment_index,
                internal_index=index if internal else None,
                write_enabled=bool(mask),
                write_strength=strength,
                proposed_write_norm=proposed,
                previous_weight_norm=previous,
                net_weight_change_norm=net,
                other_movement_norm=other if self.chunk_size == 1 else None,
                write_to_net_alignment=alignment,
                chunk_size=self.chunk_size,
                chunk_boundary=block.boundaries[index],
                updates_enabled=block.updates_enabled,
            ))
        if block.persistent_count:
            self._prefixes.append(InternalPrefix(
                layer=self.layer,
                segment_index=block.segment_index,
                before_position=self.offset + block.cursor,
                count=block.persistent_count,
                net_weight_change_norm=values[-1],
            ))
        for index in range(block.text_length):
            incoming_norm, injected_norm = values[read_start + index * 2:read_start + (index + 1) * 2]
            self._reads.append(ReadEvent(
                layer=self.layer,
                position=self.offset + block.cursor + index,
                segment_index=block.segment_index,
                enabled=block.read_scale != 0,
                read_scale=block.read_scale,
                residual_gate=gate,
                incoming_norm=incoming_norm,
                injected_norm=injected_norm,
                relative_injection=(injected_norm / incoming_norm if incoming_norm > 0 else None),
                state_timing=("post-write" if block.boundaries[block.persistent_count + index] else "pre-write"),
            ))

    @property
    def writes(self):
        self._buffer.flush()
        return self._writes

    @property
    def reads(self):
        self._buffer.flush()
        return self._reads

    @property
    def prefixes(self):
        self._buffer.flush()
        return self._prefixes


class TaalTraceRecorder(AbstractContextManager):
    """Attach only during one eval-mode, batch-one prompt/continuation."""

    def __init__(
        self,
        model: TaalQwen3ForCausalLM,
        layers: list[int],
        token_count: int,
        position_offset: int = 0,
        defer_materialization: bool = True,
        max_pending_scalars: int = 262144,
        max_pending_blocks: int = 1024,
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
        if type(defer_materialization) is not bool:
            raise ValueError("defer_materialization must be boolean")
        if any(type(value) is not int or value < 1 for value in (max_pending_scalars, max_pending_blocks)):
            raise ValueError("Trace scalar and block budgets must be positive integers")
        self._buffer = _TraceBuffer(defer_materialization, max_pending_scalars, max_pending_blocks)
        self.model = model
        self.token_count = token_count
        self.recorders = {
            layer: _LayerRecorder(
                layer,
                position_offset,
                decoder_layers[layer].taal.neural_memory.config.chunk_size,
                self._buffer,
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
    def buffer_stats(self):
        return {
            "pending_scalars": self._buffer.scalar_count,
            "pending_blocks": len(self._buffer.blocks),
            "peak_pending_scalars": self._buffer.peak_scalars,
            "peak_pending_blocks": self._buffer.peak_blocks,
            "materialization_flushes": self._buffer.flush_count,
            "scalar_bytes": 4,
        }

    @property
    def writes(self) -> list[WriteEvent]:
        return [event for recorder in self.recorders.values() for event in recorder.writes]

    @property
    def reads(self) -> list[ReadEvent]:
        return [event for recorder in self.recorders.values() for event in recorder.reads]

    @property
    def internal_prefixes(self) -> list[InternalPrefix]:
        return [prefix for recorder in self.recorders.values() for prefix in recorder.prefixes]


def make_trace_tokens(token_ids: list[int], tokenizer, *, offset: int = 0, phase: str = "prompt") -> list[TraceToken]:
    if phase not in ("prompt", "generated"):
        raise ValueError("Token phase must be prompt or generated")
    return [
        TraceToken(
            position=offset + index,
            token_id=int(token_id),
            text=tokenizer.decode(
                [int(token_id)],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            ),
            phase=phase,
        )
        for index, token_id in enumerate(token_ids)
    ]


@dataclass(frozen=True)
class TracedPrediction:
    token: TraceToken
    writes: list[WriteEvent]
    reads: list[ReadEvent]
    internal_prefixes: list[InternalPrefix]


@torch.inference_mode()
def trace_greedy_prediction(
    model: TaalQwen3ForCausalLM,
    tokenizer,
    *,
    token_id: int,
    position: int,
    state: TaalModelState,
    layers: list[int],
    memory_read_scale: float,
    fresh_writes_enabled: bool = True,
) -> TracedPrediction:
    """Feed back the already-scored greedy token and trace its later update/read.

    The caller's prompt logits chose this token. These events happen afterward
    and therefore cannot be credited with choosing the token itself.
    """
    token = make_trace_tokens(
        [token_id], tokenizer, offset=position, phase="generated"
    )[0]
    recorder = TaalTraceRecorder(model, layers, 1, position_offset=position)
    with recorder:
        model(
            torch.tensor([[token_id]], dtype=torch.long, device=model.device),
            write_mask=(
                None if fresh_writes_enabled else torch.zeros(
                    (1, 1), dtype=torch.bool, device=model.device,
                )
            ),
            state=state,
            use_cache=True,
            logits_to_keep=1,
            memory_read_scale=memory_read_scale,
            prepend_memory_tokens=False,
        )
    return TracedPrediction(
        token=token,
        writes=recorder.writes,
        reads=recorder.reads,
        internal_prefixes=recorder.internal_prefixes,
    )


def validate_generation_trace(root: Path, manifest: dict, example_id: str, prediction: dict, expected_path: Path | None = None):
    """Check the native trace index and generated answer before accepting resume."""
    relative = manifest["episodes"].get(f"{example_id}/native")
    if relative is None:
        raise ValueError(f"Saved prediction {example_id} has no trace; use a new output directory")

    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Saved prediction {example_id} has no trace at a valid indexed path")

    if expected_path is not None and path != expected_path.resolve():
        raise ValueError(f"TaaL trace index disagrees for {example_id}")

    with gzip.open(path, "rt") as stream:
        episode = json.load(stream)
    if episode["example_id"] != example_id or episode["outcome"]["hypothesis"] != prediction["hypothesis"]:
        raise ValueError(f"Saved prediction and trace disagree for {example_id}")


class TaalTraceExporter:
    def __init__(self, root: Path, *, run_metadata: dict):
        self.root = root
        self.manifest_path = root / "manifest.json"
        if self.manifest_path.exists():
            self.manifest = json.loads(self.manifest_path.read_text())
            if self.manifest["schema"] != SCHEMA_VERSION or self.manifest["run_metadata"] != run_metadata:
                raise ValueError("Trace manifest differs from this run; use a new trace directory")
            self.manifest.setdefault("comparisons", {})
        else:
            self.manifest = {
                "schema": SCHEMA_VERSION,
                "run_metadata": run_metadata,
                "episodes": {},
                "comparisons": {},
            }
            atomic_json(self.manifest_path, self.manifest)

    def export(self, episode: TraceEpisode) -> Path:
        payload = episode.to_dict()
        key = f"{episode.example_id}/{episode.condition_id}"
        digest = hashlib.sha256(key.encode()).hexdigest()[:24]
        relative = Path("episodes") / f"{digest}.json.gz"
        path = self.root / relative
        existing = self.manifest["episodes"].get(key)
        if existing is not None and existing != str(relative):
            raise ValueError(f"Trace index disagrees for {key}")
        self._write_gzip(path, payload)
        self.manifest["episodes"][key] = str(relative)
        atomic_json(self.manifest_path, self.manifest)
        return path

    def export_generation(
        self,
        example_id: str,
        prompt_ids: list[int],
        generated_ids: list[int],
        tokenizer,
        recorder: TaalTraceRecorder,
        outcome: dict,
        metadata: dict,
    ) -> Path:
        """Assemble prompt and generated-token events with one causal ordering."""
        tokens = make_trace_tokens(prompt_ids, tokenizer)
        generated_tokens = make_trace_tokens(
            generated_ids, tokenizer, offset=len(prompt_ids), phase="generated",
        )
        tokens.extend(generated_tokens)
        episode = TraceEpisode(
            run_id=self.root.parent.name,
            example_id=example_id,
            condition_id="native",
            checkpoint=self.manifest["run_metadata"]["checkpoint"],
            tokenizer_id=self.manifest["run_metadata"]["tokenizer"],
            tokens=tokens,
            writes=recorder.writes,
            reads=recorder.reads,
            internal_prefixes=recorder.internal_prefixes,
            outcome=outcome,
            metadata=metadata,
        )
        return self.export(episode)

    def export_comparison(self, comparison: TraceComparison) -> Path:
        if comparison.schema != SCHEMA_VERSION:
            raise ValueError(f"Unsupported comparison schema: {comparison.schema}")
        if comparison.difference_log_probability != (
            comparison.baseline_log_probability - comparison.variant_log_probability
        ):
            raise ValueError("Comparison log-probability difference is inconsistent")
        key = (
            f"{comparison.example_id}/{comparison.baseline_condition}/"
            f"{comparison.variant_condition}"
        )
        digest = hashlib.sha256(key.encode()).hexdigest()[:24]
        relative = Path("comparisons") / f"{digest}.json.gz"
        existing = self.manifest["comparisons"].get(key)
        if existing is not None and existing != str(relative):
            raise ValueError(f"Comparison index disagrees for {key}")
        path = self.root / relative
        self._write_gzip(path, comparison.__dict__)
        self.manifest["comparisons"][key] = str(relative)
        atomic_json(self.manifest_path, self.manifest)
        return path

    @staticmethod
    def _write_gzip(path: Path, payload: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary_file:
            temporary = Path(temporary_file.name)
        try:
            with temporary.open("wb") as raw_file:
                with gzip.open(raw_file, mode="wt", encoding="utf-8") as file:
                    json.dump(
                        payload,
                        file,
                        ensure_ascii=False,
                        allow_nan=False,
                        separators=(",", ":"),
                    )
                    file.write("\n")
                raw_file.flush()
                os.fsync(raw_file.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
