"""Per-session traces for equal-length batched prefill and decoding."""
from jaxtyping import Bool, Float
from contextlib import AbstractContextManager

import torch

from architectures.titans.state import NeuralMemoryState
from evaluation.taal.trace_export import _LayerRecorder, _TraceBuffer


class LaneTrace:
    def __init__(self, recorders):
        self.recorders = recorders

    @property
    def token_count(self):
        counts = {recorder.cursor for recorder in self.recorders.values()}
        if len(counts) != 1:
            raise RuntimeError('Trace layers have not completed the same tokens')
        return next(iter(counts))

    @property
    def writes(self):
        return [event for recorder in self.recorders.values() for event in recorder.writes]

    @property
    def reads(self):
        return [event for recorder in self.recorders.values() for event in recorder.reads]

    @property
    def internal_prefixes(self):
        return [event for recorder in self.recorders.values() for event in recorder.prefixes]


def _observed_lane_state(state, lane):
    # The B1 observer consumes only weights and chunk-commit status. Do not copy
    # momentum/history or retain any complete batched state in the recorder.
    return NeuralMemoryState(weights={name: tensor[lane:lane + 1] for name, tensor in state.weights.items()},
                             momentum={}, pending_count=state.pending_count)


class _LayerMultiplexer:
    def __init__(self, recorders, active):
        self.recorders = recorders
        self.active = active

    def begin_call(self, text_length, persistent_count):
        for enabled, recorder in zip(self.active, self.recorders, strict=True):
            if enabled:
                recorder.begin_call(text_length=text_length, persistent_count=persistent_count)

    def record_write(
        self,
        before,
        token_gradients: dict[str, Float[torch.Tensor, "B C *param"]],
        after,
        write_mask: Bool[torch.Tensor, "B C"],
        write_strength: Float[torch.Tensor, "B C"],
        updates_enabled=True,
    ):
        if write_mask.shape[0] != len(self.recorders):
            raise ValueError('Trace B differs from the model batch')
        for lane, recorder in enumerate(self.recorders):
            if self.active[lane]:
                recorder.record_write(
                    _observed_lane_state(before, lane),
                    {name: tensor[lane:lane + 1] for name, tensor in token_gradients.items()},
                    _observed_lane_state(after, lane), write_mask[lane:lane + 1],
                    write_strength[lane:lane + 1], updates_enabled=updates_enabled)

    def record_reads(
        self,
        incoming: Float[torch.Tensor, "B S D_model"],
        injection: Float[torch.Tensor, "B S D_model"],
        read_scale,
        residual_gate: Float[torch.Tensor, ""],
    ):
        if incoming.shape[0] != len(self.recorders):
            raise ValueError('Trace B differs from the model batch')
        for lane, recorder in enumerate(self.recorders):
            if self.active[lane]:
                recorder.record_reads(incoming[lane:lane + 1], injection[lane:lane + 1],
                                      read_scale, residual_gate)


class BatchedTaalTraceRecorder(AbstractContextManager):
    def __init__(self, model, layers, B, position_offset=0, max_pending_scalars=262144,
                 max_pending_blocks=1024):
        if model.training:
            raise ValueError('Batched traces require model.eval()')
        if type(B) is not int or B < 1 or position_offset < 0:
            raise ValueError('Trace B must be positive and offset nonnegative')
        if not layers or len(layers) != len(set(layers)):
            raise ValueError('Select distinct trace layers')
        if any(layer < 0 or layer >= len(model.model.layers) for layer in layers):
            raise ValueError('Trace layer index out of range')
        if any(type(value) is not int or value < 1 for value in (max_pending_scalars, max_pending_blocks)):
            raise ValueError('Trace budgets must be positive integers')
        self.model = model
        self.active = [True] * B
        self.buffer = _TraceBuffer(True, max_pending_scalars, max_pending_blocks)
        self.lanes = [LaneTrace({layer: _LayerRecorder(layer, position_offset,
                      model.model.layers[layer].taal.neural_memory.config.chunk_size, self.buffer)
                      for layer in sorted(layers)}) for _ in range(B)]
        self.observers = {layer: _LayerMultiplexer([lane.recorders[layer] for lane in self.lanes], self.active)
                          for layer in sorted(layers)}
        self._attached = False

    def __enter__(self):
        for layer in self.observers:
            taal = self.model.model.layers[layer].taal
            if taal.trace_observer is not None or taal.neural_memory.trace_observer is not None:
                raise RuntimeError('A trace observer is already attached')
        for layer, observer in self.observers.items():
            taal = self.model.model.layers[layer].taal
            taal.trace_observer = observer
            taal.neural_memory.trace_observer = observer.record_write
        self._attached = True
        return self

    def finish_lane(self, lane):
        if type(lane) is not int or not 0 <= lane < len(self.lanes):
            raise ValueError('Invalid trace lane')
        # Call only after feeding back EOS through every decoder layer.
        if any(recorder._active for trace in self.lanes for recorder in trace.recorders.values()):
            raise RuntimeError('Cannot finish a lane during a model call')
        self.lanes[lane].token_count
        self.active[lane] = False

    def __exit__(self, exc_type, exc_value, traceback):
        if self._attached:
            for layer in self.observers:
                taal = self.model.model.layers[layer].taal
                taal.trace_observer = None
                taal.neural_memory.trace_observer = None
            self._attached = False
        if exc_type is None:
            for trace in self.lanes:
                if any(recorder._active for recorder in trace.recorders.values()):
                    raise RuntimeError('Batched trace has an incomplete model call')
                trace.token_count
        return False
