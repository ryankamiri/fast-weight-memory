"""Fork isolated equal-length memory-control trajectories from one shared prefill."""

from dataclasses import dataclass

from jaxtyping import Float, Int
import torch

from evaluation.shared.batched_generation import capture_equal_length_generation
from evaluation.taal.batched_trace import BatchedTaalTraceRecorder
from evaluation.taal.state_audit import map_neural_state, fork_session_state


@dataclass
class JoinedTrace:
    prefix: object
    suffix: object

    @property
    def writes(self):
        return self.prefix.writes + self.suffix.writes

    @property
    def reads(self):
        return self.prefix.reads + self.suffix.reads

    @property
    def internal_prefixes(self):
        return self.prefix.internal_prefixes + self.suffix.internal_prefixes


def fork_memory_control(state, donors=None):
    result = fork_session_state(state, state.memory_states)
    if donors is not None:
        B = next(iter(next(iter(state.memory_states.values())).weights.values())).shape[0]
        if sorted(donors) != list(range(B)):
            raise ValueError('Donors must permute the current batch')
        def select(value: Float[torch.Tensor, "B *axes"]) -> Float[torch.Tensor, "B *axes"]:
            return value[donors].clone()
        result.memory_states = {layer: map_neural_state(memory, select)
                                for layer, memory in state.memory_states.items()}
    return result


@torch.inference_mode()
def capture_controls(model, rows, max_new_tokens=16, execution_block_size=128):
    """Yield each complete traced condition, preserving recipient KV during swaps."""
    if len(rows) != 4 or len({r['group_id'] for r in rows}) != 1:
        raise ValueError('Expected one complete four-assignment family')
    if len({r['answer'] for r in rows}) != 4:
        raise ValueError('Donors must have different factual values')
    starts = {r['metadata']['query_start_token'] for r in rows}
    lengths = {len(r['prompt_input_ids']) for r in rows}
    if len(starts) != 1 or len(lengths) != 1:
        raise ValueError('Family must have matched query boundary and real length')
    start = starts.pop()
    if not 0 < start < lengths.pop():
        raise ValueError('Query boundary must split the prompt')
    device = next(model.parameters()).device
    prefixes: Int[torch.Tensor, "B S"] = torch.tensor(
        [r["prompt_input_ids"][:start] for r in rows], device=device
    )
    queries = [r['prompt_input_ids'][start:] for r in rows]
    with BatchedTaalTraceRecorder(model, list(range(model.config.num_hidden_layers)), 4) as trace:
        prefix = model.prefill(prefixes, execution_block_size=execution_block_size)
    for name, scale, donors in [('normal', 1.0, None), ('query_off', 0.0, None),
                                ('swapped', 1.0, [1, 2, 3, 0])]:
        state = fork_memory_control(prefix.state, donors)
        captured = capture_equal_length_generation(model, queries, max_new_tokens,
            execution_block_size=execution_block_size, memory_read_scale=scale, state=state)
        captured.recorders = [JoinedTrace(a,b) for a,b in zip(trace.lanes, captured.recorders, strict=True)]
        yield name, captured
    del prefix
    yield 'whole_off', capture_equal_length_generation(model,
        [r['prompt_input_ids'] for r in rows], max_new_tokens,
        execution_block_size=execution_block_size, memory_read_scale=0.0)
