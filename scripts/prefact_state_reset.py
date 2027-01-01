"""Scoped complete-memory reset at a committed chunk boundary, retaining Qwen KV."""

from contextlib import contextmanager
from dataclasses import fields

import torch

from evaluation.taal.state_audit import fork_session_state


def replace_memory(model, state, reset, clear_kv=False):
    if any(s.pending_count != 0 for s in state.memory_states.values()):
        raise ValueError("Reset must occur at a complete memory chunk boundary")
    if any(
        s.pending_gradient is not None or s.pending_input_sum is not None
        for s in state.memory_states.values()
    ):
        raise ValueError("Complete boundary unexpectedly carries pending writes")
    batch = next(iter(next(iter(state.memory_states.values())).weights.values())).shape[
        0
    ]
    memory = model.model.initial_memory_states(batch) if reset else state.memory_states
    fork = fork_session_state(state, memory)
    if fork.tokens_seen != state.tokens_seen:
        raise ValueError("Token position changed")
    for old, new in zip(state.past_key_values.layers, fork.past_key_values.layers):
        for field in ("keys", "values", "positions", "is_persistent"):
            a, b = getattr(old, field), getattr(new, field)
            if (a is None) != (b is None) or (a is not None and not torch.equal(a, b)):
                raise ValueError("Qwen KV changed during memory replacement")
    if reset:
        for memory in fork.memory_states.values():
            if (
                any(torch.count_nonzero(v) for v in memory.momentum.values())
                or any(
                    getattr(memory, k) is not None
                    for k in (
                        "pending_gradient",
                        "pending_input_sum",
                        "query_conv_history",
                        "key_conv_history",
                        "value_conv_history",
                    )
                )
                or memory.pending_count
            ):
                raise ValueError("Incomplete episodic-state reset")
    if not reset:
        for index, memory in state.memory_states.items():
            for field in fields(memory):
                original = getattr(memory, field.name)
                copied = getattr(fork.memory_states[index], field.name)
                pairs = (
                    zip(original.values(), copied.values())
                    if isinstance(original, dict)
                    else [(original, copied)]
                )
                for before, after in pairs:
                    equal = (
                        torch.equal(before, after)
                        if isinstance(before, torch.Tensor)
                        else before == after
                    )
                    if not equal:
                        raise ValueError("KV-only intervention changed episodic memory")
    if clear_kv:
        for layer in fork.past_key_values.layers:
            layer.reset()
            layer.cumulative_length = fork.tokens_seen
            if layer.get_seq_length() != fork.tokens_seen or any(
                getattr(layer, field) is not None
                for field in ("keys", "values", "positions", "is_persistent")
            ):
                raise ValueError("KV clear changed position or retained storage")
        fork.past_key_values.persistent_positions = None
    return fork


@contextmanager
def prefact_intervention(model, boundary, reset, events, clear_kv=False):
    original = model.prefill

    def prefill(
        input_ids,
        execution_block_size=None,
        state=None,
        write_mask=None,
        persistent_mask=None,
        memory_read_scale=1.0,
        prepend_memory_tokens=True,
    ):
        if state is not None or not 0 < boundary < input_ids.shape[1]:
            raise ValueError("Prefact intervention requires a fresh full prompt")
        first = original(
            input_ids[:, :boundary],
            execution_block_size=execution_block_size,
            write_mask=None if write_mask is None else write_mask[:, :boundary],
            persistent_mask=None
            if persistent_mask is None
            else persistent_mask[:boundary],
            memory_read_scale=memory_read_scale,
            prepend_memory_tokens=prepend_memory_tokens,
        )
        if first.state.tokens_seen != boundary:
            raise ValueError("Unexpected boundary token count")
        fork = replace_memory(model, first.state, reset, clear_kv)
        events.append(
            {
                "boundary": boundary,
                "reset": reset,
                "memory_preserved": not reset,
                "batch_size": input_ids.shape[0],
                "layers": len(fork.memory_states),
                "pending_counts": [
                    s.pending_count for s in fork.memory_states.values()
                ],
                "qwen_kv_preserved": not clear_kv,
                "qwen_kv_cleared": clear_kv,
                "tokens_seen": fork.tokens_seen,
                "kv_cumulative_lengths": [
                    layer.get_seq_length() for layer in fork.past_key_values.layers
                ],
                "persistent_tokens_reinserted": False,
            }
        )
        return original(
            input_ids[:, boundary:],
            execution_block_size=execution_block_size,
            state=fork,
            write_mask=None if write_mask is None else write_mask[:, boundary:],
            persistent_mask=None
            if persistent_mask is None
            else persistent_mask[boundary:],
            memory_read_scale=memory_read_scale,
            prepend_memory_tokens=False,
        )

    model.prefill = prefill
    try:
        yield
    finally:
        model.prefill = original
