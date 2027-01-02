"""Opt-in equal-length TaaL greedy batches; existing serial backends are unchanged."""

from contextlib import nullcontext
from dataclasses import dataclass
from time import perf_counter

from jaxtyping import Bool, Float, Int
import torch

from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from evaluation.taal.batched_trace import BatchedTaalTraceRecorder, LaneTrace


@dataclass
class BatchedGenerationCapture:
    token_ids: list[list[int]]
    stop_reasons: list[str]
    recorders: list[LaneTrace]
    seconds: float
    peak_allocated_bytes: int | None


@torch.inference_mode()
def capture_equal_length_generation(
    model, prompts: list[list[int]], max_new_tokens: int = 32,
    eos_token_id: int | list[int] | None = None, execution_block_size: int | None = None,
    memory_read_scale: float = 1.0, trace_memory: bool = True,
    state=None,
) -> BatchedGenerationCapture:
    """Equal-length sessions, optionally continuing an isolated prefix state.

    Finished slots remain in compute, but their later state and events are discarded.
    Runtime is for the entire batch, not a per-example latency measurement.
    """
    if not isinstance(model, TaalQwen3ForCausalLM) or model.training:
        raise ValueError("Equal-length generation requires an eval-mode TaaL Qwen model")
    if not prompts or not prompts[0] or any(len(row) != len(prompts[0]) for row in prompts):
        raise ValueError("Provide nonempty, equal-length real prompts; padding is unsupported")
    if any(type(token) is not int or token < 0 for row in prompts for token in row):
        raise ValueError("Prompt tokens must be nonnegative integers")
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be a positive integer")
    if not isinstance(memory_read_scale, (int, float)) or not 0 <= memory_read_scale <= 1:
        raise ValueError("memory_read_scale must be within [0, 1]")
    eos = model.config.eos_token_id if eos_token_id is None else eos_token_id
    eos = [] if eos is None else ([eos] if type(eos) is int else eos)
    if not isinstance(eos, list) or any(type(token) is not int or token < 0 for token in eos):
        raise ValueError("EOS must be a nonnegative token ID or list")
    device = next(model.parameters()).device
    ids: Int[torch.Tensor, "B S"] = torch.tensor(prompts, dtype=torch.long, device=device)
    B = len(prompts)
    offset = 0 if state is None else state.tokens_seen
    recorder = BatchedTaalTraceRecorder(model, list(range(model.config.num_hidden_layers)), B,
                                       position_offset=offset) if trace_memory else None
    generated = [[] for _ in prompts]
    reasons = ["max_new_tokens"] * B
    active = [True] * B
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    with recorder if recorder is not None else nullcontext():
        output = model.prefill(ids, execution_block_size=execution_block_size, memory_read_scale=memory_read_scale,
                               state=state, prepend_memory_tokens=state is None)
        for _ in range(max_new_tokens):
            logits: Float[torch.Tensor, "B vocab_size"] = output.logits[:, -1]
            active_mask: Bool[torch.Tensor, "B"] = torch.tensor(active, dtype=torch.bool, device=device)
            if not bool(torch.isfinite(logits[active_mask]).all()):
                raise ValueError("Cannot generate from non-finite active-session logits")
            tokens: Int[torch.Tensor, "B 1"] = logits.argmax(-1, keepdim=True)
            # Completed lanes are never read again. Their independent state is discarded.
            chosen = tokens[:, 0].tolist()
            for lane, enabled in enumerate(active):
                if enabled:
                    generated[lane].append(chosen[lane])
            output = model(tokens, state=output.state, use_cache=True, logits_to_keep=1,
                           memory_read_scale=memory_read_scale, prepend_memory_tokens=False)
            for lane, enabled in enumerate(active):
                if enabled and chosen[lane] in eos:
                    reasons[lane] = "eos"
                    active[lane] = False
                    if recorder is not None:
                        recorder.finish_lane(lane)
            if not any(active):
                break
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = perf_counter() - started
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    return BatchedGenerationCapture(generated, reasons, [] if recorder is None else recorder.lanes, seconds, peak)
