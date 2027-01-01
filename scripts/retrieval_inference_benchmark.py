"""Synchronized B1 inference timings and unique live-state storage accounting."""

import dataclasses
import subprocess
import threading
import time

import torch

from architectures.taal.qwen.configuration import TaalQwen3Config


def tensor_storage(value):
    tensors, seen = [], set()

    def visit(item):
        if id(item) in seen:
            return
        seen.add(id(item))
        if isinstance(item, torch.Tensor):
            tensors.append(item)
        elif isinstance(item, dict):
            for child in item.values():
                visit(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                visit(child)
        elif dataclasses.is_dataclass(item):
            for field in dataclasses.fields(item):
                visit(getattr(item, field.name))
        elif hasattr(item, "__dict__"):
            for child in vars(item).values():
                visit(child)

    visit(value)
    storage = {}
    for tensor in tensors:
        raw = tensor.untyped_storage()
        storage[(str(tensor.device), raw.data_ptr())] = raw.nbytes()
    return {
        "tensor_count": len(tensors),
        "logical_bytes": sum(t.numel() * t.element_size() for t in tensors),
        "unique_storage_bytes": sum(storage.values()),
        "unique_storages": len(storage),
    }


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class UtilizationSampler:
    """Device-wide nvidia-smi samples; not kernel occupancy or process attribution."""

    def __init__(self):
        self.samples = []
        self.errors = []
        self.phase = "startup"
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.collect, daemon=True)

    def collect(self):
        while not self.stop_event.is_set():
            phase = self.phase
            try:
                result = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=uuid,name,utilization.gpu,utilization.memory,memory.used,power.draw",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=2,
                    check=True,
                )
                self.samples.append(
                    {
                        "monotonic_seconds": time.perf_counter(),
                        "phase": phase,
                        "device_csv": result.stdout.strip(),
                    }
                )
            except (OSError, subprocess.SubprocessError) as error:
                self.errors.append(type(error).__name__ + ": " + str(error))
                return
            self.stop_event.wait(1)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=3)


@torch.inference_mode()
def measure(model, prompt_ids, forced_ids, repeats=3):
    if model.training:
        raise ValueError("Inference benchmark requires model.eval()")
    device = next(model.parameters()).device
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    forced = torch.tensor([forced_ids], dtype=torch.long, device=device)
    is_taal = (
        isinstance(model.config, TaalQwen3Config)
        and model.config.adapter_type == "memory"
    )
    decode_kwargs = {"prepend_memory_tokens": False} if is_taal else {}
    results = []
    # Exactly one unrecorded full warmup followed by matched measured repetitions.
    for repetition in range(-1, repeats):
        synchronize(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            idle_allocated = torch.cuda.memory_allocated(device)
        else:
            idle_allocated = None
        start = time.perf_counter()
        output = model.prefill(ids, execution_block_size=128)
        synchronize(device)
        prefill = time.perf_counter() - start
        if output.state.tokens_seen != len(prompt_ids):
            raise ValueError("Prefill did not start with fresh state")
        first_token = int(output.logits[:, -1].argmax(-1).item())
        synchronize(device)
        ttft = time.perf_counter() - start
        finite = bool(torch.isfinite(output.logits).all().item())
        prefill_state = {
            "total": tensor_storage(output.state),
            "kv": tensor_storage(output.state.past_key_values),
            "memory": tensor_storage(getattr(output.state, "memory_states", {})),
        }
        synchronize(device)
        decode_start = time.perf_counter()
        for index in range(forced.shape[1]):
            output = model(
                forced[:, index : index + 1],
                state=output.state,
                use_cache=True,
                logits_to_keep=1,
                **decode_kwargs,
            )
        synchronize(device)
        decode = time.perf_counter() - decode_start
        if output.state.tokens_seen != len(prompt_ids) + len(forced_ids):
            raise ValueError("Fixed decode token count differs")
        finite = finite and bool(torch.isfinite(output.logits).all().item())
        if not finite:
            raise FloatingPointError("Nonfinite benchmark logits")
        measured = {
            "repetition": repetition,
            "prefill_seconds": prefill,
            "ttft_seconds": ttft,
            "forced_decode_seconds": decode,
            "forced_decode_tokens": len(forced_ids),
            "forced_decode_tokens_per_second": len(forced_ids) / decode,
            "state_tokens_seen_after_decode": output.state.tokens_seen,
            "prefill_tokens": len(prompt_ids),
            "prefill_tokens_per_second": len(prompt_ids) / prefill,
            "first_predicted_token_id": first_token,
            "finite_endpoint_logits": finite,
            "state_after_prefill": prefill_state,
            "state_after_decode": tensor_storage(output.state),
            "idle_allocated_bytes": idle_allocated,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device)
            if device.type == "cuda"
            else None,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)
            if device.type == "cuda"
            else None,
        }
        if repetition >= 0:
            results.append(measured)
        del output
    return results
