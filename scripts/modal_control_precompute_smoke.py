"""Opt-in C1 control projection parity and timing; immutable learned parent."""

import json
from pathlib import Path
import time

import modal
import torch
from transformers import AutoTokenizer

from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from evaluation.storage import atomic_json, file_sha256
from scripts.cloud_training import CloudRun
from scripts.modal_batching_pilots import initial_checkpoint_source
from scripts.modal_batching_smoke import measure_update, memory_fraction, set_checkpointing, TOLERANCE
from scripts.modal_memory_benchmark import compare_updates
from scripts.modal_qwen_compile_benchmark import restore_trainable, snapshot_trainable
from scripts.modal_qwen_sequence_benchmark import update_error_summary
from scripts.modal_retrieval_efficiency import efficiency_recipe, efficiency_rows
from scripts.modal_training import artifacts, cache, executions, image, prepare_workspace, volumes
from training.checkpoint_storage import checkpoint_metadata
from training.optimization import build_optimizer
from training.train import configure_trainable_parameters
from utils.seed import seed_everything

HARD_SECONDS = 480
app = modal.App("taal-c1-control-precompute-smoke", include_source=False)


def run_comparison(model, rows, config, pad_token_id, output, deadline, persist=lambda: None):
    if config.data.batch_size != 16 or config.model.memory_chunk_size != 1:
        raise ValueError("This bounded comparison requires B16/C1")
    selected = efficiency_rows(rows, 16)
    initial = snapshot_trainable(model)
    memories = [layer.taal.neural_memory for layer in model.model.layers]
    flags = [memory.precompute_controls for memory in memories]
    summary = {"complete": False, "status": "running", "measurements": [], "tolerance": TOLERANCE,
               "scope": "Same learned weights, same B16 mixed batch, fresh Adam for every update. One warmup and one timed update per mode; no convergence claim."}
    captured = {}
    output.mkdir(parents=True, exist_ok=True)

    def save():
        atomic_json(output / "summary.json", summary)
        persist()

    try:
        set_checkpointing(model, True)
        for enabled in (False, True):
            for memory in memories:
                memory.precompute_controls = enabled
            for warmup in (True, False):
                if time.monotonic() >= deadline:
                    raise TimeoutError("Insufficient allocation time to start another update")
                restore_trainable(model, initial)
                seed_everything(42)
                optimizer = build_optimizer(model, config)
                summary["active_case"] = {"precompute_controls": enabled, "warmup": warmup}
                save()
                measurement = measure_update(model, selected, config, pad_token_id, optimizer, capture=not warmup)
                tensors = measurement.pop("tensors")
                if not warmup:
                    captured[enabled] = tensors
                summary["measurements"].append({"precompute_controls": enabled, "warmup": warmup, **measurement})
                del optimizer
                save()
        comparison = compare_updates(captured[False], captured[True], **TOLERANCE)
        comparison["whole_trainable_update"] = update_error_summary(captured[False], captured[True])
        summary["comparison"] = comparison
        timed = [row for row in summary["measurements"] if not row["warmup"]]
        summary["training_speedup"] = timed[0]["timing"]["training_seconds"] / timed[1]["timing"]["training_seconds"]
        summary.update(complete=True, status="complete", parity_passed=comparison["passed"])
    except TimeoutError as error:
        summary.update(status="deadline", error=str(error))
    except Exception as error:
        summary.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        restore_trainable(model, initial)
        model.zero_grad(set_to_none=True)
        for memory, enabled in zip(memories, flags):
            memory.precompute_controls = enabled
        save()
    return summary


@app.function(image=image, gpu="A100-40GB", cpu=2, memory=32768, volumes=volumes,
              timeout=HARD_SECONDS, retries=0, single_use_containers=True, max_containers=1)
def probe(request, checkpoint, metadata_sha256):
    started = time.monotonic()
    run = CloudRun(**request)
    if not executions.put(f"control-precompute:{run.name}", {"call_id": modal.current_function_call_id()}, skip_if_exists=True):
        raise ValueError("Already attempted; no duplicate spending")
    prepare_workspace(run)
    output = Path("output") / run.name
    output.mkdir(parents=True, exist_ok=True)
    try:
        parent = initial_checkpoint_source(checkpoint, metadata_sha256, run.name)
        config = efficiency_recipe(checkpoint_metadata(parent), parent, 16, 1, output)
        model, loading = TaalQwen3ForCausalLM.from_pretrained(parent, dtype=torch.float32,
            attn_implementation="sdpa", local_files_only=True, output_loading_info=True)
        if model.config.memory_chunk_size != 1 or any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError("Need complete learned C1 checkpoint")
        device = torch.device("cuda", 0)
        torch.cuda.set_per_process_memory_fraction(memory_fraction(torch.cuda.get_device_properties(device).total_memory), device)
        model.to(device).train()
        configure_trainable_parameters(model, config.training.trainable_parameters)
        tokenizer = AutoTokenizer.from_pretrained(parent, local_files_only=True)
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        rows = [json.loads(line) for line in Path("data/varied_retrieval/train.jsonl").read_text().splitlines()]
        atomic_json(output / "request.json", {"run": request, "checkpoint": str(parent), "metadata_sha256": metadata_sha256,
            "recipe": config.to_dict(), "hard_seconds": HARD_SECONDS, "gpu": torch.cuda.get_device_name(device),
            "torch": torch.__version__, "source_scope": "Opt-in candidate only; scientific parent and default behavior unchanged."})
        artifacts.commit()
        result = run_comparison(model, rows, config, pad, output, started + HARD_SECONDS - 100, artifacts.commit)
        result["parent_metadata_unchanged"] = file_sha256(parent / "training_metadata.json") == metadata_sha256
        result["function_elapsed_seconds"] = time.monotonic() - started
        atomic_json(output / "summary.json", result)
        return result
    except Exception as error:
        atomic_json(output / "failure.json", {"error": f"{type(error).__name__}: {error}", "elapsed_seconds": time.monotonic() - started})
        raise
    finally:
        artifacts.commit()
        cache.commit()
