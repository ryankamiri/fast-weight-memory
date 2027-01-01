"""Bounded read-only post-eviction fresh-write diagnostic; no memory equation changes."""

from contextlib import contextmanager
import gzip
import json
import math
from pathlib import Path
import time
import modal
import torch
from transformers import AutoTokenizer
from architectures.taal.qwen.configuration import TaalQwen3Config
from evaluation.models import load_model
from evaluation.shared.backends import QwenBackend
from evaluation.shared.contracts import Artifact
from evaluation.shared.benchmarks import RulerBenchmark
from evaluation.shared.runner import run
from evaluation.storage import atomic_json, file_sha256, read_results
from scripts.cloud_training import CloudRun
from scripts.modal_batching_pilots import initial_checkpoint_source, TimedAudit
from scripts.modal_training import (
    artifacts,
    cache,
    executions,
    image,
    prepare_workspace,
    volumes,
)
from training.checkpoint_storage import checkpoint_metadata
from utils.precision import precision_context

app = modal.App("taal-ruler-post-eviction-filler-mask", include_source=False)


def intervals_for(rows, tokenizer, config):
    if (
        config.memory_chunk_size != 8
        or config.working_memory_size != 128
        or config.num_persistent_tokens % 8
        or (config.execution_precision != "fp32")
        or (config.max_persistent_kv_tokens != 0)
    ):
        raise ValueError("Requires FP32 C8 KV128 and chunk-aligned persistent inputs")
    result = {}
    for row in rows:
        ids = tokenizer.encode(row["prompt"], add_special_tokens=False)
        if ids != row["prompt_input_ids"]:
            raise ValueError("Prompt token mismatch")
        marker = "What is the special magic number"
        if row["prompt"].count(marker) != 1:
            raise ValueError("Ambiguous query boundary")
        query = len(
            tokenizer.encode(
                row["prompt"][: row["prompt"].index(marker)], add_special_tokens=False
            )
        )
        end = row["metadata"]["fact_token_spans"][0][1]
        start = math.ceil((end + 128) / 8) * 8
        stop = query // 8 * 8
        if start >= stop:
            start = stop
        result[row["example_id"]] = {
            "start": start,
            "stop": stop,
            "query_start": query,
            "value_end": end,
            "masked_tokens": stop - start,
            "prompt_tokens": len(ids),
        }
    return result


@contextmanager
def fresh_filler_mask(model, intervals):
    """Pass only a write-loss mask; momentum, forgetting, reads and KV stay enabled."""
    counts = [0] * len(intervals)

    def apply(module, args, kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        state = kwargs.get("state", args[1] if len(args) > 1 else None)
        offset = 0 if state is None else state.tokens_seen
        if len(ids) != len(intervals):
            raise ValueError("Mask lane count changed")
        mask = kwargs.get("write_mask")
        mask = torch.ones_like(ids, dtype=torch.bool) if mask is None else mask.clone()
        positions = torch.arange(offset, offset + ids.shape[1], device=ids.device)
        for lane, interval in enumerate(intervals):
            selected = (positions >= interval["start"]) & (positions < interval["stop"])
            mask[lane] &= ~selected
            counts[lane] += int(selected.sum())
        kwargs["write_mask"] = mask
        return (args, kwargs)

    handle = model.model.register_forward_pre_hook(apply, with_kwargs=True)
    try:
        yield counts
    finally:
        handle.remove()


class MaskedBackend(QwenBackend):
    def __init__(
        self, model, tokenizer, provenance, generation, intervals, memory_read_scale=1.0
    ):
        super().__init__(
            model,
            tokenizer,
            provenance,
            generation,
            memory_read_scale=memory_read_scale,
        )
        self.intervals = intervals
        self.mask_receipts = []

    def _save_capture(self, example_id, prompt, output, save_traces, captured):
        prediction = super()._save_capture(
            example_id, prompt, output, save_traces, captured
        )
        if save_traces:
            interval = self.intervals[example_id]
            for i, artifact in enumerate(prediction.artifacts):
                if artifact.kind != "memory_trace":
                    continue
                path = output / artifact.path
                trace = json.loads(gzip.decompress(path.read_bytes()))
                counts = {}
                for event in trace["writes"]:
                    position = event["position"]
                    if position is None:
                        continue
                    masked = interval["start"] <= position < interval["stop"]
                    if event["write_enabled"] == masked:
                        raise ValueError(
                            "Exported write mask differs from requested interval"
                        )
                    if masked:
                        if (
                            not event["updates_enabled"]
                            or event["write_strength"] != 0
                            or event["proposed_write_norm"] != 0
                        ):
                            raise ValueError(
                                "Mask changed update policy or retained fresh gradient"
                            )
                        counts[event["layer"]] = counts.get(event["layer"], 0) + 1
                if any(
                    (
                        counts.get(layer, 0) != interval["masked_tokens"]
                        for layer in range(self.model.config.num_hidden_layers)
                    )
                ):
                    raise ValueError("Trace mask coverage differs across layers")
                trace["metadata"]["fresh_filler_write_mask"] = {
                    **interval,
                    "actual_masked_tokens_per_layer": counts,
                    "policy": "Fresh gradients only; momentum/forgetting continue; query and decode writes normal",
                }
                path.write_bytes(
                    gzip.compress(json.dumps(trace, allow_nan=False).encode(), mtime=0)
                )
                prediction.artifacts[i] = Artifact.from_path(
                    path, output, "memory_trace"
                )
        return prediction

    def generate(self, example_id, prompt, output, seed, save_traces):
        interval = self.intervals[example_id]
        with fresh_filler_mask(self.model, [interval]) as counts:
            result = super().generate(example_id, prompt, output, seed, save_traces)
        if counts != [interval["masked_tokens"]]:
            raise ValueError("Incomplete or repeated mask window")
        self.mask_receipts.append({"id": example_id, "masked_tokens": counts[0]})
        return result

    def generate_batch(self, requests, output, seed, save_traces):
        if len(requests) < 2:
            return [self.generate(i, p, output, seed, save_traces) for i, p in requests]
        intervals = [self.intervals[i] for i, p in requests]
        with fresh_filler_mask(self.model, intervals) as counts:
            result = super().generate_batch(requests, output, seed, save_traces)
        if counts != [x["masked_tokens"] for x in intervals]:
            raise ValueError("Incomplete or repeated batched mask window")
        self.mask_receipts.extend(
            (
                {"id": i, "masked_tokens": c}
                for (i, p), c in zip(requests, counts, strict=True)
            )
        )
        return result


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=2,
    memory=32768,
    volumes=volumes,
    timeout=900,
    retries=0,
    max_containers=1,
    single_use_containers=True,
)
def evaluate(
    request, checkpoint, metadata_sha256, dataset, manifest_sha256, device="cuda"
):
    allocation = CloudRun(**request)
    if allocation.hours != 0.25 or allocation.attempts != 1:
        raise ValueError("One15-minute attempt only")
    if not executions.put(
        "ruler-filler-mask:" + allocation.name,
        modal.current_function_call_id(),
        skip_if_exists=True,
    ):
        raise ValueError("Already attempted")
    start = time.time()
    output = Path("output") / allocation.name
    summary = {
        "complete": False,
        "training_updates": 0,
        "reservation_usd": 1,
        "conditions": {},
    }
    try:
        prepare_workspace(allocation)
        source = initial_checkpoint_source(checkpoint, metadata_sha256, allocation.name)
        metadata = checkpoint_metadata(source)
        if metadata["progress"]["step"] != 128 or any(
            (
                metadata["progress"][k]
                for k in (
                    "skipped_updates",
                    "nan_losses",
                    "nan_gradients",
                    "infinite_losses",
                    "infinite_gradients",
                )
            )
        ):
            raise ValueError("Expected healthy step128")
        data = Path(dataset)
        manifest = json.loads((data / "manifest.json").read_text())
        if (
            file_sha256(data / "manifest.json") != manifest_sha256
            or manifest["design_version"] != "ruler-native-limited-inventory-v1"
        ):
            raise ValueError("Wrong numeric inventory manifest")
        if file_sha256(data / "cohorts.json") != manifest["cohorts_sha256"]:
            raise ValueError("Cohorts changed")
        state = torch.load(
            source / "trainer_state.pt", map_location="cpu", weights_only=False
        )
        if state["data"]["identity"]["manifest_sha256"] != manifest_sha256:
            raise ValueError("Checkpoint trained on different inventory")
        del state
        rows = json.loads((data / "cohorts.json").read_text())["known32"]
        if len(rows) != 32 or len({r["example_id"] for r in rows}) != 32:
            raise ValueError("Expected32 unique known rows")
        tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
        config = TaalQwen3Config.from_pretrained(source, local_files_only=True)
        reference_root = Path("output") / source.parent.name / "audit-step128"
        references = {}
        for label in ("trained", "reads-off"):
            reference = reference_root / label / "known32"
            saved = json.loads((reference / "manifest.json").read_text())
            if (
                saved["backend"]["checkpoint_sha256"]
                != metadata["files"]["model.safetensors"]
            ):
                raise ValueError("Reference checkpoint weights differ")
            examples_saved = {
                e["example_id"]: e
                for e in json.loads((reference / "examples.json").read_text())
            }
            references[label] = read_results(
                reference / "predictions.jsonl", "example_id"
            )
            if set(references[label]) != {r["example_id"] for r in rows}:
                raise ValueError("Incomplete ordinary reference")
            for row in rows:
                if examples_saved[row["example_id"]]["prompt"]["token_ids"] != row[
                    "prompt_input_ids"
                ] or examples_saved[row["example_id"]]["references"] != [row["answer"]]:
                    raise ValueError("Ordinary reference prompts or targets differ")
        intervals = intervals_for(rows, tokenizer, config)
        if sum((x["masked_tokens"] == 0 for x in intervals.values())) != 4:
            raise ValueError("Expected28 interventions and4 no-op controls")
        model = load_model(str(source), config, dtype=torch.float32).to(device).eval()
        benchmark = RulerBenchmark("niah_single_1")
        examples = [benchmark.prepare(r, tokenizer) for r in rows]
        provenance = {
            "checkpoint": str(source),
            "tokenizer": str(source),
            "checkpoint_sha256": metadata["files"]["model.safetensors"],
            "source_sha256": allocation.source_sha256,
            "precision": "fp32",
            "intervention": "fresh filler writes masked after eviction, normal query updates",
        }
        atomic_json(
            output / "request.json",
            {
                "run": request,
                "checkpoint": str(source),
                "metadata_sha256": metadata_sha256,
                "dataset_manifest_sha256": manifest_sha256,
                "intervals": intervals,
                "planned_generations": 64,
                "save_traces": True,
                "max_new_tokens": 128,
                "hard_seconds": 900,
                "reservation_usd": 1,
                "semantics": "Fresh gradient only; forgetting and momentum continue. Normal writes while fact visible and during query/decode. No memory freeze.",
                "hypothesis": "Post-eviction fresh filler updates may interfere with accessible association; rescue is not guaranteed and null result does not localize failure.",
            },
        )
        stop = TimedAudit(start + 840)
        for mode, scale in [("masked-on", 1.0), ("masked-reads-off", 0.0)]:
            if stop.stopped():
                break
            backend = MaskedBackend(
                model,
                tokenizer,
                provenance,
                {
                    "max_new_tokens": 128,
                    "do_sample": False,
                    "execution_block_size": 128,
                },
                intervals,
                scale,
            )
            destination = output / mode / "known32"
            with precision_context(torch.device(device), "fp32"):
                scores = run(
                    backend,
                    benchmark,
                    examples,
                    destination,
                    {
                        "split": "known32",
                        "intervention": "post-eviction fresh filler mask",
                    },
                    seed=42,
                    save_traces=True,
                    should_stop=stop.stopped,
                    generation_batch_size=4,
                )
            predictions = read_results(destination / "predictions.jsonl", "example_id")
            atomic_json(destination / "mask-receipts.json", backend.mask_receipts)
            reference = references["trained" if scale else "reads-off"]
            checked = [
                key
                for key in predictions
                if not intervals[key]["masked_tokens"] or not scale
            ]
            disagreements = [
                key
                for key in checked
                if predictions[key]["generated_token_ids"]
                != reference[key]["generated_token_ids"]
            ]
            if disagreements:
                raise ValueError(
                    "No-op or reads-off outputs differ from exact ordinary reference: "
                    + str(disagreements)
                )
            summary["conditions"][mode] = {
                "reference_exact_agreements": len(checked),
                "reference_disagreements": disagreements,
                "complete": scores is not None,
                "completed": len(predictions),
                "planned": 32,
                "scores": scores,
            }
            artifacts.commit()
        summary["source_preserved"] = (
            checkpoint_metadata(source) == metadata
            and file_sha256(source / "training_metadata.json") == metadata_sha256
        )
        summary["complete"] = (
            len(summary["conditions"]) == 2
            and all(
                (
                    x["complete"] and x["completed"] == 32
                    for x in summary["conditions"].values()
                )
            )
            and summary["source_preserved"]
        )
        return summary
    finally:
        summary["wall_seconds"] = time.time() - start
        atomic_json(output / "summary.json", summary)
        artifacts.commit()
        cache.commit()
