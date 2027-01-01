"""Unmodified QA1-1K development evaluation with matched frozen-host baselines."""

import json
from pathlib import Path
import time
import modal
import torch
from transformers import AutoTokenizer
from architectures.taal.qwen.configuration import TaalQwen3Config
from evaluation.models import load_model
from evaluation.shared.backends import QwenBackend
from evaluation.shared.benchmarks import BabilongBenchmark
from evaluation.shared.runner import run
from evaluation.storage import atomic_json, file_sha256, read_results
from scripts.babilong_qa1_transfer_data import DESIGN, CUE_DESIGN, AnswerCueBenchmark
from scripts.cloud_training import CloudRun
from scripts.modal_batching_pilots import initial_checkpoint_source
from scripts.modal_training import (
    artifacts,
    executions,
    image,
    prepare_workspace,
    volumes,
)
from scripts.retrieval_parallel_audit import load_baseline
from training.checkpoint_storage import checkpoint_metadata
from utils.precision import precision_context

app = modal.App("taal-babilong-qa1-mixture-transfer", include_source=False)


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=2,
    memory=32768,
    volumes=volumes,
    timeout=900,
    retries=0,
    max_containers=3,
    single_use_containers=True,
)
def evaluate(
    request, checkpoint, metadata_sha256, dataset, manifest_sha256, mode, device="cuda"
):
    allocation = CloudRun(**request)
    if (
        allocation.hours != 0.25
        or allocation.attempts != 1
        or mode not in ("trained", "u_full", "u_sw128")
    ):
        raise ValueError("One bounded matched QA1 condition")
    if not executions.put(
        "qa1-mixture-transfer:" + allocation.name,
        modal.current_function_call_id(),
        skip_if_exists=True,
    ):
        raise ValueError("Already attempted")
    started = time.time()
    output = Path("output") / allocation.name
    summary = {"complete": False, "mode": mode, "training_updates": 0}
    try:
        prepare_workspace(allocation)
        source = initial_checkpoint_source(checkpoint, metadata_sha256, allocation.name)
        metadata = checkpoint_metadata(source)
        if any(
            metadata["progress"][k]
            for k in (
                "skipped_updates",
                "nan_losses",
                "nan_gradients",
                "infinite_losses",
                "infinite_gradients",
            )
        ):
            raise ValueError("Unhealthy source")
        data = Path(dataset)
        manifest = json.loads((data / "manifest.json").read_text())
        if (
            file_sha256(data / "manifest.json") != manifest_sha256
            or manifest["design_version"] not in (DESIGN, CUE_DESIGN)
            or file_sha256(data / "development.json") != manifest["development_sha256"]
        ):
            raise ValueError("Frozen QA1 panel changed")
        rows = json.loads((data / "development.json").read_text())
        if len(rows) != 32 or len({r["example_id"] for r in rows}) != 32:
            raise ValueError("Expected32 fixed development rows")
        if mode == "trained":
            config = TaalQwen3Config.from_pretrained(source, local_files_only=True)
            if (
                config.execution_precision != "fp32"
                or config.memory_chunk_size != 8
                or config.working_memory_size != 128
                or config.max_persistent_kv_tokens
            ):
                raise ValueError("Expected FP32 C8 KV128")
            model = (
                load_model(str(source), config, dtype=torch.float32).to(device).eval()
            )
            tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
            provenance = {
                "checkpoint": str(source),
                "tokenizer": str(source),
                "checkpoint_sha256": metadata["files"]["model.safetensors"],
                "precision": "fp32",
                "source_sha256": allocation.source_sha256,
            }
        else:
            model, tokenizer, provenance = load_baseline(
                mode,
                torch.device(device),
                output / mode,
                parity_row=rows[0],
                precision="fp32",
            )
        if (
            json.loads(tokenizer.backend_tokenizer.to_str())
            != manifest["tokenizer_backend"]
        ):
            raise ValueError("Tokenizer changed")
        benchmark = (
            AnswerCueBenchmark()
            if manifest["design_version"] == CUE_DESIGN
            else BabilongBenchmark("qa1")
        )
        examples = [benchmark.prepare(row, tokenizer) for row in rows]
        if (
            benchmark.prompt_version != manifest["official_prompt_version"]
            or benchmark.scorer_version != manifest["official_scorer_version"]
        ):
            raise ValueError("Official adapter changed")
        for row, example in zip(rows, examples):
            if (
                list(example.prompt.token_ids) != row["prompt_input_ids"]
                or len(row["prompt_input_ids"]) + 128 > 4096
            ):
                raise ValueError("Prompt differs or fullbaseline would evict")
        atomic_json(
            output / "request.json",
            {
                "request": request,
                "checkpoint": checkpoint,
                "metadata_sha256": metadata_sha256,
                "manifest_sha256": manifest_sha256,
                "mode": mode,
                "planned": 32,
                "original_rows_unmodified": True,
                "save_traces": True,
                "max_new_tokens": 128,
            },
        )
        artifacts.commit()
        dest = output / mode

        def progress():
            path = dest / "predictions.jsonl"
            count = len(read_results(path, "example_id")) if path.exists() else 0
            atomic_json(
                output / "progress.json",
                {"phase": "qa1-generation", "completed": count, "planned": 32},
            )
            artifacts.commit()
            return time.time() > started + 780

        backend = QwenBackend(
            model,
            tokenizer,
            provenance,
            {"max_new_tokens": 128, "do_sample": False, "execution_block_size": 128},
        )
        with precision_context(torch.device(device), "fp32"):
            scores = run(
                backend,
                benchmark,
                examples,
                dest,
                {"manifest_sha256": manifest_sha256, "split": "development"},
                seed=42,
                save_traces=True,
                generation_batch_size=4,
                should_stop=progress,
            )
        path = dest / "predictions.jsonl"
        predictions = read_results(path, "example_id") if path.exists() else {}
        strata = {}
        for row in rows:
            if row["example_id"] not in predictions:
                continue
            label = row["metadata"]["support_visibility"]
            part = strata.setdefault(
                label, {"count": 0, "official_correct": 0, "exact_correct": 0}
            )
            example = benchmark.prepare(row, tokenizer)
            metrics = benchmark.score(
                example, predictions[row["example_id"]]["hypothesis"]
            )
            part["count"] += 1
            part["official_correct"] += int(metrics["official_accuracy"])
            part["exact_correct"] += int(metrics["exact_match"])
        summary.update(
            completed=len(predictions),
            planned=32,
            scores=scores,
            visibility_strata=strata,
            source_preserved=checkpoint_metadata(source) == metadata,
        )
        summary["complete"] = (
            scores is not None
            and len(predictions) == 32
            and summary["source_preserved"]
        )
        return summary
    finally:
        summary["wall_seconds"] = time.time() - started
        atomic_json(output / "summary.json", summary)
        artifacts.commit()
