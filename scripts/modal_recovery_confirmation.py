"""One frozen-checkpoint confirmation; no training or adaptive panel selection."""

import gc
import json
from pathlib import Path
import time
import modal
import torch
from transformers import AutoTokenizer
from architectures.taal.qwen.configuration import TaalQwen3Config
from evaluation.models import load_model
from evaluation.shared.backends import QwenBackend
from evaluation.shared.benchmarks import RulerBenchmark
from evaluation.shared.runner import run
from evaluation.storage import atomic_json, file_sha256, read_results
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
from scripts.ruler_recovery_confirmation import PROTOCOL
from training.checkpoint_storage import checkpoint_metadata
from utils.precision import precision_context

app = modal.App("taal-frozen-recovery-confirmation", include_source=False)


def validate_panels(
    dataset, manifest_sha256, checkpoint, metadata_sha256, weights_sha256, tokenizer
):
    dataset = Path(dataset)
    if file_sha256(dataset / "manifest.json") != manifest_sha256:
        raise ValueError("Confirmation manifest changed")
    manifest = json.loads((dataset / "manifest.json").read_text())
    if file_sha256(dataset / "protocol.json") != manifest["protocol_sha256"]:
        raise ValueError("Frozen protocol changed")
    protocol = json.loads((dataset / "protocol.json").read_text())
    if protocol["status"] != "frozen-before-unseal" or any(
        protocol[k] != manifest[k]
        for k in (
            "checkpoint",
            "checkpoint_metadata_sha256",
            "checkpoint_weights_sha256",
        )
    ):
        raise ValueError("Selection no longer matches frozen protocol")
    if (
        manifest["design_version"] != PROTOCOL
        or manifest["checkpoint"] != checkpoint
        or manifest["checkpoint_metadata_sha256"] != metadata_sha256
        or manifest["checkpoint_weights_sha256"] != weights_sha256
    ):
        raise ValueError("Checkpoint differs from pre-unseal frozen selection")
    if file_sha256(dataset / "cohorts.json") != manifest["cohorts_sha256"]:
        raise ValueError("Confirmatory cohorts changed")
    if (
        json.loads(tokenizer.backend_tokenizer.to_str())
        != manifest["tokenizer_backend"]
    ):
        raise ValueError("Tokenizer changed")
    cohorts = json.loads((dataset / "cohorts.json").read_text())
    for name, count in [
        ("base160", 128),
        ("controlled512", 32),
        ("ruler_noise160", 32),
    ]:
        rows = cohorts[name]
        if len(rows) != count or len({r["example_id"] for r in rows}) != count:
            raise ValueError("Incorrect confirmatory coverage")
        for row in rows:
            m = row["metadata"]
            gap = 512 if name == "controlled512" else 160
            if (
                m["split"] != "test"
                or m["query_start_token"] - m["value_token_span"][1] != gap
                or tokenizer.encode(row["prompt"], add_special_tokens=False)
                != row["prompt_input_ids"]
            ):
                raise ValueError("Test token/split/gap contract changed")
    for name in ("controlled512", "ruler_noise160"):
        if [r["example_id"] for r in cohorts[name]] != manifest[
            "selected_transfer_ids"
        ]:
            raise ValueError("Frozen family selection changed")
    return cohorts


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=2,
    memory=32768,
    volumes=volumes,
    timeout=900,
    retries=0,
    max_containers=4,
    single_use_containers=True,
)
def evaluate(
    request, checkpoint, metadata_sha256, dataset, manifest_sha256, shard, device="cuda"
):
    allocation = CloudRun(**request)
    if (
        allocation.hours != 0.25
        or allocation.attempts != 1
        or shard not in ("base-on", "transfer-on", "transfer-off", "transfer-bare")
    ):
        raise ValueError("Expected one bounded confirmatory shard")
    if not executions.put(
        "recovery-confirmation:" + allocation.name,
        modal.current_function_call_id(),
        skip_if_exists=True,
    ):
        raise ValueError("Already attempted")
    started = time.time()
    output = Path("output") / allocation.name
    summary = {"complete": False, "reservation_usd": 1.5, "conditions": {}}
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
            raise ValueError("Unhealthy selected checkpoint")
        tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
        config = TaalQwen3Config.from_pretrained(source, local_files_only=True)
        if (
            config.execution_precision != "fp32"
            or config.memory_chunk_size != 8
            or config.working_memory_size != 128
            or config.max_persistent_kv_tokens
        ):
            raise ValueError("Unexpected selected recipe")
        cohorts = validate_panels(
            dataset,
            manifest_sha256,
            checkpoint,
            metadata_sha256,
            metadata["files"]["model.safetensors"],
            tokenizer,
        )
        names = (
            ["base160"] if shard == "base-on" else ["controlled512", "ruler_noise160"]
        )
        modes = ["u_full", "u_sw128"] if shard == "transfer-bare" else [shard]
        atomic_json(
            output / "request.json",
            {
                "request": request,
                "checkpoint": checkpoint,
                "metadata_sha256": metadata_sha256,
                "manifest_sha256": manifest_sha256,
                "shard": shard,
                "planned_generations": sum(len(cohorts[n]) for n in names) * len(modes),
                "max_new_tokens": 128,
                "save_traces": True,
                "no_training": True,
            },
        )
        artifacts.commit()
        for mode in modes:
            if time.time() > started + 780:
                break
            if mode.startswith("u_"):
                model, tok, provenance = load_baseline(
                    mode,
                    torch.device(device),
                    output / mode,
                    parity_row=cohorts[names[0]][0],
                    precision="fp32",
                )
                if json.loads(tok.backend_tokenizer.to_str()) != json.loads(
                    tokenizer.backend_tokenizer.to_str()
                ):
                    raise ValueError("Bare tokenizer mismatch")
            else:
                model = (
                    load_model(str(source), config, dtype=torch.float32)
                    .to(device)
                    .eval()
                )
                tok = tokenizer
                provenance = {
                    "checkpoint": str(source),
                    "tokenizer": str(source),
                    "checkpoint_sha256": metadata["files"]["model.safetensors"],
                    "precision": "fp32",
                    "source_sha256": allocation.source_sha256,
                }
            backend = QwenBackend(
                model,
                tok,
                provenance,
                {
                    "max_new_tokens": 128,
                    "do_sample": False,
                    "execution_block_size": 128,
                },
                memory_read_scale=0.0 if mode == "transfer-off" else 1.0,
            )
            benchmark = RulerBenchmark("niah_single_1")
            for name in names:
                dest = output / mode / name
                rows = cohorts[name]
                examples = [benchmark.prepare(r, tok) for r in rows]

                def progress():
                    path = dest / "predictions.jsonl"
                    count = (
                        len(read_results(path, "example_id")) if path.exists() else 0
                    )
                    atomic_json(
                        output / "progress.json",
                        {
                            "mode": mode,
                            "cohort": name,
                            "completed": count,
                            "planned": len(rows),
                        },
                    )
                    artifacts.commit()
                    return time.time() > started + 780

                with precision_context(torch.device(device), "fp32"):
                    scores = run(
                        backend,
                        benchmark,
                        examples,
                        dest,
                        {
                            "confirmation_manifest_sha256": manifest_sha256,
                            "cohort": name,
                        },
                        seed=42,
                        save_traces=True,
                        generation_batch_size=4,
                        should_stop=progress,
                    )
                count = (
                    len(read_results(dest / "predictions.jsonl", "example_id"))
                    if (dest / "predictions.jsonl").exists()
                    else 0
                )
                summary["conditions"][mode + "/" + name] = {
                    "complete": scores is not None and count == len(rows),
                    "completed": count,
                    "planned": len(rows),
                    "scores": scores,
                }
                atomic_json(output / "summary.json", summary)
                artifacts.commit()
            del model
            gc.collect()
            if device != "cpu":
                torch.cuda.empty_cache()
        summary["source_preserved"] = checkpoint_metadata(source) == metadata
        summary["complete"] = (
            len(summary["conditions"]) == len(names) * len(modes)
            and all(x["complete"] for x in summary["conditions"].values())
            and summary["source_preserved"]
        )
        return summary
    finally:
        summary["wall_seconds"] = time.time() - started
        atomic_json(output / "summary.json", summary)
        artifacts.commit()
