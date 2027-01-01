"""Read-only matched recovery transfer shards, with per-batch artifact publication."""

import gc
import json
import os
import time
from pathlib import Path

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
from scripts.ruler_joint_noise_data import DESIGN as JOINT_DESIGN
from scripts.ruler_key_syntax_data import DESIGN as KEY_DESIGN
from scripts.ruler_late_fact_data import DESIGN as LATE_DESIGN
from scripts.ruler_native_familiar_data import DESIGN as NATIVE_DESIGN
from scripts.ruler_recovery_transfer_data import TRANSFER_DESIGN
from training.checkpoint_storage import checkpoint_metadata
from utils.precision import precision_context

app = modal.App(
    os.environ.get("FWM_MODAL_APP_NAME", "taal-word-recovery-gap-filler-eval"),
    include_source=False,
)


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=2,
    memory=32768,
    volumes=volumes,
    timeout=900,
    retries=0,
    max_containers=6,
    single_use_containers=True,
)
def evaluate(
    request, checkpoint, metadata_sha256, dataset, manifest_sha256, shard, device="cuda"
):
    allocation = CloudRun(**request)
    native_shards = {
        f"{mode}:{i}" for mode in ("trained-on", "u_full", "u_sw128") for i in range(4)
    }
    if (
        allocation.hours != 0.25
        or allocation.attempts != 1
        or (
            shard not in ("trained-on", "trained-off", "trained", "bare")
            and shard not in native_shards
        )
    ):
        raise ValueError("Expected bounded fifteen-minute trained-on/off or bare shard")
    if not executions.put(
        "word-recovery-transfer:" + allocation.name,
        modal.current_function_call_id(),
        skip_if_exists=True,
    ):
        raise ValueError("Already attempted")
    started = time.time()
    output = Path("output") / allocation.name
    summary = {"complete": False, "conditions": {}, "reservation_usd": 1}
    try:
        prepare_workspace(allocation)
        source = initial_checkpoint_source(checkpoint, metadata_sha256, allocation.name)
        metadata = checkpoint_metadata(source)
        config = TaalQwen3Config.from_pretrained(source, local_files_only=True)
        if (
            config.execution_precision != "fp32"
            or config.memory_chunk_size != 8
            or config.working_memory_size != 128
            or config.max_persistent_kv_tokens
        ):
            raise ValueError("Expected FP32 C8 KV128")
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
            raise ValueError("Unhealthy checkpoint")
        data = Path(dataset)
        manifest = json.loads((data / "manifest.json").read_text())
        if file_sha256(data / "manifest.json") != manifest_sha256 or manifest[
            "design_version"
        ] not in (
            TRANSFER_DESIGN,
            JOINT_DESIGN,
            KEY_DESIGN,
            NATIVE_DESIGN,
            LATE_DESIGN,
        ):
            raise ValueError("Wrong transfer manifest")
        native = manifest["design_version"] in (NATIVE_DESIGN, LATE_DESIGN)
        late = manifest["design_version"] == LATE_DESIGN
        if late and shard.split(":")[-1] not in ("0", "1"):
            raise ValueError("Late fact has only two fixed shards")
        if native != (shard in native_shards):
            raise ValueError("Native panel and shard disagree")
        if native and manifest["parent_metadata_sha256"] != metadata_sha256:
            raise ValueError("Wrong native frozen parent")
        joint = manifest["design_version"] in (JOINT_DESIGN, KEY_DESIGN)
        key_syntax = manifest["design_version"] == KEY_DESIGN
        if joint and (
            shard not in ("trained", "bare")
            or manifest["parent_metadata_sha256"] != metadata_sha256
        ):
            raise ValueError(
                "Joint development check requires its frozen parent and trained/bare shard"
            )
        if not joint and shard == "trained":
            raise ValueError(
                "Combined trained shard is only defined for joint development"
            )
        cohort_names = (
            (("late_fact_" if late else "native_familiar_") + shard.split(":")[1],)
            if native
            else ("key_syntax160",)
            if key_syntax
            else ("ruler_noise512",)
            if joint
            else ("controlled512", "ruler_noise160")
        )
        if metadata["progress"]["step"] != 128:
            raise ValueError("Expected completed recovery step128")
        trainer_state = torch.load(
            source / "trainer_state.pt", map_location="cpu", weights_only=False
        )
        if (
            trainer_state["data"]["identity"]["manifest_sha256"]
            != manifest["source_manifest_sha256"]
        ):
            raise ValueError(
                "Checkpoint did not train on the matched recovery manifest"
            )
        del trainer_state
        if file_sha256(data / "cohorts.json") != manifest["cohorts_sha256"]:
            raise ValueError("Cohorts changed")
        cohorts = json.loads((data / "cohorts.json").read_text())
        tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
        if (
            json.loads(tokenizer.backend_tokenizer.to_str())
            != manifest["tokenizer_backend"]
        ):
            raise ValueError("Tokenizer differs")
        for name in cohort_names:
            rows = cohorts[name]
            if len(rows) != 32 or len({r["example_id"] for r in rows}) != 32:
                raise ValueError("Need matched32 rows")
            for row in rows:
                m = row["metadata"]
                gap = 160 if name in ("ruler_noise160", "key_syntax160") else 512
                if (
                    tokenizer.encode(row["prompt"], add_special_tokens=False)
                    != row["prompt_input_ids"]
                    or (
                        not native
                        and (
                            m["query_start_token"] - m["value_token_span"][1] != gap
                            or gap <= 128
                        )
                    )
                    or (
                        native
                        and (
                            m["gap_to_query_start"]
                            != m["query_start_token"] - m["value_token_span"][1]
                            or m["gap_to_prompt_end"]
                            != len(row["prompt_input_ids"]) - m["value_token_span"][1]
                        )
                    )
                ):
                    raise ValueError("Tokens/eviction differ")
        modes = (
            [shard.split(":")[0]]
            if native
            else ["u_full", "u_sw128"]
            if shard == "bare"
            else (["trained-on", "trained-off"] if joint else [shard])
        )
        atomic_json(
            output / "request.json",
            {
                "request": request,
                "shard": shard,
                "manifest_sha256": manifest_sha256,
                "checkpoint": checkpoint,
                "metadata_sha256": metadata_sha256,
                "planned_generations": 32 * len(cohort_names) * len(modes),
                "max_new_tokens": 128,
                "save_traces": True,
                "no_training": True,
            },
        )
        artifacts.commit()
        for mode in modes:
            if time.time() > started + 780:
                break
            if mode in ("u_full", "u_sw128"):
                model, tok, provenance = load_baseline(
                    mode,
                    torch.device(device),
                    output / mode,
                    parity_row=cohorts[cohort_names[0]][0],
                    precision="fp32",
                )
                if (
                    json.loads(tok.backend_tokenizer.to_str())
                    != manifest["tokenizer_backend"]
                ):
                    raise ValueError("Bare tokenizer differs")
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
            scale = 0.0 if mode == "trained-off" else 1.0
            backend = QwenBackend(
                model,
                tok,
                provenance,
                {
                    "max_new_tokens": 128,
                    "do_sample": False,
                    "execution_block_size": 128,
                },
                memory_read_scale=scale,
            )
            benchmark = RulerBenchmark("niah_single_1")
            for name in cohort_names:
                rows = cohorts[name]
                dest = output / mode / name
                selected = [benchmark.prepare(r, tok) for r in rows]

                def checkpoint_progress(dest=dest, mode=mode, name=name):
                    prediction_path = dest / "predictions.jsonl"
                    completed = (
                        len(read_results(prediction_path, "example_id"))
                        if prediction_path.exists()
                        else 0
                    )
                    atomic_json(
                        output / "progress.json",
                        {
                            "mode": mode,
                            "cohort": name,
                            "completed": completed,
                            "planned": 32,
                        },
                    )
                    artifacts.commit()
                    return time.time() > started + 780

                with precision_context(torch.device(device), "fp32"):
                    scores = run(
                        backend,
                        benchmark,
                        selected,
                        dest,
                        {"cohort": name, "manifest_sha256": manifest_sha256},
                        seed=42,
                        save_traces=True,
                        generation_batch_size=4,
                        should_stop=checkpoint_progress,
                    )
                preds = (
                    read_results(dest / "predictions.jsonl", "example_id")
                    if (dest / "predictions.jsonl").exists()
                    else {}
                )
                summary["conditions"][mode + "/" + name] = {
                    "completed": len(preds),
                    "planned": 32,
                    "complete": len(preds) == 32 and scores is not None,
                    "scores": scores if len(preds) == 32 else None,
                }
                atomic_json(output / "summary.json", summary)
                artifacts.commit()
            del model
            gc.collect()
            if device != "cpu":
                torch.cuda.empty_cache()
        summary["source_preserved"] = checkpoint_metadata(source) == metadata
        summary["complete"] = (
            len(summary["conditions"]) == len(cohort_names) * len(modes)
            and all(c["complete"] for c in summary["conditions"].values())
            and summary["source_preserved"]
        )
        return summary
    finally:
        summary["wall_seconds"] = time.time() - started
        atomic_json(output / "summary.json", summary)
        artifacts.commit()
