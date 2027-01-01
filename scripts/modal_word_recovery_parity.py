"""Bounded recovery-task full-forward / actual cached gold-token diagnostic."""

import json
from pathlib import Path
import time

import modal
import torch
from transformers import AutoTokenizer

from architectures.taal.qwen.configuration import TaalQwen3Config
from evaluation.models import load_model
from evaluation.shared.retrieval_diagnostics import compare_logits
from evaluation.storage import atomic_json, file_sha256
from scripts.cloud_training import CloudRun
from scripts.modal_babilong_eos_parity import token_metrics
from scripts.modal_batching_pilots import initial_checkpoint_source
from scripts.modal_training import (
    artifacts,
    executions,
    image,
    prepare_workspace,
    volumes,
)
from scripts.retrieval_backward_parity import answer_forward
from scripts.ruler_word_recovery_data import DESIGN, render
from training.checkpoint_storage import checkpoint_metadata
from utils.precision import precision_context

app = modal.App("taal-word-recovery-path-parity", include_source=False)


def panel(rows, tokenizer):
    selected = rows[:4]
    if len(selected) != 4 or len({r["group_id"] for r in selected}) != 1:
        raise ValueError("Need one complete four-assignment family")
    if len({r["answer"] for r in selected}) != 4:
        raise ValueError("Assignments must differ")
    result = []
    for index, row in enumerate(selected):
        if (
            tokenizer.encode(row["prompt"], add_special_tokens=False)
            != row["prompt_input_ids"]
        ):
            raise ValueError("Frozen tokenization differs")
        if row["metadata"]["gap_to_prompt_end"] <= 128:
            raise ValueError("Original example is not evicted")
        result.append(dict(row, parity_condition="evicted"))
        m = row["metadata"]
        visible = render(
            tokenizer,
            m["query_key"],
            row["answer"],
            m["filler_text"],
            row["group_id"] + "-visible",
            index,
            m["split"],
            gap=48,
        )
        if visible["metadata"]["gap_to_prompt_end"] >= 128:
            raise ValueError("Visible alternative not inside KV")
        result.append(dict(visible, parity_condition="visible"))
    return result


def diagnose(model, tokenizer, rows, output, deadline, persist=lambda: None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    if (
        model.config.execution_precision != "fp32"
        or model.config.attention_dropout != 0
    ):
        raise ValueError("Requires deterministic FP32 model")
    before = {
        n: p.detach().clone()
        for n, p in model.named_parameters()
        if "taal" in n or "persistent" in n
    }
    records = []
    was_training = model.training
    model.eval()
    try:
        for row in rows:
            if time.time() >= deadline:
                break
            started = time.time()
            with precision_context(device, "fp32"), torch.no_grad():
                full, targets = answer_forward(model, row, False)
                prompt = torch.tensor([row["prompt_input_ids"]], device=device)
                cached = model.prefill(prompt, execution_block_size=128)
                cached_logits = [cached.logits[0, -1].clone()]
                for token in targets[:-1]:
                    cached = model(
                        token.reshape(1, 1),
                        state=cached.state,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    cached_logits.append(cached.logits[0, -1].clone())
                cached_logits = torch.stack(cached_logits)
                full = full.detach().float()
                cached_logits = cached_logits.detach().float()
                target_cpu = targets.detach().cpu()
                nll = torch.nn.functional.cross_entropy(full, targets).item()
                comparison = compare_logits(
                    full.cpu(), cached_logits.cpu(), target_cpu, nll
                )
                record = {
                    "example_id": row["example_id"],
                    "condition": row["parity_condition"],
                    "target_token_text": [tokenizer.decode([int(t)]) for t in targets],
                    "paths": {
                        "full": "answer_forward(use_cache=False), complete prompt+gold answer+EOS",
                        "cached": "model.prefill(execution_block_size=128), then serial gold answer tokens",
                        "memory_read_scale": 1.0,
                        "write_policy": "normal in both paths",
                    },
                    "full": token_metrics(full, targets),
                    "cached_gold": token_metrics(cached_logits, targets),
                    "comparison": comparison,
                    "first_answer_max_abs": float(
                        (full[0] - cached_logits[0]).abs().max()
                    ),
                    "first_answer_argmax_equal": bool(
                        full[0].argmax() == cached_logits[0].argmax()
                    ),
                    "gap_to_prompt_end": row["metadata"]["gap_to_prompt_end"],
                    "prompt_tokens": len(row["prompt_input_ids"]),
                    "seconds": time.time() - started,
                }
                if not record["full"]["finite"] or not record["cached_gold"]["finite"]:
                    raise ValueError("Non-finite logits")
                torch.save(
                    {
                        "full": full.cpu(),
                        "cached_gold": cached_logits.cpu(),
                        "targets": target_cpu,
                    },
                    output / (row["example_id"] + "-logits.pt"),
                )
            records.append(record)
            atomic_json(output / "records.json", records)
            atomic_json(
                output / "progress.json",
                {
                    "completed": len(records),
                    "planned": len(rows),
                    "phase": "gold-token-parity",
                },
            )
            persist()
        unchanged = all(
            torch.equal(before[n], p.detach())
            for n, p in model.named_parameters()
            if n in before
        )
        if not unchanged:
            raise ValueError("Diagnostic mutated model parameters")
        return {
            "complete": len(records) == len(rows),
            "completed": len(records),
            "planned": len(rows),
            "parameters_unchanged": unchanged,
            "optimizer_updates": 0,
        }
    finally:
        model.train(was_training)


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=2,
    memory=32768,
    volumes=volumes,
    timeout=600,
    retries=0,
    max_containers=1,
    single_use_containers=True,
)
def evaluate(
    request, checkpoint, metadata_sha256, dataset, manifest_sha256, device="cuda"
):
    allocation = CloudRun(**request)
    if allocation.hours != 0.25 or allocation.attempts != 1:
        raise ValueError("One ten-minute allocation only")
    if not executions.put(
        "word-recovery-parity:" + allocation.name,
        modal.current_function_call_id(),
        skip_if_exists=True,
    ):
        raise ValueError("Already attempted")
    started = time.time()
    output = Path("output") / allocation.name
    summary = {"complete": False, "reservation_usd": 1}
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
            raise ValueError("Unhealthy checkpoint")
        data = Path(dataset)
        manifest = json.loads((data / "manifest.json").read_text())
        if (
            file_sha256(data / "manifest.json") != manifest_sha256
            or manifest["design_version"] != DESIGN
        ):
            raise ValueError("Wrong recovery manifest")
        if file_sha256(data / "val.jsonl") != manifest["files"]["val"]["sha256"]:
            raise ValueError("Validation data changed")
        config = TaalQwen3Config.from_pretrained(source, local_files_only=True)
        if (
            config.memory_chunk_size != 8
            or config.working_memory_size != 128
            or config.execution_precision != "fp32"
            or config.max_persistent_kv_tokens != 0
        ):
            raise ValueError("Expected C8 FP32 KV128, no pinned persistent KV")
        tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
        rows = panel(
            [json.loads(l) for l in (data / "val.jsonl").read_text().splitlines()],
            tokenizer,
        )
        atomic_json(
            output / "request.json",
            {
                "allocation": request,
                "checkpoint": checkpoint,
                "metadata_sha256": metadata_sha256,
                "manifest_sha256": manifest_sha256,
                "rows": rows,
                "hypothesis": "The exact recovery task may or may not preserve full-forward gold-token predictions under cached inference. Test parity before interpreting failed generation as acquisition failure.",
                "limits": "Visible panel shortens filler; this changes encoding context and length, not only retention. Gold EOS follows the correct answer, not a sampled wrong answer. No new generation benchmark claim.",
                "save_traces": "Exact full-vocabulary answer/EOS logits, not memory scalar viewer traces",
            },
        )
        atomic_json(
            output / "progress.json",
            {"phase": "loading-model", "completed": 0, "planned": len(rows)},
        )
        artifacts.commit()
        model = load_model(str(source), config, dtype=torch.float32).to(device)
        summary.update(
            diagnose(model, tokenizer, rows, output, started + 540, artifacts.commit)
        )
        summary["source_preserved"] = checkpoint_metadata(source) == metadata
        return summary
    finally:
        summary["wall_seconds"] = time.time() - started
        atomic_json(output / "summary.json", summary)
        artifacts.commit()
