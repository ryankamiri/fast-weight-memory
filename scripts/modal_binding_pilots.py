"""Three isolated B16 acquisition interventions."""

import json
from pathlib import Path
from types import MethodType
import time
import modal
from jaxtyping import Float
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer
from evaluation.models import load_model
from evaluation.storage import atomic_json, file_sha256
from evaluation.legacy.taal.selection_acquisition import (
    initialize_arm,
    NativeFeatures,
    logits_for,
)
from evaluation.legacy.taal.key_cross_reader import validate_crossed
from scripts.modal_fixed_readout import validate
from scripts.modal_independent_reader import checked_data
from scripts.modal_binding_lora import verify_inference_checkpoint, diagnostic_config
from scripts.modal_ruler_initialization import verify_backbone
from scripts.modal_matched_memory import claim, persist_summary
from scripts.modal_selection_acquisition import (
    image,
    checkpoint,
    recipe as prior_recipe,
)
from scripts.modal_training import artifacts, volumes
from scripts.modal_pair_coverage import B16, panel, measure

app = modal.App("taal-binding-interventions-dec11", include_source=False)
ARMS = ("assignment", "query-gate", "curriculum")
LIMIT = 3120


@app.function(image=image, cpu=1, timeout=120, retries=0)
def preflight():
    from scripts.cloud_training import source_fingerprint
    from scripts.modal_training import ROOT

    return source_fingerprint(ROOT)


def recipe(arm):
    assert arm in ARMS
    return prior_recipe("b16") | dict(
        arm=arm,
        steps=256,
        training_cutoff_seconds=2740,
        hard_timeout_seconds=LIMIT,
        milestones=[32, 64, 128, 192, 256],
        binding_weight=float(arm == "assignment"),
        margin=1.0,
        gate="2 sigmoid(Wq)" if arm == "query-gate" else None,
        curriculum_steps=[64] * 4 if arm == "curriculum" else None,
    )


def gated_chunk(memory, state, queries, *args, **kwargs):
    read, state = type(memory)._process_chunk(memory, state, queries, *args, **kwargs)
    return read * (2 * memory.binding_gate(queries).sigmoid()), state


def install_gate(model):
    for block in model.model.layers:
        mem = block.taal.neural_memory
        dim = mem.query_projection.out_features
        mem.binding_gate = torch.nn.Linear(dim, dim, bias=False).to(
            mem.query_projection.weight
        )
        torch.nn.init.zeros_(mem.binding_gate.weight)
        mem._process_chunk = MethodType(gated_chunk, mem)


def restore_gate(model, path):
    from safetensors.torch import load_file

    install_gate(model)
    model.load_state_dict(load_file(str(Path(path) / "model.safetensors")), strict=True)
    return model


def batches(cs):
    groups = {}
    for c in cs:
        if c["split"] == "train":
            groups.setdefault(c["family"], []).extend(
                (q["prompt_input_ids"], q["answer_id"]) for q in c["questions"]
            )
    assert all(len(v) == 8 for v in groups.values())
    return list(groups.values())


def stages(small, wide, tok):
    (silver,) = tok.encode(" silver", add_special_tokens=False)
    pool = [c for c in small if c["split"] == "train"]
    easy = []
    fixed = []
    for c in pool:
        for i, q in enumerate(c["questions"]):
            ids = q["prompt_input_ids"].copy()
            other = c["fact_spans"][1 - i][0]
            assert (
                other in (34, 51)
                and ids[other] == c["questions"][1 - i]["answer_id"] != silver
            )
            ids[other] = silver
            fixed.append((ids, q["answer_id"]))
            if i == 0:
                seq = ids.copy()
                filler = tok.encode(
                    "A person sits beside a small wooden table and opens a book in a quiet room.\n",
                    add_special_tokens=False,
                )
                assert len(filler) == 17
                seq[other - 15 : other + 2] = filler
                easy.append((seq, q["answer_id"]))

    # Each eight-row update sees all eight targets. Stage 3 draws distinct
    # partners from the train graph, with one supervised question per history.
    def balanced(rows):
        groups = {}
        for row in rows:
            groups.setdefault(row[1], []).append(row)
        assert len(groups) == 8 and len({len(v) for v in groups.values()}) == 1
        return [list(batch) for batch in zip(*groups.values())]

    import random

    rng = random.Random(42)
    varied = [row for batch in batches(wide) for row in batch]
    rng.shuffle(varied)
    return [balanced(easy), balanced(fixed), balanced(varied), batches(small)]


def objective(scores, target, weight, margin):
    nll: Float[torch.Tensor, ""] = F.cross_entropy(scores, target)
    if not weight:
        return nll, nll, None
    pair = scores.gather(
        1, torch.stack([target, target.reshape(-1, 2).flip(1).flatten()], 1)
    )
    delta = (pair[:, 0] - pair[:, 1]).reshape(-1, 2).sum(1)
    aux = F.softplus(margin - delta).mean()
    return nll + weight * aux, nll, aux


def advance(model, optimizer, params, batch, design):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    device = next(model.parameters()).device
    ids = torch.tensor([row[0] for row in batch], device=device)
    targets = torch.tensor([row[1] for row in batch], device=device)
    nll = total = binding = 0.0
    for i in (0, 4):
        scores = (
            model(ids[i : i + 4], state=None, use_cache=False, logits_to_keep=1)
            .logits[:, -1]
            .float()
        )
        loss, ce, aux = objective(
            scores, targets[i : i + 4], design["binding_weight"], design["margin"]
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite objective")
        (loss * 0.5).backward()
        nll += float(ce.detach()) * 0.5
        total += float(loss.detach()) * 0.5
        if aux is not None:
            binding += float(aux.detach()) * 0.5
    norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    optimizer.step()
    gate_norm = None
    if design["gate"]:
        gate_norm = float(
            model.model.layers[0].taal.neural_memory.binding_gate.weight.detach().norm()
        )
        assert gate_norm > 0
    return dict(
        answer_nll=nll,
        total_loss=total,
        binding_loss=binding,
        gate_norm=gate_norm,
        preclip_gradient_norm=float(norm),
    )


def visible(model, rows):
    def forward(items):
        ids = torch.tensor(
            [rows[i]["questions"][j]["prompt_input_ids"] for i, j in items],
            device=next(model.parameters()).device,
        )
        return model(
            ids, state=None, use_cache=False, logits_to_keep=1, memory_read_scale=0.0
        ).logits[:, -1]

    return measure(rows, "test", forward)


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=2,
    memory=32768,
    volumes=volumes,
    timeout=LIMIT,
    retries=0,
    max_containers=3,
    single_use_containers=True,
)
def train(request, parent, dataset_digest, wide_digest, arm):
    started = time.time()
    allocation, output = claim(request, "binding-pilots", LIMIT / 3600)
    summary = {"complete": False, "arm": arm}
    design = recipe(arm)

    def progress(record):
        summary.update(record)
        atomic_json(output / "live-progress.json", summary)
        artifacts.commit()
        print(json.dumps(record), flush=True)

    try:
        path = Path(parent["path"])
        verify_inference_checkpoint(path, parent["sha256"])
        parent_weight_sha = file_sha256(path / "model.safetensors")
        assert parent_weight_sha == B16
        small = checked_data(path, dataset_digest, Path("/acquisition-data"), validate)
        wide = checked_data(
            path, wide_digest, Path("/diagnostic-data"), validate_crossed
        )
        contexts = panel(small, wide, "sparse")
        train_sets = [batches(contexts)]
        if arm == "curriculum":
            train_sets = stages(
                contexts,
                panel(small, wide, "rotating"),
                AutoTokenizer.from_pretrained(path, local_files_only=True),
            )
        atomic_json(output / "schedule.json", train_sets)
        design["schedule_sha256"] = file_sha256(output / "schedule.json")
        if arm == "assignment":
            base = (
                load_model(str(path), diagnostic_config(path, 512), dtype=torch.float32)
                .cuda()
                .eval()
            )
            verify_backbone(base, path)
            atomic_json(output / "visible.json", visible(base, contexts))
            del base
            torch.cuda.empty_cache()
        design["wide_digest"] = wide_digest

        def evaluate(model, rows, split):
            model.eval()
            return measure(rows, split, lambda items: logits_for(model, rows, items))

        torch.manual_seed(design["seed"])
        model = load_model(str(path), diagnostic_config(path, 128), dtype=torch.float32)
        assert (
            model.config.memory_chunk_size == 8
            and model.config.num_persistent_tokens == 8
        )
        assert not model.config.lora_rank
        if design["gate"]:
            install_gate(model)
        parameters = initialize_arm(model, "b16")
        backbone = verify_backbone(model, path)
        optimizer = torch.optim.AdamW(
            parameters, lr=design["lr"], betas=tuple(design["betas"]), weight_decay=0.0
        )
        design.update(
            parent=parent,
            parent_weight_sha256=parent_weight_sha,
            dataset_sha256=dataset_digest,
            source_sha256=allocation.source_sha256,
            backbone=backbone,
            trainable_parameters=sum(p.numel() for p in parameters),
            fresh_optimizer=not optimizer.state,
        )
        atomic_json(output / "design.json", design)
        atomic_json(output / "contexts.json", contexts)
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model.cuda().eval()

        def panels():
            return {**{s: evaluate(model, contexts, s) for s in ("train", "val")}}

        milestones = [{"step": 0, **panels()}]
        atomic_json(output / "milestones.json", milestones)
        progress(
            {
                "phase": "baseline",
                "step": 0,
                "train_correct": milestones[0]["train"]["correct"],
            }
        )
        history = []
        step = 0
        with (output / "training.jsonl").open("w") as log:
            for step in range(1, design["steps"] + 1):
                if time.time() > started + design["training_cutoff_seconds"]:
                    step -= 1
                    break
                before = (
                    next(
                        p
                        for n, p in model.named_parameters()
                        if n.endswith("taal.residual_gate")
                    )
                    .detach()
                    .clone()
                )
                stage = (step - 1) // 64 if arm == "curriculum" else 0
                pool = train_sets[stage]
                tick = time.time()
                metrics = advance(
                    model, optimizer, parameters, pool[(step - 1) % len(pool)], design
                )
                metrics["stage"] = stage + 1
                after = next(
                    p
                    for n, p in model.named_parameters()
                    if n.endswith("taal.residual_gate")
                ).detach()
                record = {
                    "step": step,
                    "examples_seen": 8 * step,
                    "update_seconds": time.time() - tick,
                    "gate_delta": float((after - before).abs()),
                    **metrics,
                }
                history.append(record)
                log.write(json.dumps(record) + "\n")
                log.flush()
                if step in (1, 2, 4) or step % 8 == 0:
                    progress({"phase": "training", **record})
                if step in design["milestones"] or step == design["steps"]:
                    scores = panels()
                    milestones.append({"step": step, **scores})
                    atomic_json(output / "milestones.json", milestones)
                    if step in (128, 256):
                        checkpoint(model, tokenizer, optimizer, output, step, design)
                    progress(
                        {
                            "phase": "milestone",
                            "step": step,
                            "train_correct": scores["train"]["correct"],
                            "train_pairs": scores["train"]["both_keys"],
                            "val_correct": scores["val"]["correct"],
                        }
                    )
        if not history:
            raise RuntimeError("No successful update")
        if not (output / f"step-{step}").exists():
            checkpoint(model, tokenizer, optimizer, output, step, design)
        progress({"phase": "final-evaluation", "step": step})
        final = panels() | {"test": evaluate(model, contexts, "test")}
        # Compact answer-driving native-vector traces for the complete held-out panel.
        trace = []
        with torch.no_grad():
            for i, c in enumerate(contexts):
                if c["split"] != "test":
                    continue
                with NativeFeatures(model) as capture:
                    logits_for(model, contexts, [(i, 0), (i, 1)])
                trace.append({"id": c["id"], "features": capture.stacked()})
        torch.save(trace, output / "answer-driving-traces.pt")
        verify_backbone(model, path)
        verify_inference_checkpoint(path, parent["sha256"])
        assert file_sha256(path / "model.safetensors") == parent_weight_sha
        atomic_json(
            output / "results.json",
            {"design": design, "milestones": milestones, "final": final, "steps": step},
        )
        summary.update(
            complete=True,
            phase="completed",
            steps=step,
            target_reached=step == design["steps"],
            parent_unchanged=True,
            train_correct=final["train"]["correct"],
            train_pairs=final["train"]["both_keys"],
            test_correct=final["test"]["correct"],
        )
        return summary
    except Exception as error:
        summary["error"] = repr(error)
        raise
    finally:
        persist_summary(output, summary, started)
