"""Detached Qwen head pilots. Only fresh memory parameters enter the optimizer."""

import json
import time
from pathlib import Path
import modal
from jaxtyping import Float, Int
import torch
from torch.nn import functional as F
from architectures.taal.qwen.head_memory import hidden, make_memories
from evaluation.models import load_model
from evaluation.storage import atomic_json, file_sha256
from scripts.modal_address_alignment import select
from scripts.modal_pair_coverage import B16, measure
from scripts.modal_fixed_readout import validate
from scripts.modal_independent_reader import checked_data
from scripts.modal_binding_lora import verify_inference_checkpoint, diagnostic_config
from scripts.modal_ruler_initialization import verify_backbone
from scripts.modal_matched_memory import claim, persist_summary
from scripts.modal_selection_acquisition import image
from scripts.modal_training import artifacts, volumes, ROOT
from scripts.cloud_training import source_fingerprint

NAME = "taal-qwen-heads-dec12"
app = modal.App(NAME, include_source=False)
ARMS = ("shared", "per-head", "shifted")
LIMIT = 900


@app.function(image=image, cpu=1, timeout=120, retries=0)
def preflight():
    return source_fingerprint(ROOT)


def recipe(arm):
    assert arm in ARMS
    return dict(
        arm=arm,
        steps=96,
        lr=3e-4,
        seed=42,
        betas=[0.9, 0.95],
        weight_decay=0.0,
        layers_zero_based=[12, 18, 24],
        chunk=8,
        kv_window=128,
        microbatch=4,
        batch=8,
        train_limit=740,
        hard_timeout=LIMIT,
        clip=1.0,
        milestones=[8, 16, 32, 64, 96],
        persistent_tokens=0,
        objective="first-answer-token NLL",
        backbone_frozen=True,
        qk="pre-RoPE RMS",
        target_shift=int(arm == "shifted"),
        banks=8 if arm == "per-head" else 1,
    )


def batch(model, mem, cs, items, cfg, trace=None) -> Float[torch.Tensor, "B vocab_size"]:
    ids: Int[torch.Tensor, "B S"] = torch.tensor(
        [cs[i]["questions"][j]["prompt_input_ids"] for i, j in items],
        device=next(mem.parameters()).device,
    )
    return model.lm_head(
        hidden(model, mem, ids, cfg["kv_window"], trace)[:, -1]
    ).float()


def evaluate(model, mem, cs, split, cfg, traces=None):
    def forward(items) -> Float[torch.Tensor, "B vocab_size"]:
        trace = {} if traces is not None else None
        scores: Float[torch.Tensor, "B vocab_size"] = batch(model, mem, cs, items, cfg, trace)
        if trace is not None:
            traces.append(
                dict(items=[(cs[i]["id"], j) for i, j in items], layers=trace)
            )
        return scores

    result = measure(cs, split, forward)
    result["candidate_correct"] = sum(z["margin"] > 0 for z in result["tokens"])
    return result


def advance(model, mem, cs, items, opt, cfg, penalty=None):
    hinge_sum = active = 0
    opt.zero_grad(set_to_none=True)
    total = 0.0
    for start in range(0, len(items), cfg["microbatch"]):
        group = items[start : start + cfg["microbatch"]]
        y: Float[torch.Tensor, "B vocab_size"] = batch(model, mem, cs, group, cfg)
        target: Int[torch.Tensor, "B"] = torch.tensor(
            [cs[i]["questions"][j]["answer_id"] for i, j in group], device=y.device
        )
        loss: Float[torch.Tensor, ""] = F.cross_entropy(y, target, reduction="sum") / len(items)
        total += float(loss.detach())
        if penalty is not None:
            terms = penalty(y, target, cfg)
            hinge_sum += float(terms.detach().sum())
            active += int((terms.detach() > 0).sum())
            loss = loss + cfg["hinge_weight"] * terms.sum() / len(items)
        loss.backward()
    norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
        mem.parameters(), cfg["clip"], error_if_nonfinite=True
    )
    before = [m.a.detach().clone() for m in mem.values()]
    opt.step()
    delta = [
        float((m.a.detach() - p).abs().max()) for p, m in zip(before, mem.values())
    ]
    assert all(0 < d < float("inf") for d in delta) and 0 <= total < float("inf")
    stats = dict(nll=total, grad_norm=float(norm), weight_changes=delta)
    if penalty is not None:
        stats.update(hinge=hinge_sum / len(items), active=active,
                     objective=total + cfg["hinge_weight"] * hinge_sum / len(items))
    return stats


def fit(model, cs, cfg, out, start, progress):
    model.eval().requires_grad_(False)
    torch.manual_seed(cfg["seed"])
    mem = make_memories(model, cfg).to(next(model.parameters()).device)
    assert all(m.banks == cfg["banks"] for m in mem.values())
    opt = torch.optim.AdamW(
        mem.parameters(), lr=cfg["lr"], betas=tuple(cfg["betas"]), weight_decay=0.0
    )
    cfg["trainable"] = sum(p.numel() for p in mem.parameters())
    atomic_json(out / "design.json", cfg)
    atomic_json(out / "contexts.json", cs)
    items = [(i, j) for i, c in enumerate(cs) if c["split"] == "train" for j in (0, 1)]
    assert len(items) == cfg["batch"] == 8
    milestones = []

    def score(step):
        r = evaluate(model, mem, cs, "train", cfg)
        milestones.append(dict(step=step, train=r))
        atomic_json(out / "milestones.json", milestones)
        progress(
            step=step,
            phase="milestone",
            train_correct=r["correct"],
            train_pairs=r["both_keys"],
        )

    score(0)
    step = 0
    with (out / "training.jsonl").open("x") as log:
        for i in range(1, cfg["steps"] + 1):
            if time.time() - start > cfg["train_limit"]:
                break
            tick = time.time()
            metrics = advance(model, mem, cs, items, opt, cfg)
            step = i
            row = dict(
                step=i, examples_seen=i * 8, seconds=time.time() - tick, **metrics
            )
            log.write(json.dumps(row) + "\n")
            log.flush()
            if i in (1, 2, 4) or i % 8 == 0:
                progress(phase="training", **row)
            if i in cfg["milestones"]:
                score(i)
    assert step > 0
    progress(step=step, phase="evaluating")
    torch.save(
        dict(
            memory=mem.state_dict(), optimizer=opt.state_dict(), step=step, config=cfg
        ),
        out / "memory.pt",
    )
    traces = []
    final = {
        s: evaluate(model, mem, cs, s, cfg, traces) for s in ("train", "val", "test")
    }
    torch.save(traces, out / "traces.pt")
    atomic_json(
        out / "results.json",
        dict(design=cfg, steps=step, milestones=milestones, final=final),
    )
    return dict(
        step=step,
        target_reached=step == cfg["steps"],
        test_correct=final["test"]["correct"],
        test_pairs=final["test"]["both_keys"],
    )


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
def train(request, parent, dataset_digest, arm):
    start = time.time()
    run, out = claim(request, "qwen-heads", LIMIT / 3600)
    cfg = recipe(arm)
    summary = dict(arm=arm, complete=False)

    def progress(**data):
        summary.update(data)
        summary["elapsed"] = time.time() - start
        atomic_json(out / "live-progress.json", summary)
        artifacts.commit()
        print(json.dumps(summary), flush=True)

    try:
        path = Path(parent["path"])
        verify_inference_checkpoint(path, parent["sha256"])
        assert file_sha256(path / "model.safetensors") == B16
        cs = select(
            checked_data(path, dataset_digest, Path("/acquisition-data"), validate)
        )
        model = load_model(str(path), diagnostic_config(path, 128), dtype=torch.float32)
        c = model.config
        assert (
            c.num_hidden_layers,
            c.num_attention_heads,
            c.num_key_value_heads,
            c.head_dim,
            c.hidden_size,
        ) == (28, 16, 8, 128, 1024) and not c.lora_rank
        cfg.update(
            source_sha256=run.source_sha256,
            backbone=verify_backbone(model, path),
            parent=parent,
            parent_sha256=B16,
            dataset_sha256=dataset_digest,
        )
        progress(phase="verified")
        result = fit(model.cuda(), cs, cfg, out, start, progress)
        verify_backbone(model, path)
        assert file_sha256(path / "model.safetensors") == B16
        summary.update(result, phase="completed", complete=True, parent_unchanged=True)
        return summary
    except Exception as err:
        summary["error"] = repr(err)
        raise
    finally:
        summary["gpu_estimate_usd"] = (time.time() - start) * 3 / 3600
        persist_summary(out, summary, start)
