"""Stage 1. Shared Qwen head memory, fresh or warm, identical exposures."""

import json, random, time
from collections import Counter
from pathlib import Path
import modal
import torch
from tokenizers import Tokenizer
from architectures.taal.qwen.head_memory import make_memories
from evaluation.models import load_model
from evaluation.storage import atomic_json, file_sha256
from scripts.modal_binding_lora import verify_inference_checkpoint, diagnostic_config
from scripts.modal_ruler_initialization import verify_backbone
from scripts.modal_matched_memory import claim, persist_summary
from scripts.modal_training import artifacts, volumes, ROOT, image as base
from scripts.cloud_training import source_fingerprint
from scripts.modal_qwen_heads import recipe as prior, advance, batch, B16, measure

NAME = "taal-shared-transfer-dec12"
ARMS = ("fresh", "warm")
LIMIT = 900
STAGE0 = Path("output/qwen-heads-shared-dec12-v1/memory.pt")
SHA = "bbe27179976d5bae16ed7b04fa1975a62e8908275e89671768823b9a4cae3ac8"
LOCAL = ROOT / "experiment_results/taal/90_shared_transfer_2026-12-12"
DATA = Path("/stage1.json")
image = base.add_local_file(LOCAL / "contexts.json", str(DATA))
app = modal.App(NAME, include_source=False)


def recipe(arm):
    assert arm in ARMS
    return dict(
        prior("shared"),
        initialization=arm,
        steps=512,
        train_limit=685,
        hard_timeout=LIMIT,
        milestones=[128, 256, 384, 512],
        warm_sha256=SHA if arm == "warm" else None,
        optimizer_reset=True,
    )


def validate(cs):
    assert Counter(c["split"] for c in cs) == dict(
        train=512, val=128, pairs=128, words=128, keys=128
    )
    assert len({c["id"] for c in cs}) == 1024
    assert (
        len({tuple(q["prompt_input_ids"]) for c in cs for q in c["questions"]}) == 2048
    )
    sets = {}
    for i in range(0, len(cs), 4):
        group = cs[i : i + 4]
        c = group[0]
        assert len({z["family"] for z in group}) == 1
        assert len({(tuple(z["labels"]), tuple(z["fact_order"])) for z in group}) == 4
        sets.setdefault(c["split"], set()).add(frozenset(c["labels"]))
        for z in group:
            assert set(z["labels"]) == set(c["value_pair"])
            for j, q in enumerate(z["questions"]):
                ids = q["prompt_input_ids"]
                pos = z["fact_spans"][j][0]
                assert (
                    len(ids) == 253
                    and ids[:216] == z["prefix_ids"]
                    and ids[pos] == q["answer_id"]
                )
                assert (
                    ids[pos - 3]
                    == ids[229]
                    == ids[246]
                    == 32 + j + 2 * (z["split"] == "keys")
                )
    assert (
        sets["pairs"] == sets["keys"]
        and len(sets["train"] | sets["val"] | sets["pairs"] | sets["words"]) == 224
    )
    assert Counter(v for p in sets["train"] for v in p) == {i: 8 for i in range(32)}
    assert set.union(*map(set, sets["words"])).isdisjoint(range(32))


@app.function(image=image, cpu=1, timeout=120, retries=0)
def preflight():
    validate(json.loads(DATA.read_text()))
    return source_fingerprint(ROOT), file_sha256(DATA)


def schedule(cs, seed):
    groups = [i for i in range(0, len(cs), 4) if cs[i]["split"] == "train"]
    rng = random.Random(seed)
    return [i for _ in range(4) for i in rng.sample(groups, len(groups))]


def score(model, mem, cs, split, cfg, traces=None):
    def forward(items):
        trace = {} if traces is not None else None
        scores = batch(model, mem, cs, items, cfg, trace)
        if trace is not None:
            for layer in trace.values():
                # Only diagnostic extraction after the logits have been computed.
                layer["keys"] = torch.stack(
                    [
                        layer["keys"][b, [s[0] for s in cs[i]["fact_spans"]]]
                        for b, (i, j) in enumerate(items)
                    ]
                )
            traces.append(
                dict(items=[(cs[i]["id"], j) for i, j in items], layers=trace)
            )
        return scores

    r = measure(cs, split, forward)
    r["candidate_correct"] = sum(t["margin"] > 0 for t in r["tokens"])
    return r


def fit(model, cs, cfg, out, start, progress, parent=STAGE0):
    model.eval().requires_grad_(False)
    torch.manual_seed(cfg["seed"])
    mem = make_memories(model, cfg)
    if cfg["initialization"] == "warm":
        assert file_sha256(parent) == cfg["warm_sha256"]
        ck = torch.load(parent, map_location="cpu", weights_only=True)
        assert (
            ck["step"] == 96
            and ck["config"]["arm"] == "shared"
            and ck["config"]["parent_sha256"] == B16
        )
        mem.load_state_dict(ck["memory"], strict=True)
    mem.to(next(model.parameters()).device)
    cfg["trainable"] = sum(p.numel() for p in mem.parameters())
    opt = torch.optim.AdamW(
        mem.parameters(), lr=cfg["lr"], betas=tuple(cfg["betas"]), weight_decay=0.0
    )
    order = schedule(cs, cfg["seed"])
    assert len(order) == cfg["steps"] and not opt.state
    atomic_json(out / "order.json", [cs[i]["family"] for i in order])
    cfg["order_sha256"] = file_sha256(out / "order.json")
    atomic_json(out / "design.json", cfg)
    milestones = []
    val = [c for c in cs if c["split"] == "val"][:16]

    def probe(i):
        r = score(model, mem, val, "val", cfg)
        milestones.append(dict(step=i, val=r))
        atomic_json(out / "milestones.json", milestones)
        progress(
            phase="validation-probe",
            step=i,
            val_nll=r["answer_nll"],
            val_pairs_of_16=r["both_keys"],
        )

    probe(0)
    step = 0
    with (out / "training.jsonl").open("x") as log:
        for i, base_idx in enumerate(order, 1):
            if time.time() - start > cfg["train_limit"]:
                break
            items = [(k, j) for k in range(base_idx, base_idx + 4) for j in (0, 1)]
            tick = time.time()
            stats = advance(model, mem, cs, items, opt, cfg)
            step = i
            row = dict(
                step=i,
                family=cs[base_idx]["family"],
                examples_seen=i * 8,
                seconds=time.time() - tick,
                **stats,
            )
            log.write(json.dumps(row) + "\n")
            log.flush()
            if i in (1, 2, 4, 8) or i % 32 == 0:
                progress(phase="training", **row)
            if i in cfg["milestones"]:
                torch.save(
                    dict(
                        memory=mem.state_dict(),
                        optimizer=opt.state_dict(),
                        step=i,
                        config=cfg,
                    ),
                    out / f"step-{i}.pt",
                )
                probe(i)
    assert step > 0
    torch.save(
        dict(
            memory=mem.state_dict(), optimizer=opt.state_dict(), step=step, config=cfg
        ),
        out / "memory.pt",
    )
    progress(phase="evaluating", step=step)
    final = {}
    for split in ("pairs", "words", "keys", "val", "train"):
        traces = []
        r = score(model, mem, cs, split, cfg, traces)
        torch.save(traces, out / f"{split}-traces.pt")
        final[split] = r
        atomic_json(
            out / "results.json",
            dict(steps=step, design=cfg, final=final, milestones=milestones),
        )
        progress(phase="scored-" + split, step=step)
    return dict(
        step=step,
        target_reached=step == cfg["steps"],
        pairs={s: r["both_keys"] for s, r in final.items()},
    )


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=2,
    memory=32768,
    volumes=volumes,
    timeout=LIMIT,
    retries=0,
    max_containers=2,
    single_use_containers=True,
)
def train(request, parent, digest, arm):
    start = time.time()
    run, out = claim(request, "shared-transfer", LIMIT / 3600)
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
        assert (
            file_sha256(path / "model.safetensors") == B16
            and file_sha256(DATA) == digest
        )
        cs = json.loads(DATA.read_text())
        validate(cs)
        tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        for c in cs:
            for q in c["questions"]:
                assert tok.encode(" " + q["answer"], add_special_tokens=False).ids == [
                    q["answer_id"]
                ]
        model = load_model(str(path), diagnostic_config(path, 128), dtype=torch.float32)
        assert not model.config.lora_rank
        cfg.update(
            source_sha256=run.source_sha256,
            backbone=verify_backbone(model, path),
            parent=parent,
            parent_sha256=B16,
            dataset_sha256=digest,
        )
        progress(phase="verified")
        result = fit(model.cuda(), cs, cfg, out, start, progress)
        verify_backbone(model, path)
        assert (
            file_sha256(path / "model.safetensors") == B16
            and file_sha256(STAGE0) == SHA
        )
        summary.update(result, phase="completed", complete=True, parent_unchanged=True)
        return summary
    except Exception as err:
        summary["error"] = repr(err)
        raise
    finally:
        summary["gpu_estimate_usd"] = (time.time() - start) * 3 / 3600
        persist_summary(out, summary, start)
