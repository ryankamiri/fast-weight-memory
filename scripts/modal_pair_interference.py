"""Stage 0 replay with one competing pair."""

import json, random, time
from scripts.modal_shared_transfer import score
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
from scripts.modal_qwen_heads import recipe as prior, advance, B16

NAME = "taal-pair-resume-dec12"
ARMS = ("disjoint", "overlap")
LIMIT = 900
STAGE0 = Path("output/qwen-heads-shared-dec12-v1/memory.pt")
SHA = "bbe27179976d5bae16ed7b04fa1975a62e8908275e89671768823b9a4cae3ac8"
LOCAL = ROOT / "experiment_results/taal/91_pair_interference_2026-12-12"
DATA = Path("/interference.json")
image = base.add_local_file(LOCAL / "contexts.json", str(DATA))
app = modal.App(NAME, include_source=False)


def recipe(arm, resume=False):
    assert arm in ARMS
    return dict(
        prior("shared"),
        initialization="warm",
        condition=arm,
        steps=192,
        train_limit=600,
        hard_timeout=LIMIT,
        milestones=([1] if resume else []) + [2, 8, 16, 32, 48, 64, 96, 128, 160, 192],
        warm_sha256=SHA,
        optimizer_reset=not resume,
    )


def validate(cs):
    assert (
        len(cs) == 16
        and len({tuple(q["prompt_input_ids"]) for c in cs for q in c["questions"]})
        == 32
    )
    for name, pair in dict(
        original={"bronze", "candle"},
        disjoint={"star", "green"},
        overlap={"bronze", "star"},
        transfer={"candle", "star"},
    ).items():
        rows = [c for c in cs if c["split"] == name]
        assert (
            len(rows) == 4
            and len({(tuple(c["labels"]), tuple(c["fact_order"])) for c in rows}) == 4
        )
        for c in rows:
            assert c["family"] == name and {q["answer"] for q in c["questions"]} == pair
            for j, q in enumerate(c["questions"]):
                ids = q["prompt_input_ids"]
                pos = c["fact_spans"][j][0]
                assert (
                    len(ids) == 253
                    and ids[:216] == c["prefix_ids"]
                    and ids[pos] == q["answer_id"]
                )
                assert ids[pos - 3] == ids[229] == ids[246] == 32 + j


@app.function(image=image, cpu=1, timeout=120, retries=0)
def preflight():
    validate(json.loads(DATA.read_text()))
    return source_fingerprint(ROOT), file_sha256(DATA)


def schedule(cs, cfg):
    rng = random.Random(cfg["seed"])
    groups = [
        next(i for i, c in enumerate(cs) if c["split"] == s)
        for s in ("original", cfg["condition"])
    ]
    return [i for _ in range(cfg["steps"] // 2) for i in rng.sample(groups, 2)]


def check_steps(opt, expected):
    for group in opt.param_groups:
        for p in group["params"]:
            state = opt.state[p]
            assert state["step"].item() == expected
            for key in ("exp_avg", "exp_avg_sq"):
                t = state[key]
                assert t.shape == p.shape and t.device == p.device and torch.isfinite(t).all()


def restore(opt, ck, expected=96):
    assert opt.state_dict()["param_groups"] == ck["optimizer"]["param_groups"]
    opt.load_state_dict(ck["optimizer"])
    check_steps(opt, expected)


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
    order = schedule(cs, cfg)
    assert len(order) == cfg["steps"] and not opt.state
    if not cfg["optimizer_reset"]:
        restore(opt, ck)
        cfg["initial_optimizer_step"] = 96
    atomic_json(out / "order.json", [cs[i]["family"] for i in order])
    cfg["order_sha256"] = file_sha256(out / "order.json")
    atomic_json(out / "design.json", cfg)
    milestones = []

    panels = ("original", cfg["condition"], "transfer")

    def probe(i):
        scores = {s: score(model, mem, cs, s, cfg) for s in panels}
        milestones.append(dict(step=i, scores=scores))
        atomic_json(out / "milestones.json", milestones)
        progress(
            phase="probe",
            step=i,
            correct={s: r["correct"] for s, r in scores.items()},
            both={s: r["both_keys"] for s, r in scores.items()},
        )
        if i == 0 and cfg["steps"] == 192:
            assert scores["original"]["correct"] == 8, "Stage 0 failed replay"

    probe(0)
    step = 0
    with (out / "training.jsonl").open("x") as log:
        for i, base_idx in enumerate(order, 1):
            if time.time() - start > cfg["train_limit"]:
                break
            items = [(k, j) for k in range(base_idx, base_idx + 4) for j in (0, 1)]
            tick = time.time()
            stats = advance(model, mem, cs, items, opt, cfg)
            if not cfg["optimizer_reset"] and i in cfg["milestones"]:
                check_steps(opt, 96 + i)
            step = i
            row = dict(
                step=i,
                optimizer_step=cfg.get("initial_optimizer_step", 0) + i,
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
    for split in panels:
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
    run, out = claim(request, "pair-interference", LIMIT / 3600)
    cfg = recipe(arm, resume=True)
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
