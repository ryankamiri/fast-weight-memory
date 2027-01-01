"""B2 replay with gated third-pair expansion."""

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

from scripts.modal_pair_interference import validate, restore, check_steps, recipe as parent_recipe

NAME = "taal-b2-stability-dec12"
LIMIT = 900
STAGE0 = Path("output/pair-resume-overlap-dec12-v1/memory.pt")
SHA = "4ba298121169e8728054cbead7020aa988dd4e2468f39cf359f976a0790b7cee"
LOCAL = ROOT / "experiment_results/taal/93_b2_stability_2026-12-12"
DATA = Path("/stability.json")
image = base.add_local_file(LOCAL / "contexts.json", str(DATA))
app = modal.App(NAME, include_source=False)


def recipe(arm):
    assert arm == "overlap"
    return dict(parent_recipe(arm, True), steps=192, milestones=[1,2,4]+list(range(8,193,8)),
                extra_cycles=48, initial_optimizer_step=288, warm_sha256=SHA)


def stable(probes):
    recent = [m for m in probes if m["step"] and m["step"] % 8 == 0][-3:]
    return len(recent)==3 and all(m["scores"][s]["both_keys"]==4 for m in recent for s in ("original","overlap"))


def orders(cs,cfg):
    rng=random.Random(cfg["seed"])
    groups=[next(i for i,c in enumerate(cs) if c["split"]==s) for s in ("original","overlap","disjoint")]
    for _ in range(96):
        rng.sample(groups[:2],2)
    first=[i for _ in range(cfg["steps"]//2) for i in rng.sample(groups[:2],2)]
    extra=[i for _ in range(cfg["extra_cycles"]) for i in rng.sample(groups,3)]
    return first,extra


@app.function(image=image, cpu=1, timeout=120, retries=0)
def preflight():
    validate(json.loads(DATA.read_text()))
    return source_fingerprint(ROOT), file_sha256(DATA)


def fit(model, cs, cfg, out, start, progress, parent=STAGE0):
    model.eval().requires_grad_(False)
    torch.manual_seed(cfg["seed"])
    mem = make_memories(model, cfg)
    if cfg["initialization"] == "warm":
        assert file_sha256(parent) == cfg["warm_sha256"]
        ck = torch.load(parent, map_location="cpu", weights_only=True)
        assert (
            ck["step"] == 192 and ck["config"]["condition"]=="overlap"
            and ck["config"]["arm"] == "shared"
            and ck["config"]["parent_sha256"] == B16
        )
        mem.load_state_dict(ck["memory"], strict=True)
    mem.to(next(model.parameters()).device)
    cfg["trainable"] = sum(p.numel() for p in mem.parameters())
    opt = torch.optim.AdamW(
        mem.parameters(), lr=cfg["lr"], betas=tuple(cfg["betas"]), weight_decay=0.0
    )
    order,extra = orders(cs,cfg)
    assert len(order) == cfg["steps"] and not opt.state
    if not cfg["optimizer_reset"]:
        restore(opt, ck, cfg["initial_optimizer_step"])
    gate = None

    atomic_json(out / "design.json", cfg)
    milestones = []

    panels = ("original", cfg["condition"], "disjoint", "transfer")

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
            assert [scores[s]["correct"] for s in ("original","overlap","transfer")] == [7,8,0], "Stage 0 failed replay"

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
                check_steps(opt, cfg["initial_optimizer_step"] + i)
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
                if gate is None and i%8==0 and stable(milestones):
                    gate=i
                    order[i:]=extra
                    cfg["milestones"]=[j for j in cfg["milestones"] if j<=i]+list(range(i+12,len(order)+1,12))
                    cfg["gate_step"]=gate
                    progress(phase="add-green-star",step=i)
    cfg["planned_updates"]=len(order)
    atomic_json(out / "order.json", [cs[j]["family"] for j in order])
    cfg["order_sha256"]=file_sha256(out / "order.json")
    atomic_json(out / "design.json", cfg)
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
        target_reached=step == len(order), gate_step=gate,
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
    run, out = claim(request, "b2-stability", LIMIT / 3600)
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
