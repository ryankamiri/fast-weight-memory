"""Quiet single-fact overfit with matched two-fact replay."""

import json
import random
import time
from pathlib import Path

import modal
import torch

from scripts import modal_joint_retrieval as j
from evaluation.storage import atomic_json, file_sha256

f = j.f
SHA = j.SHA
NAME = "taal-short-acquisition-dec12"
RUN = "quiet-single-50pc-replay-dec12-v1"
ROOT = f.ROOT
LOCAL = ROOT / "experiment_results/taal/105_short_acquisition_2026-12-12"
source_fingerprint = f.source_fingerprint
artifacts = f.artifacts
app = modal.App(NAME, include_source=False)
image = f.image


def prepare(tok, cs, dev):
    train, _ = f.prepare(tok, cs, dev)
    data = {w: j.matched(tok, train, w) for w in ("quiet", "small", "large")}
    data["two"] = [
        dict(q, example_id=f"{c['id']}-{k}")
        for c in train["quiet"]
        for k, q in enumerate(c["questions"])
    ]
    rows = sum(data.values(), [])
    assert len({tuple(r["prompt_input_ids"]) for r in rows}) == 384
    assert all(len(r["prompt_input_ids"]) == 253 for r in rows)
    assert len({r["answer"] for r in data["quiet"]}) == 12
    assert not {tuple(r["prompt_input_ids"]) for r in rows}.intersection(
        tuple(r["prompt_input_ids"]) for v in dev.values() for r in v
    )
    return data


def schedule():
    rng = random.Random(42)
    for _ in range(8):
        singles = [i for _ in range(5) for i in rng.sample(range(48), 48)]
        for i, p in enumerate(rng.sample(range(30), 30)):
            block = [
                ("quiet", singles[i * 8 : i * 8 + 8]),
                ("two", list(range(8 * p, 8 * p + 8))),
            ]
            rng.shuffle(block)
            yield from block


def fit(model, ck, data, dev, tok, out, progress, steps=480, interval=60, variant=None):
    cfg = dict(
        ck["config"],
        condition="short-acquisition",
        initial_optimizer_step=4680,
        parent_condition="filler-transfer",
        parent_step=480,
        warm_sha256=SHA,
        probe_every=interval,
        steps=steps,
        max_passes=None,
        required=3,
        train_adjectives=["quiet"],
        single_fraction=0.5,
    )
    if variant is not None:
        cfg.update(variant.overrides())
    start_step = cfg["initial_optimizer_step"]
    order = schedule() if variant is None else variant.schedule()
    assert cfg["lr"] == 1e-4 and cfg["kv_window"] == 128 and cfg["batch"] == 8
    mem = f.make_memories(model, cfg).to(next(model.parameters()).device)
    mem.load_state_dict(ck["memory"], strict=True)
    opt = torch.optim.AdamW(
        mem.parameters(), lr=cfg["lr"], betas=tuple(cfg["betas"]), weight_decay=0.0
    )
    f.restore(opt, ck, start_step)
    atomic_json(out / "config.json", cfg)

    def probe(step, streak):
        f.check_steps(opt, start_step + step)
        result = {}
        counts = {}
        for key, rows in data.items():
            if key.startswith("train_"):
                continue
            if key.startswith("key_") and step % cfg["full_interval"] and step != steps:
                continue
            if key == "two" and step % (interval * 4) and step != steps:
                continue
            pred = j.first(model, mem, rows)
            counts[key] = sum(pred[r["example_id"]] == r["answer_id"] for r in rows)
            result[key] = pred
        streak = streak + 1 if step and counts["quiet"] == len(data["quiet"]) else 0
        groups = {}
        done = step == steps
        if step and (step % cfg.get("full_interval", interval * 4) == 0 or done):
            if cfg.get("probe_original"):
                result["original_first"] = j.first(model, mem, dev["single_fact"])
            result.update(
                f.run_panels(model, mem, tok, {"multi_fact": dev["multi_fact"]})
            )
            if getattr(variant, "words", None):
                result["generated"] = variant.words(model, mem, dev["multi_fact"])
            groups = result["scores"]["multi_fact"]["groups"]
            done = done or (
                variant is None
                and streak >= 3
                and counts["two"] == 240
                and groups["seen"]["both_correct"] >= 57
                and groups["unseen_pair"]["both_correct"] >= 28
            )
            if done and getattr(variant, "measure", None):
                result["logits"] = variant.measure(model, mem, dev["multi_fact"])
            if done:
                result["single_dev"] = f.run_panels(
                    model, mem, tok, {"single_fact": dev["single_fact"]}
                )
        if step:
            torch.save(
                dict(
                    config=cfg,
                    step=step,
                    memory=mem.state_dict(),
                    optimizer=opt.state_dict(),
                ),
                out / f"step-{step}.pt",
            )
        atomic_json(
            out / f"probe-{step}.json", dict(result, counts=counts, streak=streak)
        )
        progress(
            dict(
                step=step,
                phase="probe",
                diagnostic=counts,
                streak=streak,
                groups=groups,
            )
        )
        return streak, done

    streak, _ = probe(0, 0)
    with (out / "training.jsonl").open("x") as log:
        for i, (kind, indices) in enumerate(order, 1):
            rows = [data[kind][k] for k in indices]
            penalty = getattr(variant, "penalty", None) if kind == "train_two" else None
            stats = f.advance(
                model, mem, [{"questions": rows}], [(0, k) for k in range(8)], opt, cfg, penalty
            )
            row = dict(
                step=i,
                optimizer_step=start_step + i,
                kind=kind,
                indices=indices,
                **stats,
            )
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            if i == 1:
                progress(dict(phase="training", **row))
            if i % interval == 0 or i == steps:
                streak, done = probe(i, streak)
                if done:
                    break


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=2,
    memory=32768,
    timeout=720,
    retries=0,
    max_containers=1,
    volumes={"/artifacts": artifacts},
)
def train(source):
    return run_short(source, RUN, f.RUN, SHA, "filler-transfer", prepare)


def run_short(
    source, run_name, parent_run, parent_sha, parent_condition, build, variant=None
):
    start = time.monotonic()
    assert source == source_fingerprint(ROOT)
    out = Path("/artifacts/output") / run_name
    out.mkdir(exist_ok=False)
    parent_step = variant.overrides().get("parent_step", 480) if variant else 480
    path = Path("/artifacts/output") / parent_run / f"step-{parent_step}.pt"
    assert file_sha256(path) == parent_sha
    ck = torch.load(path, weights_only=True, map_location="cpu")
    assert ck["step"] == parent_step and ck["config"]["condition"] == parent_condition
    f.verify_inference_checkpoint(f.PARENT, ck["config"]["parent"]["sha256"])
    tok = f.Tokenizer.from_file(str(f.PARENT / "tokenizer.json"))
    dev = f.load_dev(Path("/dev-panels"))
    data = build(
        tok,
        json.loads(f.suite.checked(Path("/training-base.json"), "template")),
        dev,
    )
    model = f.load_model(
        str(f.PARENT), f.diagnostic_config(f.PARENT, 128), dtype=torch.float32
    )
    assert f.verify_backbone(model, f.PARENT) == ck["config"]["backbone"]
    info = dict(
        source=source,
        dev=f.suite.FROZEN["dev"],
        parent=parent_sha,
        tokenizer=file_sha256(f.PARENT / "tokenizer.json"),
    )

    def progress(row):
        row["elapsed"] = time.monotonic() - start
        atomic_json(out / "live.json", row)
        artifacts.commit()
        print(json.dumps(row), flush=True)

    limit = getattr(variant, "LIMIT", 720)
    ck["config"].update(source_sha256=source, train_limit=limit, hard_timeout=limit)
    fit(model.cuda().eval(), ck, data, dev, tok, out, progress, variant=variant)
    assert (
        file_sha256(path) == parent_sha
        and f.verify_backbone(model, f.PARENT) == ck["config"]["backbone"]
    )
    info.update(
        seconds=time.monotonic() - start,
        complete=True,
        files={p.name: file_sha256(p) for p in out.iterdir() if p.is_file()},
    )
    atomic_json(out / "summary.json", info)
    artifacts.commit()
    return info
