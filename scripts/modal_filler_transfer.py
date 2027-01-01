"""Controlled, one-token filler augmentation on stage 30."""

import copy
import json
import random
import time
from pathlib import Path

import modal
import torch
from tokenizers import Tokenizer

from scripts.modal_partner_dev import (
    EXPECTED,
    PARENT,
    STAGES,
    ROOT,
    dev_image,
    load_dev,
    run_panels,
    verify_inference_checkpoint,
    verify_backbone,
    load_model,
    diagnostic_config,
    source_fingerprint,
    file_sha256,
    make_memories,
    artifacts,
    suite,
)
from scripts.modal_balanced_partners import panels
from scripts.modal_pair_interference import restore, check_steps
from scripts.modal_qwen_heads import advance
from evaluation.storage import atomic_json

NAME = "taal-filler-transfer-stage30-dec12"
LOCAL = ROOT / "experiment_results/taal/103_filler_transfer_2026-12-12"
RUN = "stage30-filler-transfer-dec12-v1"
TRAIN = ("bright", "dark", "warm", "cold", "clean", "wide")
app = modal.App(NAME, include_source=False)
image = dev_image.add_local_file(suite.TEMPLATE, "/training-base.json")


def replace(ids, tok, word):
    original = tok.decode(ids)
    text = original.replace(" quiet room", f" {word} room", 1)
    changed = tok.encode(text, add_special_tokens=False).ids
    assert len(changed) == len(ids) == 253
    assert [i for i, (a, b) in enumerate(zip(ids, changed)) if a != b] == (
        [] if word == "quiet" else [57]
    )
    return changed


def prepare(tok, cs, dev):
    train = panels(cs, 30)["train"]
    suite.check_training([[q["answer"] for q in c["questions"]] for c in train])
    data = {}
    excluded = {tuple(r["prompt_input_ids"]) for r in dev["multi_fact"]}
    for word in ("quiet", *TRAIN):
        rows = copy.deepcopy(train)
        for c in rows:
            for q in c["questions"]:
                ids = replace(q["prompt_input_ids"], tok, word)
                assert tuple(ids) not in excluded
                q["prompt_input_ids"] = ids
            c["prefix_ids"] = c["questions"][0]["prompt_input_ids"][:216]
        data[word] = rows
    assert (
        len(
            {
                tuple(q["prompt_input_ids"])
                for rows in data.values()
                for c in rows
                for q in c["questions"]
            }
        )
        == 7 * 240
    )
    by_ids = {
        tuple(q["prompt_input_ids"]): q["answer_id"] for c in cs for q in c["questions"]
    }
    quiet = []
    for r in dev["multi_fact"]:
        if r["group"] in ("seen", "unseen_pair") and r["family"].endswith("-small"):
            ids = r["prompt_input_ids"].copy()
            (ids[57],) = tok.encode(" quiet", add_special_tokens=False).ids
            assert (
                by_ids[tuple(ids)] == r["answer_id"]
                and replace(ids, tok, "small") == r["prompt_input_ids"]
            )
            quiet.append(
                dict(
                    r,
                    prompt_input_ids=ids,
                    example_id=r["example_id"].replace("-small-", "-quiet-"),
                    family=r["family"].replace("-small", "-quiet"),
                    history=r["history"].replace("-small-", "-quiet-"),
                )
            )
    assert len(quiet) == 128
    return data, quiet


def schedule():
    rng = random.Random(42)
    order = []
    for _ in range(2):
        words = ["quiet", "quiet", *TRAIN]
        permutations = [rng.sample(words, 8) for _ in range(30)]
        for ep in range(8):
            order.extend((i, permutations[i][ep]) for i in rng.sample(range(30), 30))
    return order


def continuation(model, ck, train, quiet, dev, tok, out, order, progress):
    cfg = dict(
        ck["config"],
        condition="filler-transfer",
        initial_optimizer_step=4200,
        parent_condition="balanced",
        parent_step=624,
        warm_sha256=EXPECTED[30][1],
        steps=len(order),
        stages=[30],
        max_passes=16,
        probe_every=8,
        required=None,
        train_adjectives=list(TRAIN),
    )
    assert cfg["arm"] == "shared" and cfg["lr"] == 1e-4 and cfg["kv_window"] == 128
    mem = make_memories(model, cfg).to(next(model.parameters()).device)
    mem.load_state_dict(ck["memory"], strict=True)
    opt = torch.optim.AdamW(
        mem.parameters(), lr=cfg["lr"], betas=tuple(cfg["betas"]), weight_decay=0.0
    )
    restore(opt, ck, 4200)
    atomic_json(out / "config.json", cfg)
    items = [(i, j) for i in range(4) for j in (0, 1)]

    def probe(step):
        check_steps(opt, 4200 + step)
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
        selected = dev if step == len(order) else {"multi_fact": dev["multi_fact"]}
        result = run_panels(model, mem, tok, selected)
        result["quiet"] = run_panels(model, mem, tok, {"multi_fact": quiet})
        atomic_json(out / f"probe-{step}.json", result)
        progress(
            dict(
                step=step,
                phase="probe",
                groups=result["scores"]["multi_fact"]["groups"],
            )
        )

    probe(0)
    with (out / "training.jsonl").open("x") as log:
        for step, (i, word) in enumerate(order, 1):
            rows = train[word][4 * i : 4 * i + 4]
            assert len({c["family"] for c in rows}) == 1
            stats = advance(model, mem, rows, items, opt, cfg)
            row = dict(
                step=step,
                optimizer_step=4200 + step,
                word=word,
                pair=i,
                family=rows[0]["family"],
                **stats,
            )
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            if step == 1 or step % 60 == 0:
                progress(dict(phase="training", **row))
            if step in (len(order) // 2, len(order)):
                probe(step)


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=2,
    memory=32768,
    timeout=1200,
    retries=0,
    max_containers=1,
    volumes={"/artifacts": artifacts},
)
def train(source):
    start = time.monotonic()
    assert source == source_fingerprint(ROOT)
    out = Path("/artifacts/output") / RUN
    out.mkdir(exist_ok=False)
    path = STAGES / "stage-30.pt"
    assert file_sha256(path) == EXPECTED[30][1]
    ck = torch.load(path, weights_only=True, map_location="cpu")
    assert ck["step"] == 624 and ck["config"]["condition"] == "balanced"
    verify_inference_checkpoint(PARENT, ck["config"]["parent"]["sha256"])
    tok = Tokenizer.from_file(str(PARENT / "tokenizer.json"))
    dev = load_dev(Path("/dev-panels"))
    data, quiet = prepare(
        tok, json.loads(suite.checked(Path("/training-base.json"), "template")), dev
    )
    model = load_model(str(PARENT), diagnostic_config(PARENT, 128), dtype=torch.float32)
    assert verify_backbone(model, PARENT) == ck["config"]["backbone"]
    info = dict(
        source=source,
        dev=suite.FROZEN["dev"],
        parent=EXPECTED[30][1],
        tokenizer=file_sha256(PARENT / "tokenizer.json"),
    )

    def progress(row):
        row["elapsed"] = time.monotonic() - start
        atomic_json(out / "live.json", row)
        artifacts.commit()
        print(json.dumps(row), flush=True)

    ck["config"].update(source_sha256=source, train_limit=1200, hard_timeout=1200)
    continuation(
        model.cuda().eval(), ck, data, quiet, dev, tok, out, schedule(), progress
    )
    assert (
        file_sha256(path) == EXPECTED[30][1]
        and verify_backbone(model, PARENT) == ck["config"]["backbone"]
    )
    info.update(
        seconds=time.monotonic() - start,
        complete=True,
        files={p.name: file_sha256(p) for p in out.iterdir() if p.is_file()},
    )
    atomic_json(out / "summary.json", info)
    artifacts.commit()
    return info
