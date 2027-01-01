"""Stage 30 joint retrieval, gated by a matched single-fact diagnostic."""

import json
import random
import time
from pathlib import Path

import modal
import torch

from scripts import modal_filler_transfer as f
from evaluation.storage import atomic_json, file_sha256

NAME = "taal-joint-retrieval-dec12"
RUN = "joint-stage30-dev-dec12-v1"
LOCAL = f.ROOT / "experiment_results/taal/104_joint_retrieval_2026-12-12"
SHA = "3f6aee0186e7480e9fa4780e3fdf61aafdfef9fbe47156bb9624b4f75a76f7c4"
SINGLE_SHA = "8f4966819ba89b19d25e881b894da19714f99503acb19e57eb735cd7edee8cfd"
artifacts = f.artifacts
source_fingerprint = f.source_fingerprint
ROOT = f.ROOT
app = modal.App(NAME, include_source=False)
image = f.image.add_local_file(f.suite.SINGLE / "train.jsonl", "/single-train.jsonl")


def matched(tok, train, word):
    neutral = tok.encode(
        "A person sits beside the table and opens a book. Nothing else happens in here.\n",
        add_special_tokens=False,
    ).ids
    assert len(neutral) == 17
    result = {}
    for c in train["quiet"]:
        for j, q in enumerate(c["questions"]):
            pos = c["fact_spans"][j][0]
            key = (q["answer"], j, pos)
            if key in result:
                continue
            ids = f.replace(q["prompt_input_ids"], tok, word)
            start = c["fact_spans"][1 - j][0] - 15
            single = ids.copy()
            single[start : start + 17] = neutral
            assert single[pos] == q["answer_id"] and len(single) == 253
            text = tok.decode(single)
            assert (
                text.count("One of the special magic words") == 1
                and text.count(c["key_names"][j]) == 3
            )
            assert (
                c["key_names"][1 - j] not in text
                and tok.encode(text, add_special_tokens=False).ids == single
            )
            result[key] = dict(
                q,
                example_id=f"{word}-{j}-{pos}-{q['answer']}",
                word=word,
                position=pos,
                prompt_input_ids=single,
                control=ids,
            )
    assert len(result) == 48
    return list(result.values())


def prepare(tok, cs, dev, path):
    train, _ = f.prepare(tok, cs, dev)
    assert file_sha256(path) == SINGLE_SHA
    single = list(map(json.loads, path.read_text().splitlines()))
    assert len(single) == 128
    families = []
    for i in range(0, 128, 4):
        group = single[i : i + 4]
        assert (
            len({r["group_id"] for r in group})
            == len({len(r["prompt_input_ids"]) for r in group})
            == 1
        )
        for r in group:
            (r["answer_id"],) = tok.encode(
                " " + r["answer"], add_special_tokens=False
            ).ids
            assert (
                tok.encode(r["prompt"], add_special_tokens=False).ids
                == r["prompt_input_ids"]
            )
            assert (
                r["answer"] in f.suite.OLD + f.suite.NEW
                and r["metadata"]["beyond_kv128"]
            )
        families.append(group)
    aux = [r for w in f.TRAIN[:4] for r in matched(tok, train, w)]
    diag = [r for w in ("quiet", "small", "large") for r in matched(tok, train, w)]
    forbidden = {
        tuple(r["prompt_input_ids"])
        for r in diag + dev["single_fact"] + dev["multi_fact"]
    }
    assert not any(tuple(r["prompt_input_ids"]) in forbidden for r in single + aux)
    return train, families, aux, diag


def schedule(bridge):
    rng = random.Random(104)
    singles = []
    for _ in range(8):
        a = rng.sample(range(32), 32)
        singles.extend(("original", a[i : i + 2]) for i in range(0, 32, 2))
    singles = singles[: 96 if bridge else 120]
    if bridge:
        a = rng.sample(range(192), 192)
        singles.extend(("matched", a[i : i + 8]) for i in range(0, 192, 8))
    rng.shuffle(singles)
    multi = iter(f.schedule()[:360])
    for s in singles:
        block = [("two", next(multi)) for _ in range(3)] + [s]
        rng.shuffle(block)
        yield from block


def batch(data, kind, arg):
    train, families, aux, _ = data
    if kind == "two":
        i, word = arg
        rows = train[word][4 * i : 4 * i + 4]
        return [q for c in rows for q in c["questions"]]
    if kind == "matched":
        return [aux[i] for i in arg]
    return [r for i in arg for r in families[i]]


def first(model, mem, rows):
    pred = f.suite.predict(model, mem, [dict(r, history="query") for r in rows])
    return {r["example_id"]: pred[r["example_id"]][0] for r in rows}


def fit(model, ck, data, dev, tok, out, progress, steps=480, interval=120):
    cfg = dict(
        ck["config"],
        condition="joint",
        initial_optimizer_step=4680,
        parent_step=480,
        parent_condition="filler-transfer",
        warm_sha256=SHA,
        steps=steps,
        probe_every=interval,
        max_passes=None,
        train_limit=1200,
        hard_timeout=1200,
    )
    mem = f.make_memories(model, cfg).to(next(model.parameters()).device)
    mem.load_state_dict(ck["memory"], strict=True)
    opt = torch.optim.AdamW(
        mem.parameters(), lr=cfg["lr"], betas=tuple(cfg["betas"]), weight_decay=0.0
    )
    f.restore(opt, ck, 4680)
    diag = data[-1]
    controls = [dict(r, prompt_input_ids=r["control"]) for r in diag]

    def probe(step):
        f.check_steps(opt, 4680 + step)
        singles = first(model, mem, diag)
        control = first(model, mem, controls)

        def hits(pred, group):
            return sum(pred[r["example_id"]] == r["answer_id"] for r in group)

        summary = {
            w: [
                hits(pred, [r for r in diag if r["word"] == w])
                for pred in (control, singles)
            ]
            for w in ("quiet", "small", "large")
        }
        orig = first(model, mem, dev["single_fact"])
        full = step % (2 * interval) == 0 or step == steps
        rows = dev["multi_fact"]
        if not full:
            rows = [
                r
                for r in rows
                if r["group"] in ("seen", "unseen_pair")
                and r["family"].endswith("-small")
            ]
        selected = dev if step == steps else {"multi_fact": rows}
        res = f.run_panels(model, mem, tok, selected)
        if step == steps:
            assert all(
                res["single_fact-predictions"][k][0] == v for k, v in orig.items()
            )
        res.update(singles=singles, control=control, diag=summary, original=orig)
        atomic_json(out / f"probe-{step}.json", res)
        progress(
            dict(
                phase="probe",
                step=step,
                diagnostic=summary,
                orig=hits(orig, dev["single_fact"]),
                groups=res["scores"]["multi_fact"]["groups"],
            )
        )
        return sum(summary[w][1] for w in ("small", "large")) < 0.8 * 96

    bridge = probe(0)
    cfg["bridge"] = bridge
    atomic_json(out / "config.json", cfg)
    with (out / "training.jsonl").open("x") as log:
        for i, (kind, arg) in enumerate(schedule(bridge), 1):
            rows = batch(data, kind, arg)
            assert len(rows) == 8
            stats = f.advance(
                model, mem, [{"questions": rows}], [(0, j) for j in range(8)], opt, cfg
            )
            row = dict(step=i, optimizer_step=4680 + i, kind=kind, arg=arg, **stats)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            if i == 1 or i % 60 == 0:
                progress(dict(phase="training", **row))
            if i % interval == 0:
                torch.save(
                    dict(
                        config=cfg,
                        step=i,
                        memory=mem.state_dict(),
                        optimizer=opt.state_dict(),
                    ),
                    out / f"step-{i}.pt",
                )
                probe(i)
            if i == steps:
                break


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
    path = Path("/artifacts/output") / f.RUN / "step-480.pt"
    assert file_sha256(path) == SHA
    ck = torch.load(path, weights_only=True, map_location="cpu")
    assert ck["step"] == 480 and ck["config"]["condition"] == "filler-transfer"
    f.verify_inference_checkpoint(f.PARENT, ck["config"]["parent"]["sha256"])
    tok = f.Tokenizer.from_file(str(f.PARENT / "tokenizer.json"))
    dev = f.load_dev(Path("/dev-panels"))
    data = prepare(
        tok,
        json.loads(f.suite.checked(Path("/training-base.json"), "template")),
        dev,
        Path("/single-train.jsonl"),
    )
    model = f.load_model(
        str(f.PARENT), f.diagnostic_config(f.PARENT, 128), dtype=torch.float32
    )
    assert f.verify_backbone(model, f.PARENT) == ck["config"]["backbone"]
    info = dict(
        source=source,
        dev=f.suite.FROZEN["dev"],
        parent=SHA,
        tokenizer=file_sha256(f.PARENT / "tokenizer.json"),
    )

    def progress(row):
        row["elapsed"] = time.monotonic() - start
        atomic_json(out / "live.json", row)
        artifacts.commit()
        print(json.dumps(row), flush=True)

    ck["config"].update(source_sha256=source, train_limit=1200, hard_timeout=1200)
    fit(model.cuda().eval(), ck, data, dev, tok, out, progress)
    assert (
        file_sha256(path) == SHA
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
