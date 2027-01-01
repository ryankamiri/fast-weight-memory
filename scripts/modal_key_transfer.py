"""Counterbalanced record-key transfer with fixed prompt length and query positions."""

import random
import re
import sys
import modal
from scripts import modal_replay_balance as prior

base = prior.base
f = prior.f
ROOT = prior.ROOT
artifacts = prior.artifacts
source_fingerprint = prior.source_fingerprint
file_sha256 = prior.file_sha256
torch = prior.torch
LOCAL = ROOT / "experiment_results/taal/108_key_transfer_2026-12-12"
NAME = "taal-key-transfer-dec12"
RUN = "key-transfer-four-edges-dec12-v1"
SHA = "2ed2c3f6d6879676dcd44623ef9a1ce950985bdf20b61c02d54ab9c6f20b6959"
LIMIT = 840
EDGES = ("AB", "AC", "BD", "CD")
PROBES = ("AB", "CD", "AD", "BC", "EF", "GH")
app = modal.App(NAME, include_source=False)


def overrides():
    return dict(
        prior.overrides(),
        condition="key-transfer",
        parent_condition="replay-balance",
        parent_step=360,
        initial_optimizer_step=5760,
        warm_sha256=SHA,
        train_edges=list(EDGES),
        probe_edges=list(PROBES),
    )


def rename(tok, row, edge):
    old = row["prompt_input_ids"]
    text = tok.decode(old)
    prefix = "RECORDPROBE00"
    target = re.sub(
        prefix + r"([AB])", lambda match: prefix + edge["AB".index(match[1])], text
    )
    ids = tok.encode(target, add_special_tokens=False).ids
    assert len(ids) == len(old) == 253
    query = edge[old[229] - 32]
    assert target.count(prefix + query) == 3 and ids[229] == ids[246] == ord(query) - 33
    assert f"{prefix}{query} is: {row['answer']}." in target
    assert all(
        x == y or i in (31, 48, 229, 246) for i, (x, y) in enumerate(zip(old, ids))
    )
    return dict(
        row, example_id=edge + "-" + row["example_id"], prompt_input_ids=ids, edge=edge
    )


def prepare(tok, cs, dev):
    data = prior.prepare(tok, cs, dev)
    # Single facts have only one key. Cyclic shifts map either A or B to every A-D.
    for kind, edges in [
        ("train_single", ("AB", "BC", "CD", "DA")),
        ("train_two", EDGES),
    ]:
        original = data[kind]
        data[kind] = [rename(tok, r, p) for p in edges for r in original]
    rows = []
    for group in ("seen", "unseen_pair"):
        pool = [r for r in dev["multi_fact"] if r["group"] == group]
        for i in range(8):
            start = i * 16 + (i % 2) * 8
            rows += pool[start : start + 8]
    assert len(rows) == 128 and len({r["family"] for r in rows}) == 16
    singles = data["small"] + data["large"]
    for edge in PROBES:
        data["key_" + edge] = [rename(tok, r, edge) for r in rows]
    for edge in ("CD", "EF", "GH"):
        data["key_single_" + edge] = [rename(tok, r, edge) for r in singles]
    train = {
        tuple(r["prompt_input_ids"])
        for k, v in data.items()
        if k.startswith("train_")
        for r in v
    }
    assert all(
        tuple(r["prompt_input_ids"]) not in train
        for k, v in data.items()
        if k.startswith("key_")
        for r in v
    )
    return data


def schedule():
    rng = random.Random(108)

    def draws(n):
        return iter([x for _ in range(n) for x in rng.sample(range(4), 4)])

    singles = [draws(5) for _ in range(48)]
    pairs = [draws(3) for _ in range(30)]
    for k, ix in prior.schedule():
        if k == "train_single":
            yield k, [i + 336 * next(singles[i % 48]) for i in ix]
        else:
            edge = next(pairs[(ix[0] % 240) // 8])
            yield k, [i + 1680 * edge for i in ix]


@app.function(
    image=base.image,
    gpu="A100-40GB",
    cpu=2,
    memory=32768,
    timeout=LIMIT,
    retries=0,
    max_containers=1,
    volumes={"/artifacts": artifacts},
)
def train(source):
    return base.run_short(
        source, RUN, prior.RUN, SHA, "replay-balance", prepare, sys.modules[__name__]
    )
