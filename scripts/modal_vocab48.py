"""Replay 24 words, add 24, and train on 360 distinct pairs."""

from collections import Counter
import random
import sys
import modal
from scripts import modal_vocab24 as prior

base, f, ROOT = prior.base, prior.f, prior.ROOT
artifacts, torch = prior.artifacts, prior.torch
file_sha256, source_fingerprint = prior.file_sha256, prior.source_fingerprint
words = prior.words
LOCAL = ROOT / "experiment_results/taal/110_vocab48_2026-12-12"
NAME = "taal-vocabulary-48-dec12"
RUN = "balanced-vocabulary-48-dec12-v1"
SHA = "60d7a2eb393f01073de106b02881a399fa0b2ea1671f61351de09377946705b5"
LIMIT = 960
app = modal.App(NAME, include_source=False)
OLD = prior.OLD + prior.ADD
ADD = "ocean lake river mountain sand garden rose tree leaf wood bird horse cat dog fish tiger yellow purple pink music clock train car plane".split()


def overrides():
    return dict(
        prior.overrides(),
        condition="vocab48",
        parent_condition="vocab24",
        initial_optimizer_step=6120,
        warm_sha256=SHA,
        parent_sha256=SHA,
        answer_vocab=OLD + ADD,
        schedule_seed=110,
    )


def schedule():
    rng = random.Random(110)
    pools = [rng.sample(range(i, i + 120), 120) for i in (0, 120, 240)]
    for j in range(120):
        batch = [("train_single", list(range(8 * j, 8 * j + 8)))]
        for p in pools:
            start = 8 * p[j]
            batch.append(("train_two", list(range(start, start + 8))))
        rng.shuffle(batch)
        yield from batch


def prepare(tok, cs, dev):
    data = prior.prepare(tok, cs, dev)
    ids = {}
    for w in OLD + ADD:
        (ids[w],) = tok.encode(" " + w, add_special_tokens=False).ids
    assert len(set(ids.values())) == 48
    replay = list(
        dict.fromkeys(
            tuple(q["answer"] for q in data["train_two"][j : j + 2])
            for j in range(0, len(data["train_two"]), 8)
        )
    )
    assert len(replay) == 120
    mapping = dict(zip(OLD, ADD))
    added = [(mapping[a], mapping[b]) for a, b in replay]
    mixed = [(w, ADD[(j + i) % 24]) for i in range(5) for j, w in enumerate(OLD)]
    pairs = replay + added + mixed
    f.suite.check_training(pairs)
    assert len(set(map(frozenset, pairs))) == 360
    assert set(Counter(w for p in pairs for w in p).values()) == {15}
    rng = random.Random(110)

    def filler():
        return rng.choice(("quiet", *prior.prior.prior.WORDS))

    def convert(row, sub, w, tag):
        prompt = row["prompt_input_ids"].copy()
        for pos in [row["position"]] if "position" in row else [34, 51]:
            prompt[pos] = ids[sub[tok.decode([prompt[pos]]).strip()]]
        prompt = f.replace(prompt, tok, w)
        answer = sub[row["answer"]]
        key = tok.decode([prompt[229]])
        assert f"RECORDPROBE00{key} is: {answer}." in tok.decode(prompt)
        out = dict(
            row,
            answer=answer,
            answer_id=ids[answer],
            prompt_input_ids=prompt,
            filler=w,
            example_id=f"{tag}-{row['example_id']}",
        )
        out.pop("control", None)
        return out

    template = data["two"][:8]

    def family(j, w):
        sub = dict(zip([r["answer"] for r in template[:2]], pairs[j]))
        return [convert(r, sub, w, j) for r in template]

    data["train_two"] = [r for j in range(360) for r in family(j, filler())]
    templates = [r for r in data["quiet"] if r["answer"] == prior.OLD[0]]

    def single(r, w, adj):
        return convert(r, {r["answer"]: w}, adj, w)

    singles = [(r, w) for w in OLD + ADD for r in templates]
    assert len(singles) == 192
    data["train_single"] = [
        single(r, w, filler()) for _ in range(5) for r, w in rng.sample(singles, 192)
    ]
    data["added_single"] = [single(r, w, "small") for r, w in singles if w in ADD]
    # Two partners per new word, with a held-out filler.
    probe = [
        j
        for j, (a, b) in enumerate(pairs)
        if a in ADD[:12]
        and b in ADD[12:]
        and (ADD.index(b) - ADD.index(a)) % 12 in (0, 1)
    ]
    data["added_pairs"] = [r for j in probe for r in family(j, "small")]
    assert Counter(r["answer"] for r in data["added_pairs"]) == {w: 8 for w in ADD}
    forbidden = {tuple(r["prompt_input_ids"]) for rows in dev.values() for r in rows}
    assert all(
        tuple(r["prompt_input_ids"]) not in forbidden
        for k in ("train_single", "train_two")
        for r in data[k]
    )
    return data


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
        source, RUN, prior.RUN, SHA, "vocab24", prepare, sys.modules[__name__]
    )
