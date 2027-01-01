"""Four waves of six new words, with two passes over the original pairs."""

import sys
import random
from collections import defaultdict, Counter
import modal
from scripts import modal_vocab48 as ref

base, f, ROOT = ref.base, ref.f, ref.ROOT
artifacts, torch = ref.artifacts, ref.torch
file_sha256, source_fingerprint = ref.file_sha256, ref.source_fingerprint
words = ref.words
OLD, ADD = ref.OLD, ref.ADD
SHA = ref.SHA
LOCAL = ROOT / "experiment_results/taal/111_gradual48_2026-12-12"
NAME = "taal-gradual-48-dec12"
RUN = "gradual-six-double-replay-dec12-v1"
app = modal.App(NAME, include_source=False)
LIMIT = 960


def overrides():
    return dict(
        ref.overrides(),
        condition="gradual48",
        schedule_seed=111,
        wave_size=6,
        updates_per_wave=120,
        pair_counts_per_wave=[60, 18, 12],
        single_old_per_wave=144,
    )


def schedule():
    rng = random.Random(111)
    for j in range(120):
        batch = [("train_single", list(range(j * 8, j * 8 + 8)))]
        for k in range(3):
            start = 8 * (3 * j + k)
            batch.append(("train_two", list(range(start, start + 8))))
        rng.shuffle(batch)
        yield from batch


def prepare(tok, cs, dev):
    data = ref.prepare(tok, cs, dev)
    rng = random.Random(111)
    old = list(range(120))
    rng.shuffle(old)
    families = [data["train_two"][j : j + 8] for j in range(0, 2880, 8)]
    pairs = [tuple(x["answer"] for x in g[:2]) for g in families]
    singles = defaultdict(list)
    for r in data["train_single"]:
        singles[r["answer"]].append(r)
    for rows in singles.values():
        rng.shuffle(rows)
    train = []
    two = []
    used = Counter()
    for wave in range(4):
        fresh = ADD[6 * wave : 6 * wave + 6]
        active = ADD[: 6 * wave + 6]
        start = 60 * (wave % 2)
        replay = old[start : start + 60]
        rng.shuffle(replay)
        # Twelve mixed updates introduce new values. Six revisit the active vocabulary.
        mixed = []
        for w in fresh + fresh + rng.sample(active, 6):
            options = [i for i in range(240, 360) if pairs[i][1] == w]
            rng.shuffle(options)
            j = min(options, key=lambda i: used[i])
            used[j] += 1
            mixed.append(j)
        # Favor balanced exposure among eligible new-only pairs.
        counts = {w: 0 for w in active}
        new = []
        for _ in range(12):
            eligible = [i for i in range(120, 240) if set(pairs[i]) <= set(active)]
            rng.shuffle(eligible)
            j = min(eligible, key=lambda i: (used[i], sum(counts[w] for w in pairs[i])))
            used[j] += 1
            new.append(j)
            for w in pairs[j]:
                counts[w] += 1
        extra = mixed + new
        rng.shuffle(extra)
        for j in range(30):
            for i in (replay[2 * j], replay[2 * j + 1], extra[j]):
                two.extend(families[i])
        # Every new wave has dedicated single-fact practice plus cumulative review.
        targets = (
            OLD * 6
            + fresh * 8
            + active * (48 // len(active))
            + rng.sample(active, 48 % len(active))
        )
        assert len(targets) == 240
        rng.shuffle(targets)
        for w in targets:
            train.append(
                singles[w].pop(0)
                if singles[w]
                else rng.choice([r for r in data["train_single"] if r["answer"] == w])
            )
    data.update(train_two=two, train_single=train)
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
        source, RUN, ref.prior.RUN, SHA, "vocab24", prepare, sys.modules[__name__]
    )
