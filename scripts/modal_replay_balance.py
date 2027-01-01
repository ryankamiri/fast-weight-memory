"""Shift to three two-fact updates per single from the joint filler midpoint."""

import random
import sys
import modal
from scripts import modal_joint_filler as prior

base = prior.base
f = prior.f
ROOT = prior.ROOT
artifacts = prior.artifacts
source_fingerprint = prior.source_fingerprint
file_sha256 = prior.file_sha256
torch = prior.torch
prepare = prior.prepare
LOCAL = ROOT / "experiment_results/taal/107_replay_balance_2026-12-12"
NAME = "taal-replay-balance-dec12"
RUN = "two-fact-replay-75pc-dec12-v1"
SHA = "cd5e284b1c1456091ac6fb057f5033d7b9b2013ce48be00ec2bc6f1e74296488"
app = modal.App(NAME, include_source=False)


def overrides():
    return dict(
        prior.overrides(),
        condition="replay-balance",
        parent_condition="joint-filler",
        parent_step=240,
        initial_optimizer_step=5400,
        warm_sha256=SHA,
        single_fraction=0.25,
        full_interval=120,
        probe_original=True,
    )


def schedule():
    rng = random.Random(107)
    tail = list(prior.schedule())[240:]
    singles = [r for r in tail if r[0] == "train_single"]
    doubles = [r for r in tail if r[0] == "train_two"]
    draws = [rng.sample([0, 0, 1, 2, 3, 4, 5, 6], 8) for _ in range(30)]
    for epoch in range(8):
        for p in rng.sample(range(30), 30):
            start = 240 * draws[p][epoch] + 8 * p
            doubles.append(("train_two", list(range(start, start + 8))))
    assert len(doubles) == 360 and len(singles) == 120
    for i, s in enumerate(singles):
        block = doubles[3 * i : 3 * i + 3]
        block.insert(rng.randrange(4), s)
        yield from block


@app.function(
    image=base.image,
    gpu="A100-40GB",
    cpu=2,
    memory=32768,
    timeout=720,
    retries=0,
    max_containers=1,
    volumes={"/artifacts": artifacts},
)
def train(source):
    return base.run_short(
        source, RUN, prior.RUN, SHA, "joint-filler", prepare, sys.modules[__name__]
    )
