"""Joint single and two-fact replay with balanced filler exposure."""

import random
import sys
import modal
from scripts import modal_short_acquisition as base

f = base.f
ROOT = base.ROOT
artifacts = base.artifacts
source_fingerprint = base.source_fingerprint
file_sha256 = base.file_sha256
torch = base.torch
LOCAL = ROOT / "experiment_results/taal/106_joint_filler_2026-12-12"
NAME = "taal-joint-filler-dec12"
RUN = "joint-filler-50pc-dec12-v1"
SHA = "547d25ea51847743d8ea22fcd9b7a3645b7f916fd68a07d1f32296cfa838698d"
WORDS = ("quiet", *f.TRAIN)
app = modal.App(NAME, include_source=False)


def overrides():
    return dict(
        condition="joint-filler",
        parent_condition="short-acquisition",
        initial_optimizer_step=5160,
        warm_sha256=SHA,
        train_adjectives=list(WORDS),
        required=None,
    )


def prepare(tok, cs, dev):
    data = base.prepare(tok, cs, dev)
    for key, kind in [("quiet", "single"), ("two", "two")]:
        data["train_" + kind] = [
            dict(r, prompt_input_ids=f.replace(r["prompt_input_ids"], tok, w), filler=w)
            for w in WORDS
            for r in data[key]
        ]
    forbidden = {
        tuple(r["prompt_input_ids"])
        for r in data["small"] + data["large"] + dev["multi_fact"] + dev["single_fact"]
    }
    used = {
        tuple(r["prompt_input_ids"]) for r in data["train_single"] + data["train_two"]
    }
    assert len(used) == 7 * (48 + 240) and not used & forbidden
    return data


def schedule():
    rng = random.Random(106)

    def draws(n):
        return iter(
            [x for _ in range(n) for x in rng.sample([0, 0, 1, 2, 3, 4, 5, 6], 8)]
        )

    singles = [draws(5) for _ in range(48)]
    families = [draws(1) for _ in range(30)]
    for kind, idx in base.schedule():
        if kind == "quiet":
            yield "train_single", [i + 48 * next(singles[i]) for i in idx]
        else:
            w = next(families[idx[0] // 8])
            yield "train_two", [i + 240 * w for i in idx]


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
        source, RUN, base.RUN, SHA, "short-acquisition", prepare, sys.modules[__name__]
    )
