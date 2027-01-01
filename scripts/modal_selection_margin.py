"""Matched 48-word continuation with a hinge against the other supplied value."""

import sys
import modal
from scripts import modal_vocab48 as ref
from scripts import modal_query_margin

base, f, ROOT = ref.base, ref.f, ref.ROOT
artifacts, torch = ref.artifacts, ref.torch
file_sha256, source_fingerprint = ref.file_sha256, ref.source_fingerprint
words, schedule, measure = ref.words, ref.schedule, modal_query_margin.measure
OLD, ADD, SHA = ref.OLD, ref.ADD, ref.SHA
LOCAL = ROOT / "experiment_results/taal/113_selection_margin_2026-12-12"
NAME = "taal-selection-margin-dec12"
RUN = "vocabulary-48-selection-hinge-dec12-v1"
LIMIT = 1080
app = modal.App(NAME, include_source=False)


def overrides():
    return dict(
        ref.overrides(),
        condition="selection-margin",
        hinge_weight=0.25,
        hinge_margin=2.0,
        objective="first-answer-token NLL plus two-fact partner hinge",
    )


def prepare(tok, cs, dev):
    data = ref.prepare(tok, cs, dev)
    for kind, ix in schedule():
        if kind != "train_two":
            continue
        rows = [data[kind][j] for j in ix]
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            x, y = a["prompt_input_ids"], b["prompt_input_ids"]
            assert [j for j, (u, v) in enumerate(zip(x, y, strict=True)) if u != v] == [
                229,
                246,
            ]
            assert a["answer_id"] != b["answer_id"]
            for row in (a, b):
                prompt = row["prompt_input_ids"]
                key = prompt[229]
                assert prompt[246] == key
                assert [prompt[pos + 3] for pos in (31, 48) if prompt[pos] == key] == [
                    row["answer_id"]
                ]
    return data


def penalty(logits, targets, cfg):
    assert cfg["microbatch"] % 2 == 0
    partner = targets.reshape(-1, 2).flip(1).flatten()
    i = torch.arange(len(targets), device=targets.device)
    return torch.relu(cfg["hinge_margin"] - logits[i, targets] + logits[i, partner])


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
