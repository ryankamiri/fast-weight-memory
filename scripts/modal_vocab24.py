"""Balanced familiar and added answer words on fixed record keys."""

import random
import sys
from collections import Counter
import modal
from scripts import modal_replay_balance as prior
from scripts.modal_key_transfer import SHA
from architectures.taal.qwen.head_memory import hidden

base, f, ROOT = prior.base, prior.f, prior.ROOT
artifacts, torch = prior.artifacts, prior.torch
file_sha256, source_fingerprint = prior.file_sha256, prior.source_fingerprint
LOCAL = ROOT / "experiment_results/taal/109_vocab24_2026-12-12"
NAME = "taal-vocabulary-24-dec12"
RUN = "balanced-vocabulary-24-dec12-v1"
LIMIT = 960
app = modal.App(NAME, include_source=False)
OLD = f.suite.OLD + f.suite.NEW
ADD = "apple glass stone paper moon sun earth black white orange iron steel".split()


def overrides():
    return dict(
        prior.overrides(),
        condition="vocab24",
        parent_condition="replay-balance",
        parent_step=360,
        initial_optimizer_step=5760,
        warm_sha256=SHA,
        answer_vocab=OLD + ADD,
        schedule_seed=109,
        parent_sha256=SHA,
    )


def schedule():
    rng = random.Random(109)
    for block in range(4):
        pools = [
            list(range(30)),
            list(range(30, 60)),
            list(range(60 + 30 * (block % 2), 90 + 30 * (block % 2))),
        ]
        for pool in pools:
            rng.shuffle(pool)
        for i in range(30):
            batch = [("train_single", [block * 240 + 8 * i + j for j in range(8)])]
            for pool in pools:
                start = 8 * (block * 120 + pool[i])
                batch.append(("train_two", list(range(start, start + 8))))
            rng.shuffle(batch)
            yield from batch


def prepare(tok, cs, dev):
    data = prior.prepare(tok, cs, dev)
    ids = {}
    for word in OLD + ADD:
        (ids[word],) = tok.encode(" " + word, add_special_tokens=False).ids
    mapping = dict(zip(OLD, ADD))

    def change(r, sub, tag):
        prompt = r["prompt_input_ids"].copy()
        for pos in [r["position"]] if "position" in r else [34, 51]:
            value = tok.decode([prompt[pos]]).strip()
            prompt[pos] = ids[sub.get(value, value)]
        answer = sub.get(r["answer"], r["answer"])
        text = tok.decode(prompt)
        key = tok.decode([prompt[229]])
        assert f"RECORDPROBE00{key} is: {answer}." in text
        assert tok.encode(text, add_special_tokens=False).ids == prompt
        out = dict(
            r,
            prompt_input_ids=prompt,
            answer=answer,
            answer_id=ids[answer],
            example_id=tag + "-" + r["example_id"],
        )
        out.pop("control", None)
        return out

    groups = [data["two"][i : i + 8] for i in range(0, 240, 8)]
    # Replace three disjoint edges among the six overrepresented words.
    # Preserve both splits' seen pairs and exclude all reserved edges.
    for i, new in [
        (1, ("cedar", "castle")),
        (3, ("blue", "red")),
        (5, ("gold", "silver")),
    ]:
        sub = dict(zip([q["answer"] for q in groups[i][:2]], new))
        groups[i] = [change(r, sub, "regular") for r in groups[i]]
    families = [(g, {}) for g in groups] + [(g, mapping) for g in groups]
    for offset in range(5):
        for j, w in enumerate(OLD):
            families.append(
                (
                    groups[0],
                    dict(
                        zip(
                            [q["answer"] for q in groups[0][:2]],
                            [w, ADD[(j + offset) % 12]],
                        )
                    ),
                )
            )
    pairs = [
        tuple(sub.get(q["answer"], q["answer"]) for q in g[:2]) for g, sub in families
    ]
    f.suite.check_training(pairs)
    for split in ("dev", "test"):
        assert set(map(frozenset, f.suite.pairs(split)["seen"])) <= set(
            map(frozenset, pairs)
        )
    assert len(set(map(frozenset, pairs))) == 120

    assert set(Counter(w for pair in pairs for w in pair).values()) == {10}
    rng = random.Random(109)
    adjectives = prior.prior.WORDS

    def fill(r, w):
        return dict(
            r, prompt_input_ids=f.replace(r["prompt_input_ids"], tok, w), filler=w
        )

    two = []
    base_rows = [
        [change(r, sub, str(j)) for r in g] for j, (g, sub) in enumerate(families)
    ]
    for block in range(4):
        for g in base_rows:
            w = rng.choice(("quiet", *adjectives))
            two.extend(fill(r, w) for r in g)
    singles = [
        change(r, sub, str(j))
        for r in data["quiet"]
        for j, sub in enumerate(({}, mapping))
    ]
    train = []
    for _ in range(10):
        train.extend(
            fill(r, rng.choice(("quiet", *adjectives))) for r in rng.sample(singles, 96)
        )
    data.update(train_two=two, train_single=train)
    data["added_single"] = [change(r, mapping, "added") for r in data["small"]]
    data["added_pairs"] = [fill(r, "small") for g in base_rows[30:60] for r in g]
    forbidden = {tuple(r["prompt_input_ids"]) for rows in dev.values() for r in rows}
    assert all(tuple(r["prompt_input_ids"]) not in forbidden for r in two + train)
    return data


@torch.inference_mode()
def words(model, mem, rows):
    out = {}
    eos = model.config.eos_token_id
    stops = set(eos if isinstance(eos, list) else [eos])
    for i in range(0, len(rows), 16):
        batch = rows[i : i + 16]
        ids = torch.tensor(
            [r["prompt_input_ids"] for r in batch],
            device=next(model.parameters()).device,
        )
        for r in batch:
            out[r["example_id"]] = []
        for _ in range(4):
            logits = model.lm_head(hidden(model, mem, ids, 128)[:, -1])
            assert torch.isfinite(logits).all()
            next_ids = logits.argmax(-1)
            for r, t in zip(batch, next_ids.tolist()):
                ans = out[r["example_id"]]
                if not ans or ans[-1] not in stops:
                    ans.append(t)
            ids = torch.cat([ids, next_ids[:, None]], 1)
    return out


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
