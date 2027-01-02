"""Exercise each retrieval schedule and resume its first four optimizer steps."""

import json
from collections import Counter
from itertools import chain

import pytest
import torch
from jaxtyping import Float, Int

from scripts import (
    modal_gradual48,
    modal_joint_filler,
    modal_key_transfer,
    modal_replay_balance,
    modal_selection_margin,
    modal_short_acquisition,
    modal_vocab24,
    modal_vocab48,
)
from tests.experiments.test_qwen_heads import fixture


def prepare(worker):
    f = worker.f
    tok = f.Tokenizer.from_file(
        str(f.suite.RESULTS / "79_independent_reader_2026-12-11/tokenizer/tokenizer.json")
    )
    dev = f.load_dev(f.ROOT / "output/retrieval-suite-v1/dev")
    data = worker.prepare(tok, json.loads(f.suite.checked(f.suite.TEMPLATE, "template")), dev)
    order = list(worker.schedule())
    assert len(order) == 480
    return tok, dev, data, order


def check_mixture(order):
    for i in range(0, len(order), 4):
        assert Counter(k for k, _ in order[i : i + 4]) == {"train_single": 1, "train_two": 3}


def check_vocabulary(data, order, size):
    for kind, total in (("train_two", 2880), ("train_single", 960)):
        hits = Counter(data[k][i]["answer"] for k, indices in order if k == kind for i in indices)
        assert len(hits) == size
        assert set(hits.values()) == {total // size}


def check_resume(worker, inputs, output, step, condition=None, answers=None):
    tok, dev, data, order = inputs
    model, _, cfg = fixture("shared")
    cfg.update(lr=1e-4, kv_window=128)
    mem = worker.f.make_memories(model, cfg)
    opt = torch.optim.AdamW(mem.parameters(), lr=cfg["lr"], betas=tuple(cfg["betas"]), weight_decay=0.0)
    for param in mem.parameters():
        param.grad = torch.ones_like(param)
    opt.step()
    for state in opt.state.values():
        state["step"].fill_(step)
    ck = dict(memory=mem.state_dict(), optimizer=opt.state_dict(), config=cfg)

    # Keep the first four batches intact, shrinking only the vocabulary and probes.
    for row in chain(*data.values(), dev["single_fact"], dev["multi_fact"]):
        if answers is not None:
            row["answer_id"] = answers.index(row["answer"])
        row["answer_id"] %= 40
        for key in ("control", "prompt_input_ids"):
            if key in row:
                row[key] = [i % 40 for i in row[key][:16]]
    tiny = {k: v[:8] for k, v in data.items()}
    for key, _ in order[:4]:
        tiny[key] = data[key]
    args = (model, ck, tiny, {k: v[:8] for k, v in dev.items()}, tok, output, lambda r: None, 4, 2)
    if condition is None:
        worker.fit(*args)
    else:
        worker.base.fit(*args, variant=worker)

    saved = torch.load(output / "step-4.pt", weights_only=True)
    if condition is not None:
        assert saved["config"]["condition"] == condition
    slots = saved["optimizer"]["state"].values()
    assert {slot["step"].item() for slot in slots} == {step + 4}
    probe = json.loads((output / "probe-4.json").read_text())
    assert len(probe["multi_fact-predictions"]) == 8
    return probe


@pytest.mark.parametrize("worker, size, step", [(modal_vocab24, 24, 5760), (modal_vocab48, 48, 6120)])
def test_vocabulary(worker, size, step, tmp_path):
    inputs = prepare(worker)
    _, _, data, order = inputs
    check_mixture(order)
    check_vocabulary(data, order, size)
    check_resume(worker, inputs, tmp_path, step, f"vocab{size}")


def test_key_transfer(tmp_path):
    inputs = prepare(modal_key_transfer)
    _, _, data, order = inputs
    check_mixture(order)
    singles = Counter()
    pairs = Counter()
    for (k, ix), (kind, old) in zip(order, modal_key_transfer.prior.schedule(), strict=True):
        assert k == kind
        if k == "train_two":
            assert [i % 1680 for i in ix] == old
            assert len({i // 8 for i in ix}) == 1
            pairs[old[0] % 240 // 8, data[k][ix[0]]["edge"]] += 1
        else:
            assert [i % 336 for i in ix] == old
            for i in ix:
                singles[i % 48, data[k][i]["prompt_input_ids"][229]] += 1
    assert set(pairs.values()) == {3} and len(pairs) == 120
    assert set(singles.values()) == {5} and len(singles) == 192
    for p in modal_key_transfer.PROBES:
        v = data["key_" + p]
        assert all(r["edge"] == p for r in v)
        assert all(
            a["prompt_input_ids"][:216] == b["prompt_input_ids"][:216] and a["answer"] != b["answer"]
            for a, b in zip(v[::2], v[1::2])
        )
    check_resume(modal_key_transfer, inputs, tmp_path, 5760, "key-transfer")


def test_gradual48(tmp_path):
    inputs = prepare(modal_gradual48)
    _, _, data, order = inputs
    check_mixture(order)
    old_pairs = Counter()
    for wave in range(4):
        counts = Counter()
        active = set(modal_gradual48.OLD + modal_gradual48.ADD[: 6 * (wave + 1)])
        for k, ix in order[120 * wave : 120 * (wave + 1)]:
            rows = [data[k][j] for j in ix]
            vals = Counter(r["answer"] for r in rows)
            assert set(vals) <= active
            if k == "train_two":
                assert sorted(vals.values()) == [4, 4]
                counts[len(set(vals) & set(modal_gradual48.OLD))] += 1
                if set(vals) <= set(modal_gradual48.OLD):
                    old_pairs[frozenset(vals)] += 1
                for a, b in zip(rows[::2], rows[1::2]):
                    assert (
                        a["answer"] != b["answer"]
                        and a["prompt_input_ids"][:216] == b["prompt_input_ids"][:216]
                    )
            else:
                counts["single"] += sum(vals[w] for w in modal_gradual48.OLD)
        assert counts == {2: 60, 1: 18, 0: 12, "single": 144}
    assert len(old_pairs) == 120 and set(old_pairs.values()) == {2}
    assert (
        modal_gradual48.overrides()["initial_optimizer_step"] == 6120
        and modal_gradual48.overrides()["parent_step"] == 360
    )
    check_resume(modal_gradual48, inputs, tmp_path, 6120, "gradual48")


def test_replay_balance(tmp_path):
    inputs = prepare(modal_replay_balance)
    _, _, data, order = inputs
    check_mixture(order)
    cumulative = list(modal_replay_balance.prior.schedule())[:240] + order
    for kind, n, repeat in [("train_single", 48, 5), ("train_two", 240, 2)]:
        counts = Counter(j for k, ix in cumulative if k == kind for j in ix)
        assert counts == {i: repeat * (2 if i < n else 1) for i in range(7 * n)}
    for kind, ix in order:
        if kind == "train_two":
            assert len({data[kind][i]["filler"] for i in ix}) == 1
            assert len({i // 8 for i in ix}) == 1
    check_resume(modal_replay_balance, inputs, tmp_path, 5400, "replay-balance")


def test_joint_filler(tmp_path):
    inputs = prepare(modal_joint_filler)
    _, _, data, order = inputs
    for kind, n, repeat in [("train_single", 48, 5), ("train_two", 240, 1)]:
        counts = Counter(j for k, ix in order if k == kind for j in ix)
        assert counts == {i: repeat * (2 if i < n else 1) for i in range(7 * n)}
    for (kind, ix), (original, old) in zip(order, modal_joint_filler.base.schedule(), strict=True):
        assert [i % len(data[original]) for i in ix] == old
        if kind == "train_two":
            assert len({data[kind][i]["filler"] for i in ix}) == 1
    check_resume(modal_joint_filler, inputs, tmp_path, 5160, "joint-filler")


def test_short_acquisition(tmp_path):
    inputs = prepare(modal_short_acquisition)
    _, _, data, order = inputs
    for i in range(0, 480, 60):
        for k, n in (("quiet", 5), ("two", 1)):
            counts = Counter(j for kind, ix in order[i : i + 60] if kind == k for j in ix)
            assert counts == {j: n for j in range(len(data[k]))}
    check_resume(modal_short_acquisition, inputs, tmp_path, 4680)


def test_selection_margin(tmp_path):
    worker = modal_selection_margin
    inputs = prepare(worker)
    _, _, data, order = inputs
    check_mixture(order)
    check_vocabulary(data, order, 48)
    answers = worker.OLD + worker.ADD + worker.f.suite.NOVEL["dev"]
    probe = check_resume(worker, inputs, tmp_path, 6120, "selection-margin", answers)
    logs = list(map(json.loads, (tmp_path / "training.jsonl").read_text().splitlines()))
    assert sum("hinge" in r for r in logs) == 3
    assert all(("hinge" in r) == (r["kind"] == "train_two") for r in logs)
    assert len(probe["logits"]) == 8


def test_gradient():
    z: Float[torch.Tensor, "4 3"] = torch.tensor(
        [[4.0, 1.0, 0.0], [3.0, 2.0, 0.0], [1.0, 0.0, 2.0], [0.0, 1.0, 4.0]],
        requires_grad=True,
    )
    t: Int[torch.Tensor, "4"] = torch.tensor([0, 1, 2, 0])
    h = modal_selection_margin.penalty(z, t, dict(microbatch=4, **modal_selection_margin.overrides()))
    torch.testing.assert_close(h, torch.tensor([0.0, 3.0, 1.0, 6.0]))
    nll: Float[torch.Tensor, ""] = torch.nn.functional.cross_entropy(z, t)

    def grad(loss):
        return torch.autograd.grad(loss, z, retain_graph=True)[0]

    assert torch.equal(grad(nll), grad(nll + 0 * h.mean()))
    torch.testing.assert_close(
        grad(nll + 0.25 * h.mean()) - grad(nll),
        torch.tensor([[0.0, 0.0, 0.0], [1.0, -1.0, 0.0], [1.0, 0.0, -1.0], [-1.0, 0.0, 1.0]]) / 16,
    )
