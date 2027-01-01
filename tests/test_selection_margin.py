from collections import Counter
import json
from jaxtyping import Float, Int
import torch
from scripts import modal_selection_margin as m
from tests.test_qwen_heads import fixture


def test_selection_margin(tmp_path):
    f = m.f
    tok = f.Tokenizer.from_file(
        str(
            f.suite.RESULTS
            / "79_independent_reader_2026-12-11/tokenizer/tokenizer.json"
        )
    )
    dev = f.load_dev(f.ROOT / "output/retrieval-suite-v1/dev")
    data = m.prepare(
        tok, json.loads(f.suite.checked(f.suite.TEMPLATE, "template")), dev
    )
    order = list(m.schedule())
    assert len(order) == 480
    for i in range(0, 480, 4):
        assert Counter(k for k, _ in order[i : i + 4]) == dict(
            train_single=1, train_two=3
        )
    for kind in ("train_two", "train_single"):
        hits = Counter(data[k][i]["answer"] for k, ix in order if k == kind for i in ix)
        assert len(hits) == 48 and set(hits.values()) == (
            {60} if kind == "train_two" else {20}
        )
    model, _, cfg = fixture("shared")
    cfg.update(lr=1e-4, kv_window=128)
    mem = f.make_memories(model, cfg)
    opt = torch.optim.AdamW(
        mem.parameters(), lr=cfg["lr"], betas=tuple(cfg["betas"]), weight_decay=0.0
    )
    for p in mem.parameters():
        p.grad = torch.ones_like(p)
    opt.step()
    for state in opt.state.values():
        state["step"].fill_(6120)
    ck = dict(memory=mem.state_dict(), optimizer=opt.state_dict(), config=cfg)
    for r in sum(data.values(), []) + dev["single_fact"] + dev["multi_fact"]:
        r["answer_id"] = (m.OLD + m.ADD + f.suite.NOVEL["dev"]).index(r["answer"]) % 40
        for k in ("control", "prompt_input_ids"):
            if k in r:
                r[k] = [i % 40 for i in r[k][:16]]
    dev = {k: v[:8] for k, v in dev.items()}
    tiny = {k: v[:8] for k, v in data.items()}
    for k, ix in order[:4]:
        tiny[k] = data[k]
    m.base.fit(model, ck, tiny, dev, tok, tmp_path, lambda r: None, 4, 2, variant=m)
    saved = torch.load(tmp_path / "step-4.pt", weights_only=True)
    assert saved["config"]["condition"] == "selection-margin"
    assert all(o["step"].item() == 6124 for o in saved["optimizer"]["state"].values())
    assert (
        len(
            json.loads((tmp_path / "probe-4.json").read_text())[
                "multi_fact-predictions"
            ]
        )
        == 8
    )
    logs = list(map(json.loads, (tmp_path / "training.jsonl").read_text().splitlines()))
    assert sum("hinge" in r for r in logs) == 3
    assert all(("hinge" in r) == (r["kind"] == "train_two") for r in logs)
    assert len(json.loads((tmp_path / "probe-4.json").read_text())["logits"]) == 8


def test_gradient():
    z: Float[torch.Tensor, "4 3"] = torch.tensor(
        [[4.0, 1.0, 0.0], [3.0, 2.0, 0.0], [1.0, 0.0, 2.0], [0.0, 1.0, 4.0]],
        requires_grad=True,
    )
    t: Int[torch.Tensor, "4"] = torch.tensor([0, 1, 2, 0])
    h = m.penalty(z, t, dict(microbatch=4, **m.overrides()))
    torch.testing.assert_close(h, torch.tensor([0.0, 3.0, 1.0, 6.0]))
    nll: Float[torch.Tensor, ""] = torch.nn.functional.cross_entropy(z, t)
    grad = lambda loss: torch.autograd.grad(loss, z, retain_graph=True)[0]
    assert torch.equal(grad(nll), grad(nll + 0 * h.mean()))
    torch.testing.assert_close(
        grad(nll + 0.25 * h.mean()) - grad(nll),
        torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, -1.0, 0.0], [1.0, 0.0, -1.0], [-1.0, 0.0, 1.0]]
        )
        / 16,
    )
