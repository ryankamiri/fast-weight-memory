from collections import Counter
import json
import torch
from scripts import modal_key_transfer as m
from tests.test_qwen_heads import fixture


def test_key_transfer(tmp_path):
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
    singles = Counter()
    pairs = Counter()
    for (k, ix), (kind, old) in zip(order, m.prior.schedule(), strict=True):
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
    for p in m.PROBES:
        v = data["key_" + p]
        assert all(r["edge"] == p for r in v)
        assert all(
            a["prompt_input_ids"][:216] == b["prompt_input_ids"][:216]
            and a["answer"] != b["answer"]
            for a, b in zip(v[::2], v[1::2])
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
        state["step"].fill_(5760)
    ck = dict(memory=mem.state_dict(), optimizer=opt.state_dict(), config=cfg)
    for r in sum(data.values(), []) + dev["single_fact"] + dev["multi_fact"]:
        r["answer_id"] %= 40
        for k in ("control", "prompt_input_ids"):
            if k in r:
                r[k] = [i % 40 for i in r[k][:16]]
    dev = {k: v[:8] for k, v in dev.items()}
    tiny = {k: v[:8] for k, v in data.items()}
    for k, ix in order[:4]:
        tiny[k] = data[k]
    m.base.fit(model, ck, tiny, dev, tok, tmp_path, lambda r: None, 4, 2, variant=m)
    saved = torch.load(tmp_path / "step-4.pt", weights_only=True)
    assert saved["config"]["condition"] == "key-transfer"
    assert all(o["step"].item() == 5764 for o in saved["optimizer"]["state"].values())
    assert (
        len(
            json.loads((tmp_path / "probe-4.json").read_text())[
                "multi_fact-predictions"
            ]
        )
        == 8
    )
