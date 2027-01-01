from collections import Counter
import json
import torch
from scripts import modal_gradual48 as m
from tests.test_qwen_heads import fixture


def test_gradual48(tmp_path):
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
    old_pairs = Counter()
    for wave in range(4):
        counts = Counter()
        active = set(m.OLD + m.ADD[: 6 * (wave + 1)])
        for k, ix in order[120 * wave : 120 * (wave + 1)]:
            rows = [data[k][j] for j in ix]
            vals = Counter(r["answer"] for r in rows)
            assert set(vals) <= active
            if k == "train_two":
                assert sorted(vals.values()) == [4, 4]
                counts[len(set(vals) & set(m.OLD))] += 1
                if set(vals) <= set(m.OLD):
                    old_pairs[frozenset(vals)] += 1
                for a, b in zip(rows[::2], rows[1::2]):
                    assert (
                        a["answer"] != b["answer"]
                        and a["prompt_input_ids"][:216] == b["prompt_input_ids"][:216]
                    )
            else:
                counts["single"] += sum(vals[w] for w in m.OLD)
        assert counts == {2: 60, 1: 18, 0: 12, "single": 144}
    assert len(old_pairs) == 120 and set(old_pairs.values()) == {2}
    assert (
        m.overrides()["initial_optimizer_step"] == 6120
        and m.overrides()["parent_step"] == 360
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
    assert saved["config"]["condition"] == "gradual48"
    assert all(o["step"].item() == 6124 for o in saved["optimizer"]["state"].values())
    assert (
        len(
            json.loads((tmp_path / "probe-4.json").read_text())[
                "multi_fact-predictions"
            ]
        )
        == 8
    )
