from collections import Counter
import json
import torch
from scripts import modal_joint_retrieval as m
from tests.experiments.test_qwen_heads import fixture


def test_joint(tmp_path):
    f = m.f
    tok = f.Tokenizer.from_file(
        str(
            f.suite.RESULTS
            / "79_independent_reader_2026-12-11/tokenizer/tokenizer.json"
        )
    )
    dev = f.load_dev(f.ROOT / "output/retrieval-suite-v1/dev")
    data = m.prepare(
        tok,
        json.loads(f.suite.checked(f.suite.TEMPLATE, "template")),
        dev,
        f.suite.SINGLE / "train.jsonl",
    )
    for flag in [True, False]:
        order = list(m.schedule(flag))
        assert len(order) == 480 and Counter(k for k, a in order) == Counter(
            two=360, original=96 if flag else 120, matched=24 if flag else 0
        )
        for kind, arg in order:
            rows = m.batch(data, kind, arg)
            assert len(rows) == 8
            for i in (0, 4):
                assert len({len(r["prompt_input_ids"]) for r in rows[i : i + 4]}) == 1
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
        state["step"].fill_(4680)
    ck = dict(memory=mem.state_dict(), optimizer=opt.state_dict(), config=cfg)
    for r in (
        [q for v in data[0].values() for c in v for q in c["questions"]]
        + [q for v in data[1] for q in v]
        + data[2]
        + data[3]
        + dev["single_fact"]
        + dev["multi_fact"]
    ):
        r["answer_id"] %= 40
        for k in ("control", "prompt_input_ids"):
            if k in r:
                r[k] = [i % 40 for i in r[k][:16]]
    dev = {k: v[:8] for k, v in dev.items()}
    tiny = (*data[:3], [data[3][i] for i in (0, 48, 96)])
    m.fit(model, ck, tiny, dev, tok, tmp_path, lambda r: None, 4, 2)
    saved = torch.load(tmp_path / "step-4.pt", weights_only=True)
    assert all(o["step"].item() == 4684 for o in saved["optimizer"]["state"].values())
    assert (
        len(
            json.loads((tmp_path / "probe-4.json").read_text())[
                "multi_fact-predictions"
            ]
        )
        == 8
    )
