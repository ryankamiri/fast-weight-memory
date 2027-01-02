from collections import Counter
import json
import torch
from scripts import modal_filler_transfer as m
from tests.experiments.test_qwen_heads import fixture


def test_filler(tmp_path):
    tok = m.Tokenizer.from_file(
        str(
            m.suite.RESULTS
            / "79_independent_reader_2026-12-11/tokenizer/tokenizer.json"
        )
    )
    dev = m.load_dev(m.ROOT / "output/retrieval-suite-v1/dev")
    data, quiet = m.prepare(
        tok, json.loads(m.suite.checked(m.suite.TEMPLATE, "template")), dev
    )
    assert len(m.schedule()) == 480
    for i in range(30):
        assert Counter(w for j, w in m.schedule() if j == i) == Counter(
            ["quiet"] * 4 + list(m.TRAIN) * 2
        )
    model, _, cfg = fixture("shared")
    cfg.update(lr=1e-4, kv_window=128)
    mem = m.make_memories(model, cfg)
    opt = torch.optim.AdamW(
        mem.parameters(), lr=cfg["lr"], betas=tuple(cfg["betas"]), weight_decay=0.0
    )
    for p in mem.parameters():
        p.grad = torch.ones_like(p)
    opt.step()
    for state in opt.state.values():
        state["step"].fill_(4200)
    ck = dict(memory=mem.state_dict(), optimizer=opt.state_dict(), config=cfg)

    def tiny(r):
        return dict(
            r,
            prompt_input_ids=[x % 40 for x in r["prompt_input_ids"][:16]],
            answer_id=r["answer_id"] % 40,
        )

    for word in data:
        for c in data[word][:4]:
            c["questions"] = list(map(tiny, c["questions"]))
    dev = {k: list(map(tiny, v[:8])) for k, v in dev.items()}
    m.continuation(
        model,
        ck,
        data,
        list(map(tiny, quiet[:8])),
        dev,
        tok,
        tmp_path,
        [(0, "warm"), (0, "quiet")],
        lambda r: None,
    )
    saved = torch.load(tmp_path / "step-2.pt", weights_only=True)
    assert all(o["step"].item() == 4202 for o in saved["optimizer"]["state"].values())
    assert (
        len(
            json.loads((tmp_path / "probe-2.json").read_text())[
                "multi_fact-predictions"
            ]
        )
        == 8
    )
