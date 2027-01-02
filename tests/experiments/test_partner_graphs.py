import json
import torch
import pytest
from scripts.legacy.qwen_pilots import modal_paired_aj, modal_partner_graphs
from tests.experiments.test_qwen_heads import fixture


def test_contracts():
    m = modal_paired_aj
    tok = m.p.base.Tokenizer.from_file(str(next(m.LOCAL.parent.glob("79_*/tokenizer/tokenizer.json"))))
    seen = set()
    for graph in range(4):
        d = m.panel(tok, m.p.base.suite.TEMPLATE, graph)
        assert len(d["train"]) == 48
        assert len(d["held"]) == len(d["keys"]) == (48 if not graph else 72)
        if graph == 0:
            dev = {tuple(x) for x, y in d["held"]}
        else:
            assert not dev.intersection(tuple(x) for x, y in d["held"])
        seen.add(frozenset(tuple(x) for x, y in d["train"]))
        for seed in (316,) if not graph else (416, 516):
            plan = m.schedule(seed)
            assert len(plan) == 1200
            for n, count in enumerate(m.PASSES, 1):
                for j in range(n):
                    assert plan.count((n, j)) == count
            for rate in m.RATES:
                for arm in "AJ":
                    c = m.settings(arm, graph, seed, rate)
                    assert c["order"] == m.p.digest(plan) and c["lr"] == rate / 10000
                    assert c["config"]["kv"] == c["config"]["dual"] == (arm == "J")
    assert len(seen) == 4 and 18 * m.TIMEOUT * m.RATE < 19


def test_graphs():
    m = modal_partner_graphs
    tok = m.p.base.Tokenizer.from_file(str(next(m.LOCAL.parent.glob("79_*/tokenizer/tokenizer.json"))))
    dev, b, t = [m.panel(tok, m.p.base.suite.TEMPLATE, i) for i in range(3)]
    assert m.p.digest(dev) == json.loads((m.prev.LOCAL / "manifest.json").read_text())["panels"][0]
    assert b["train"][:64] == t["train"][:64] and b["train"][64:] != t["train"][64:]
    for split in ("held", "keys"):
        assert b[split] == t[split] and len(b[split]) == 112
        assert not set(tuple(x) for x, y in b[split]) & set(tuple(x) for x, y in dev[split])
    for r in m.RATES:
        assert m.settings("D", 0, 316, r)["config"]["kv"]
    for seed in m.SEEDS:
        plan = m.schedule(seed)
        assert len(plan) == 1200
        for graph, edges in m.EDGES.items():
            assert all(sum(i in e for e in edges) == 3 for i in range(8))
            assert sum((m.ORDER.index(i) - m.ORDER.index(j)) % 2 == 0 for i, j in edges) == (
                0 if graph == 1 else 2
            )
            for a, r in [("A", 3), ("D", 1), ("J", 6)]:
                c = m.settings(a, graph, seed, r)
                assert c["order"] == m.p.digest(plan)
                assert c["config"]["kv"] == (a != "A") and c["config"]["dual"] == (a == "J")
        assert sorted(i for n, j in plan for i in m.EDGES[1][j]) == sorted(
            i for n, j in plan for i in m.EDGES[2][j]
        )
    assert 15 * m.RATE * m.TIMEOUT < 16


@pytest.mark.parametrize(
    "worker, arm, seed, rate",
    [
        (modal_paired_aj, "A", 416, 6),
        (modal_paired_aj, "J", 416, 6),
        (modal_partner_graphs, "A", 617, 3),
        (modal_partner_graphs, "D", 617, 6),
        (modal_partner_graphs, "J", 617, 6),
    ],
)
def test_resume(worker, arm, seed, rate, tmp_path):
    torch.set_num_threads(1)
    model, _, _ = fixture("shared")
    cfg = worker.settings(arm, 1, seed, rate)
    cfg["config"]["layers"] = [0, 1]
    plan = [(1, 0)] * 2 + [(2, 1), (2, 0)]
    cfg["order"] = worker.p.digest(plan)
    rows = [(u.tolist(), j % 2 + 1) for j, u in enumerate(torch.randint(1, 38, (16, 16)))]
    data = {s: rows for s in ("train", "held", "keys")}
    first, second = tmp_path / "full", tmp_path / "resumed"
    first.mkdir()
    second.mkdir()

    def run(path, pause=None):
        return worker.fit(model, data, cfg, path, lambda: None, pause=pause, plan=plan)

    full = run(first)
    run(second, 2)
    resumed = run(second)
    assert json.loads(json.dumps(resumed))["steps"] == full["steps"]
    for split in data:
        assert resumed["probes"][-1][split] == full["probes"][-1][split]
    a, b = (torch.load(folder / "latest.pt", weights_only=True) for folder in (first, second))
    for key in ("memory", "optimizer"):
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
    assert {x["step"].item() for x in b["optimizer"]["state"].values()} == {4}
