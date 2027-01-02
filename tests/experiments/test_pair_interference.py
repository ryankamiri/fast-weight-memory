import json, time, copy
import pytest, torch
from tests.experiments.test_qwen_heads import fixture
import scripts.modal_pair_interference as w


@pytest.mark.parametrize("arm", w.ARMS)
def test_exposure(arm):
    cs = json.loads((w.LOCAL / "contexts.json").read_text())
    w.validate(cs)
    order = [cs[i]["split"] for i in w.schedule(cs, w.recipe(arm))]
    assert len(order) == 192 and all(
        set(order[i : i + 2]) == {"original", arm} for i in range(0, 192, 2)
    )
    cs[1]["questions"][0]["answer_id"] = 0
    with pytest.raises(AssertionError):
        w.validate(cs)


@pytest.mark.parametrize("arm", w.ARMS)
@pytest.mark.parametrize("resume", [False, True])
def test_fit(arm, tmp_path, resume):
    m, cs, _ = fixture("shared")
    rows = []
    for s in ("original", "disjoint", "overlap", "transfer"):
        for c in copy.deepcopy(cs[:4]):
            c.update(id=s + c["id"], family=s, split=s)
            rows.append(c)
    mem = w.make_memories(m, dict(arm="shared", layers_zero_based=[0, 1]))
    path = tmp_path / "parent.pt"
    opt = torch.optim.AdamW(mem.parameters(), lr=3e-4, betas=(0.9,0.95), weight_decay=0.0)
    for param in mem.parameters():
        param.grad = torch.ones_like(param)
    for _ in range(96):
        opt.step()
    torch.save(
        dict(
            memory=mem.state_dict(), optimizer=opt.state_dict(),
            step=96,
            config=dict(arm="shared", parent_sha256=w.B16),
        ),
        path,
    )
    digest = w.file_sha256(path)
    cfg = dict(
        w.recipe(arm, resume),
        layers_zero_based=[0, 1],
        steps=4,
        milestones=[1, 2, 4],
        kv_window=16,
        warm_sha256=digest,
    )
    result = w.fit(m, rows, cfg, tmp_path, time.time(), lambda **data: None, path)
    assert result["target_reached"] and digest == w.file_sha256(path)
    r = json.loads((tmp_path / "results.json").read_text())
    assert r["milestones"][0]["scores"]["original"] == w.score(
        m, mem, rows, "original", cfg
    )
    saved = torch.load(tmp_path / "memory.pt", weights_only=True)
    assert all(v["step"].item()==(100 if resume else 4) for v in saved["optimizer"]["state"].values())
    mem.load_state_dict(saved["memory"])
    assert set(r["final"]) == {"original", arm, "transfer"}
    for s in r["final"]:
        assert r["final"][s] == w.score(m, mem, rows, s, cfg)
        assert len(torch.load(tmp_path / f"{s}-traces.pt", weights_only=True)) == 2
