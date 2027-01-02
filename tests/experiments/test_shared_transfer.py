import json, time, copy
import pytest, torch
from tests.experiments.test_qwen_heads import fixture
import scripts.modal_shared_transfer as w


def test_corpus():
    cs = json.loads((w.LOCAL / "contexts.json").read_text())
    w.validate(cs)
    a, b = [w.schedule(cs, w.recipe(arm)["seed"]) for arm in w.ARMS]
    assert a == b and len(a) == 512
    assert all(len(set(a[i : i + 128])) == 128 for i in range(0, 512, 128))
    cs[0]["questions"][0]["answer_id"] = 0
    with pytest.raises(AssertionError):
        w.validate(cs)


@pytest.mark.parametrize("arm", w.ARMS)
def test_transfer(arm, tmp_path):
    m, cs, _ = fixture("shared")
    rows = []
    for s in ("train", "val", "pairs", "words", "keys"):
        for c in copy.deepcopy(cs[:4]):
            c.update(id=s + c["id"], split=s)
            rows.append(c)
    mem = w.make_memories(m, dict(arm="shared", layers_zero_based=[0, 1]))
    path = tmp_path / "parent.pt"
    torch.save(
        dict(
            memory=mem.state_dict(),
            step=96,
            config=dict(arm="shared", parent_sha256=w.B16),
        ),
        path,
    )
    digest = w.file_sha256(path)
    cfg = dict(
        w.recipe(arm),
        layers_zero_based=[0, 1],
        steps=4,
        milestones=[2, 4],
        kv_window=16,
        warm_sha256=digest,
    )
    result = w.fit(m, rows, cfg, tmp_path, time.time(), lambda **data: None, path)
    assert result["target_reached"] and digest == w.file_sha256(path)
    r = json.loads((tmp_path / "results.json").read_text())
    if arm == "warm":
        assert r["milestones"][0]["val"] == w.score(m, mem, rows, "val", cfg)
    saved = torch.load(tmp_path / "memory.pt", weights_only=True)
    mem.load_state_dict(saved["memory"])
    for s in ("train", "val", "pairs", "words", "keys"):
        assert r["final"][s] == w.score(m, mem, rows, s, cfg)
        assert len(torch.load(tmp_path / f"{s}-traces.pt", weights_only=True)) == 2
