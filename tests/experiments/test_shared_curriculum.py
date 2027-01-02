import json, time, copy
import pytest, torch
from tests.experiments.test_qwen_heads import fixture
from scripts import modal_gated_pairs as gated, modal_shared_curriculum as shared


def test_schedule():
    cs = json.loads((shared.LOCAL / "contexts.json").read_text())
    shared.validate(cs)
    cfg = shared.recipe("curriculum")
    order = shared.schedule(cfg)
    assert len(order) == 1008
    for n, count in cfg["stages"]:
        batch = [j for size, j in order if size == n]
        assert all(batch.count(j) == count for j in range(0, n * 4, 4))
    assert [len(shared.panels(cs, n)["pairs"]) for n in (3, 6, 12, 24, 48)] == [8, 24, 48, 48, 48]
    cs[0]["questions"][0]["answer_id"] = -1
    with pytest.raises(AssertionError):
        shared.validate(cs)


def test_streak():
    good = dict(correct=24, both_keys=12, questions=24, contexts=12)
    assert gated.next_streak(2, good, 3) == 3
    assert gated.next_streak(2, dict(good, correct=23, both_keys=11), 3) == 0
    cfg = gated.recipe("curriculum")
    assert cfg["required"] == 3 and cfg["stages"] == [3, 4, 5, 6] and not cfg["optimizer_reset"]
    gated.validate(json.loads((gated.LOCAL / "contexts.json").read_text()))


@pytest.mark.parametrize("passed", [None, False, True], ids=["fixed", "gate-fail", "gate-pass"])
def test_resume_curriculum(tmp_path, monkeypatch, passed):
    worker = shared if passed is None else gated
    if passed is None:
        schedule = dict(steps=6, stages=[[3, 1], [3, 1]])
    else:
        monkeypatch.setattr(gated, "next_streak", lambda streak, z, n: streak + 1 if passed else 0)
        schedule = dict(steps=21, stages=[3, 4], max_passes=3, probe_every=1)
    m, cs, _ = fixture("shared")
    rows = []
    for s in ["train"] * (3 if passed is None else 4) + ["pairs", "words"]:
        for c in copy.deepcopy(cs[:4]):
            c.update(id=s + c["id"], family=s, split=s)
            rows.append(c)
    mem = worker.make_memories(m, dict(arm="shared", layers_zero_based=[0, 1]))
    path = tmp_path / "parent.pt"
    opt = torch.optim.AdamW(mem.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.0)
    for param in mem.parameters():
        param.grad = torch.ones_like(param)
    for _ in range(476):
        opt.step()
    torch.save(
        dict(
            memory=mem.state_dict(),
            optimizer=opt.state_dict(),
            step=188,
            config=dict(arm="shared", condition="overlap", parent_sha256=worker.B16),
        ),
        path,
    )
    digest = worker.file_sha256(path)
    cfg = dict(
        worker.recipe("curriculum"),
        layers_zero_based=[0, 1],
        **schedule,
        milestones=[3, 6],
        kv_window=16,
        warm_sha256=digest,
    )
    result = worker.fit(m, rows, cfg, tmp_path, time.time(), lambda **data: None, path)
    assert worker.file_sha256(path) == digest
    if passed is None:
        assert result["target_reached"]
        size, steps, prefix = 3, 482, ""
    else:
        size = 4 if passed else 3
        assert result["size"] == size
        steps, prefix = 497 if passed else 485, f"{size}-"
    saved = torch.load(tmp_path / "memory.pt", weights_only=True)
    assert {x["step"].item() for x in saved["optimizer"]["state"].values()} == {steps}
    mem.load_state_dict(saved["memory"])
    scores = json.loads((tmp_path / "results.json").read_text())["final"]
    for key, subset in worker.panels(rows, size).items():
        assert scores[key] == worker.score(m, mem, subset, key, cfg)
        assert torch.load(tmp_path / f"{prefix}{key}-traces.pt", weights_only=True)
