import json, time, copy
import pytest, torch
from tests.experiments.test_qwen_heads import fixture
import scripts.modal_matched_partners as w


def test_schedule():
    from collections import Counter
    cs=json.loads((w.LOCAL/"contexts.json").read_text())
    w.validate(cs)
    for arm,n in [("six",6),("nine",9)]:
        cfg=w.recipe(arm)
        order=w.schedule(cfg)
        assert len(order)==324 and len(set(order))==n
        assert set(Counter(order).values())=={324//n}
        assert Counter(i for j in order for i in cs[j]["labels"])=={x:108 for x in range(6)}
        assert all(cs[j]["split"] in ("original","added") for j in order)
    cs[0]["questions"][0]["answer_id"]=-1
    with pytest.raises(AssertionError):
        w.validate(cs)


@pytest.mark.parametrize("arm",["six","nine"])
def test_fit(tmp_path,arm):
    m, cs, _ = fixture("shared")
    rows = []
    for s in ["original"]*6+["added"]*3+["held","words"]:
        for c in copy.deepcopy(cs[:4]):
            c.update(id=s + c["id"], family=s, split=s)
            rows.append(c)
    mem = w.make_memories(m, dict(arm="shared", layers_zero_based=[0, 1]))
    path = tmp_path / "parent.pt"
    opt = torch.optim.AdamW(mem.parameters(), lr=3e-4, betas=(0.9,0.95), weight_decay=0.0)
    for param in mem.parameters():
        param.grad = torch.ones_like(param)
    for _ in range(1152):
        opt.step()
    torch.save(
        dict(
            memory=mem.state_dict(), optimizer=opt.state_dict(),
            step=676,
            config=dict(arm="shared", condition="gated", parent_sha256=w.B16),
        ),
        path,
    )
    digest = w.file_sha256(path)
    cfg = dict(
        w.recipe(arm),
        layers_zero_based=[0, 1],
        steps=18,
        milestones=[9,18],
        kv_window=16,
        warm_sha256=digest,
    )
    result = w.fit(m, rows, cfg, tmp_path, time.time(), lambda **data: None, path)
    assert result["target_reached"] and digest == w.file_sha256(path)
    saved=torch.load(tmp_path/"memory.pt",weights_only=True)
    assert all(x["step"].item()==1170 for x in saved["optimizer"]["state"].values())
    mem.load_state_dict(saved["memory"])
    r=json.loads((tmp_path/"results.json").read_text())
    for k in ("original","added","held","words"):
        assert r["final"][k]==w.score(m,mem,rows,k,cfg)
        assert torch.load(tmp_path/f"{k}-traces.pt",weights_only=True)
