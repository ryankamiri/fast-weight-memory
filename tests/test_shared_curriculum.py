import json, time, copy
import pytest, torch
from tests.test_qwen_heads import fixture
import scripts.modal_shared_curriculum as w


def test_schedule():
    cs=json.loads((w.LOCAL/"contexts.json").read_text())
    w.validate(cs)
    cfg=w.recipe("curriculum")
    order=w.schedule(cfg)
    assert len(order)==1008
    for n,count in cfg["stages"]:
        batch=[j for size,j in order if size==n]
        assert all(batch.count(j)==count for j in range(0,n*4,4))
    assert [len(w.panels(cs,n)["pairs"]) for n in (3,6,12,24,48)]==[8,24,48,48,48]
    cs[0]["questions"][0]["answer_id"]=-1
    with pytest.raises(AssertionError):
        w.validate(cs)


def test_fit(tmp_path):
    arm="curriculum"
    m, cs, _ = fixture("shared")
    rows = []
    for s in ("train","train","train","pairs","words"):
        for c in copy.deepcopy(cs[:4]):
            c.update(id=s + c["id"], family=s, split=s)
            rows.append(c)
    mem = w.make_memories(m, dict(arm="shared", layers_zero_based=[0, 1]))
    path = tmp_path / "parent.pt"
    opt = torch.optim.AdamW(mem.parameters(), lr=3e-4, betas=(0.9,0.95), weight_decay=0.0)
    for param in mem.parameters():
        param.grad = torch.ones_like(param)
    for _ in range(476):
        opt.step()
    torch.save(
        dict(
            memory=mem.state_dict(), optimizer=opt.state_dict(),
            step=188,
            config=dict(arm="shared", condition="overlap", parent_sha256=w.B16),
        ),
        path,
    )
    digest = w.file_sha256(path)
    cfg = dict(
        w.recipe(arm),
        layers_zero_based=[0, 1],
        steps=6, stages=[[3,1],[3,1]],
        milestones=[3,6],
        kv_window=16,
        warm_sha256=digest,
    )
    result = w.fit(m, rows, cfg, tmp_path, time.time(), lambda **data: None, path)
    assert result["target_reached"] and digest == w.file_sha256(path)
    saved=torch.load(tmp_path/"memory.pt",weights_only=True)
    assert all(x["step"].item()==482 for x in saved["optimizer"]["state"].values())
    mem.load_state_dict(saved["memory"])
    r=json.loads((tmp_path/"results.json").read_text())
    for k,subset in w.panels(rows,3).items():
        assert r["final"][k]==w.score(m,mem,subset,k,cfg)
        assert torch.load(tmp_path/f"{k}-traces.pt",weights_only=True)
