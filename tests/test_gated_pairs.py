import json, time, copy
import pytest, torch
from tests.test_qwen_heads import fixture
import scripts.modal_gated_pairs as w


def test_streak():
    good=dict(correct=24,both_keys=12,questions=24,contexts=12)
    assert w.next_streak(2,good,3)==3
    assert w.next_streak(2,dict(good,correct=23,both_keys=11),3)==0
    cfg=w.recipe("curriculum")
    assert cfg["required"]==3 and cfg["stages"]==[3,4,5,6] and not cfg["optimizer_reset"]
    w.validate(json.loads((w.LOCAL/"contexts.json").read_text()))


@pytest.mark.parametrize("passed",[False,True])
def test_fit(tmp_path,monkeypatch,passed):
    monkeypatch.setattr(w,"next_streak",lambda streak,z,n: streak+1 if passed else 0)
    arm="curriculum"
    m, cs, _ = fixture("shared")
    rows = []
    for s in ("train","train","train","train","pairs","words"):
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
        steps=21, stages=[3,4],max_passes=3,probe_every=1,
        milestones=[3,6],
        kv_window=16,
        warm_sha256=digest,
    )
    result = w.fit(m, rows, cfg, tmp_path, time.time(), lambda **data: None, path)
    assert result["size"]==(4 if passed else 3) and digest == w.file_sha256(path)
    saved=torch.load(tmp_path/"memory.pt",weights_only=True)
    assert all(x["step"].item()==(497 if passed else 485) for x in saved["optimizer"]["state"].values())
    mem.load_state_dict(saved["memory"])
    r=json.loads((tmp_path/"results.json").read_text())
    for k,subset in w.panels(rows,result["size"]).items():
        assert r["final"][k]==w.score(m,mem,subset,k,cfg)
        assert torch.load(tmp_path/f"{result['size']}-{k}-traces.pt",weights_only=True)
