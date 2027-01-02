import json, time, copy
import torch
from tests.experiments.test_qwen_heads import fixture
import scripts.modal_matched_partners as w


from scripts.modal_nine_lr import recipe


def test_lower_lr(tmp_path):
    arm="nine"
    assert w.schedule(recipe(arm))==w.schedule(w.recipe(arm))[216:]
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
    for _ in range(1368):
        opt.step()
    torch.save(
        dict(
            memory=mem.state_dict(), optimizer=opt.state_dict(),
            step=216,
            config=dict(arm="shared", condition="nine", parent_sha256=w.B16),
        ),
        path,
    )
    digest = w.file_sha256(path)
    cfg = dict(
        recipe(arm),
        layers_zero_based=[0, 1],
        steps=18,
        milestones=[9,18],
        kv_window=16,
        warm_sha256=digest,
    )
    result = w.fit(m, rows, cfg, tmp_path, time.time(), lambda **data: None, path)
    assert result["target_reached"] and digest == w.file_sha256(path)
    saved=torch.load(tmp_path/"memory.pt",weights_only=True)
    assert all(x["step"].item()==1386 for x in saved["optimizer"]["state"].values())
    assert saved["optimizer"]["param_groups"][0]["lr"]==1e-4
    mem.load_state_dict(saved["memory"])
    r=json.loads((tmp_path/"results.json").read_text())
    for k in ("original","added","held","words"):
        assert r["final"][k]==w.score(m,mem,rows,k,cfg)
        assert torch.load(tmp_path/f"{k}-traces.pt",weights_only=True)
