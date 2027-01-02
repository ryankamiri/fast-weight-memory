import json, time, copy
import torch
from tests.experiments.test_qwen_heads import fixture
import scripts.modal_matched_partners as w


from scripts.modal_twelve_pairs import recipe


def test_split():
    from collections import Counter
    from scripts.modal_twelve_pairs import LOCAL
    cs=json.loads((LOCAL/"contexts.json").read_text())
    w.validate(cs)
    rows=w.twelve_panels(cs)
    assert len({c['id'] for c in rows})==108
    assert {frozenset(c["labels"]) for c in rows if c["split"]=="held"}=={frozenset(p) for p in [(0,5),(1,2),(3,4)]}
    order=w.schedule(recipe("twelve"))
    assert len(order)==432 and set(order)==set(range(0,48,4))
    assert Counter(x for i in order for x in rows[i]["labels"])=={i:144 for i in range(6)}


def test_twelve(tmp_path):
    arm="twelve"
    m, cs, _ = fixture("shared")
    rows = []
    for s in ["original"]*6+["added"]*3+["held"]*6+["words"]*12:
        for c in copy.deepcopy(cs[:4]):
            c.update(id=s + c["id"], family=s, split=s)
            rows.append(c)
    mem = w.make_memories(m, dict(arm="shared", layers_zero_based=[0, 1]))
    path = tmp_path / "parent.pt"
    opt = torch.optim.AdamW(mem.parameters(), lr=1e-4, betas=(0.9,0.95), weight_decay=0.0)
    for param in mem.parameters():
        param.grad = torch.ones_like(param)
    for _ in range(1476):
        opt.step()
    torch.save(
        dict(
            memory=mem.state_dict(), optimizer=opt.state_dict(),
            step=108,
            config=dict(arm="shared", condition="nine", parent_sha256=w.B16),
        ),
        path,
    )
    digest = w.file_sha256(path)
    cfg = dict(
        recipe(arm),
        layers_zero_based=[0, 1],
        steps=12,
        milestones=[12],
        kv_window=16,
        warm_sha256=digest,
    )
    result = w.fit(m, rows, cfg, tmp_path, time.time(), lambda **data: None, path)
    assert result["target_reached"] and digest == w.file_sha256(path)
    saved=torch.load(tmp_path/"memory.pt",weights_only=True)
    assert all(x["step"].item()==1488 for x in saved["optimizer"]["state"].values())
    assert saved["optimizer"]["param_groups"][0]["lr"]==1e-4
    mem.load_state_dict(saved["memory"])
    r=json.loads((tmp_path/"results.json").read_text())
    for k in ("original","added","held","words"):
        assert r["final"][k]==w.score(m,mem,w.twelve_panels(rows),k,cfg)
        assert torch.load(tmp_path/f"{k}-traces.pt",weights_only=True)
