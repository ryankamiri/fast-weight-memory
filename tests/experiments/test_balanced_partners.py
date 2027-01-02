import json, time, random
from collections import Counter
import torch
from tests.experiments.test_qwen_heads import fixture
import scripts.modal_vocabulary as w
import scripts.modal_balanced_partners as b


def test_balancing():
    rows=json.loads((b.LOCAL/'contexts.json').read_text())
    b.validate(rows)
    cfg=b.recipe("curriculum")
    assert cfg["required"]==3 and not cfg["optimizer_reset"]
    held=None
    for n in cfg["stages"]:
        panels=b.panels(rows,n)
        ids={c["id"] for k,v in panels.items() if k!="train" for c in v}
        assert len(ids)==120 and not ids.intersection(c["id"] for c in panels["train"])
        assert held is None or held==ids
        held=ids
        assert len(set(c["family"] for c in panels["train"]))==n
        assert Counter(b.pass_order(random.Random(0),n))=={j:1 if j<n-3 else 3 for j in range(n)}


def test_resume_remapped(tmp_path):
    model,cs,_=fixture("shared")
    rows=[dict(c,split=s,family=s) for s in ("old","train","cross","new","words") for c in cs[:4]]
    mem=w.make_memories(model,dict(arm="shared",layers_zero_based=[0,1]))
    opt=torch.optim.AdamW(mem.parameters(),lr=1e-4,betas=(0.9,0.95),weight_decay=0.)
    for p in mem.parameters():
        p.grad=torch.ones_like(p)
    opt.step()
    for state in opt.state.values():
        state["step"].fill_(3576)
    path=tmp_path/"parent.pt"
    torch.save(dict(memory=mem.state_dict(),optimizer=opt.state_dict(),step=1956,
                    config=dict(arm="shared",condition="tiny",parent_sha256=w.B16)),path)
    cfg=dict(b.recipe("curriculum"),layers_zero_based=[0,1],stages=[1],steps=1,
             max_passes=1,probe_every=1,kv_window=16,warm_sha256=w.file_sha256(path),parent_condition="tiny")
    def panel(data,n):
        return {s:[c for c in data if c["split"]==s] for s in ("train","old","cross","new","words")}
    r=w.fit(model,rows,cfg,tmp_path,time.time(),lambda **kw:None,path,panel,lambda rng,n:[0])
    assert r["optimizer_step"]==3577 and not r["target_reached"]
    assert json.loads((tmp_path/"order.json").read_text())==["train"]
    saved=torch.load(tmp_path/"memory.pt",weights_only=True)
    mem.load_state_dict(saved["memory"])
    final=json.loads((tmp_path/"results.json").read_text())["final"]
    for k,subset in panel(rows,1).items():
        assert final[k]==w.score(model,mem,subset,k,cfg)
        assert torch.load(tmp_path/f"1-{k}-traces.pt",weights_only=True)
