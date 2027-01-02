"""CPU checks for the two frozen training paths. No original models or studies required."""

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import yaml

from architectures.conam.checkpoint import tiny_host
from architectures.conam.memory import update
from training.conam.curriculum import (
    audit_stage,
    batches,
    check_files,
    recipe,
    render_word,
    story_batch,
)
from training.conam.fit import Fit
from training.conam.objectives import word_loss
from training.conam.train import main, train

CONFIG = Path(__file__).resolve().parents[1] / "training/configs/conam"


def test_frozen_recipe_and_source_drift(tmp_path):
    cfg = recipe(CONFIG / "ruler.yaml")
    cfg["stages"][0]["steps"] += 1
    path = tmp_path / "changed.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="differs"):
        recipe(path)
    src = tmp_path / cfg["stages"][0]["data"]
    src.parent.mkdir()
    src.write_bytes(b"{}")
    with pytest.raises(ValueError, match="SHA-256"):
        check_files(cfg, tmp_path)


def test_mid_epoch_resume_and_batch_digest():
    cfg = recipe(CONFIG / "ruler.yaml")
    data = {
        "C": [
            {"ctx": [i], "rows": [{"q": [2], "y": [3, 4], "pos": 1}]} for i in range(10)
        ]
    }
    start, resume = cfg["stages"][:2]
    combined = dict(start, steps=360)
    assert list(batches(cfg, start, data)) + list(batches(cfg, resume, data)) == list(
        batches(cfg, combined, data)
    )
    before = audit_stage(cfg, start, data)
    data["C"][3]["rows"][0]["pos"] = 0
    assert audit_stage(cfg, start, data)["sha256"] != before["sha256"]


def test_recorded_mastery_and_replay_schedule():
    stages = recipe(CONFIG / "ruler.yaml")["stages"]
    mastery, replay = (
        next(s for s in stages if s["mode"] == mode) for mode in ("mastery", "replay")
    )
    data = {str(size): [size] * 2592 for size in (1, 2, 4)}
    assert [render_word(data, mastery, i, 0) for i in (215, 216, 1295)] == [1, 2, 2]
    assert [render_word(data, replay, i, 0) for i in (4, 5, 2590, 2591)] == [1, 2, 2, 2]


def test_story_permutation_preserves_filler_and_tracks_last_room():
    story = {
        "short": [5, 5, 6, 7],
        "pos": {"short": [1, 2, 3]},
        "last": [2, 1],
        "qs": [[10], [11]],
    }
    data = {"rooms": [5, 6, 7], "train": {"qa1-1k": [story]}}
    stage = next(
        s
        for s in recipe(CONFIG / "babilong.yaml")["stages"]
        if s["run_id"] == "AllPeople"
    )
    batch = story_batch(data, stage, 0, 127)
    assert {b["ctx"][3] for b in batch} == {5, 6, 7}
    for b in batch:
        assert b["ctx"][0] == 5
        assert [row["y"] for row in b["rows"]] == [
            [b["ctx"][3], 127],
            [b["ctx"][2], 127],
        ]
    assert story["short"] == [5, 5, 6, 7]


@pytest.mark.parametrize("task,total", [("ruler", 17984), ("babilong", 2736)])
def test_plan_needs_no_external_files(task, total, capsys, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    main([task, "--plan"])
    plan = capsys.readouterr().out
    assert f"{total} total updates" in plan
    for i, stage in enumerate(recipe(CONFIG / f"{task}.yaml")["stages"], 1):
        assert stage["name"].startswith(f"{i:02}-") and stage["name"] in plan
    assert not list(tmp_path.iterdir())


def test_single_command_builds_once_then_reuses_verified_data(tmp_path, monkeypatch):
    from unittest.mock import Mock

    monkeypatch.chdir(tmp_path)
    build = Mock(side_effect=lambda sources, stories, root: root.mkdir(parents=True))
    fit, verify = Mock(), Mock()
    monkeypatch.setattr("data.conam.reproduce.reproduce", build)
    monkeypatch.setattr("training.conam.train.train", fit)
    monkeypatch.setattr("training.conam.train.verify", verify)
    assets = ["--sources", "inputs", "--stories", "stories"]
    main(["ruler", *assets, "--verify-only"])
    verify.assert_called_once()
    fit.assert_not_called()
    main(["babilong", *assets, "--output", "out"])
    data = Path("datasets/conam-replay")
    build.assert_called_once_with(Path("inputs"), Path("stories"), data)
    fit.assert_called_once_with(
        recipe(CONFIG / "babilong.yaml"),
        data,
        Path("inputs/146_qwen3"),
        "cuda",
        Path("out"),
        None,
    )


def test_renaming_a_stage_preserves_old_checkpoints(tmp_path):
    old = recipe(CONFIG / "example.yaml")
    train(old, None, None, "cpu", tmp_path / "old")
    updated = recipe(CONFIG / "example.yaml")
    for i, stage in enumerate(updated["stages"]):
        stage.update(run_id=stage["name"], name=f"renamed-{i}")
    train(
        updated, None, None, "cpu", tmp_path / "new", tmp_path / "old/tiny-retrieval.pt"
    )
    assert (tmp_path / "new/renamed-1.pt").is_file()


def test_write_matches_gradient_of_weighted_dot_product():
    rng = torch.Generator().manual_seed(42)
    a, b = (torch.randn(2, 3, 3, generator=rng, requires_grad=True) for _ in range(2))
    k, v = torch.randn(2, 1, 2, 4, 3, generator=rng)
    strength = torch.rand(1, 2, 4, 1, generator=rng)
    beta = torch.rand(1, 2, 1, 1, generator=rng)
    previous = (a.detach(), b.detach())
    new, velocity = update(((a, b), previous), k, v, strength, beta)
    objective = -((F.silu(k @ a) @ b) * v * strength).sum() / 4
    grads = torch.autograd.grad(objective, (a, b))
    for w, grad, vel, weight in zip(previous, grads, velocity, new, strict=True):
        torch.testing.assert_close(vel, beta * w - grad)
        torch.testing.assert_close(weight, F.normalize(w + vel, dim=-2))


def test_endpoint_loss_ignores_padded_eos():
    scores = torch.zeros(2, 3, 5)
    y = torch.tensor([[1, 4, 4], [1, 2, 4]])
    mask = torch.tensor([[True, True, False], [True, True, True]])
    halt = torch.zeros(2, 3)
    expected = word_loss(scores, halt, y, mask, 4, True)
    halt[0, 2] = 1000
    assert word_loss(scores, halt, y, mask, 4, True) == expected
    halt[0, 1] = -1000
    assert word_loss(scores, halt, y, mask, 4, True) > expected


@pytest.mark.parametrize(
    ("kind", "total", "end"), [("ruler", 17984, 17408), ("babilong", 2736, 2736)]
)
def test_all_stage_transitions(kind, total, end):
    cfg = recipe(CONFIG / f"{kind}.yaml")
    assert sum(s["steps"] for s in cfg["stages"]) == total
    assert cfg["stages"][-1]["offset"] + cfg["stages"][-1]["steps"] == end
    cfg.update(eos=127, memory_rank=4, backbone_rank=2)
    trainer = Fit(tiny_host(cfg), cfg)
    rooms = list(range(10, 16))
    batch = [
        {
            "ctx": [1, 2, t, 6],
            "rows": [{"q": [3, 4], "y": [t, 127], "pos": 2} for _ in range(2)],
        }
        for t in rooms
    ]
    offset = 0
    for stage in cfg["stages"]:
        if "reset" in stage:
            offset = 0
        stage.update(steps=1, offset=offset)
        trainer.begin(stage)
        if "reset" in stage:
            assert not trainer.opt.state
        loss, norm = trainer.step(stage, batch, rooms)
        assert loss > 0 and norm > 0
        offset += 1
        assert trainer.offset() == offset
    assert len(trainer.opt.param_groups) == 6
    assert all(p.grad is None for p in trainer.net.model.parameters())
    assert all(
        p.grad is not None
        for group in trainer.opt.param_groups
        for p in group["params"]
    )


def test_resume_reproduces_weights_and_adamw(tmp_path):
    cfg = recipe(CONFIG / "example.yaml")
    out = tmp_path / "uninterrupted"
    resumed = tmp_path / "resumed"
    train(cfg, None, None, "cpu", out)
    checkpoint = out / "tiny-retrieval.pt"
    train(cfg, None, None, "cpu", resumed, checkpoint)
    full, after = (
        torch.load(root / "tiny-continuation.pt", weights_only=True)
        for root in (out, resumed)
    )
    for key in ("stage", "index", "recipe"):
        assert full[key] == after[key]
    assert full["opt"]["param_groups"] == after["opt"]["param_groups"]
    for a, b in [
        (full["net"], after["net"]),
        (full["head"], after["head"]),
        (full["opt"]["state"], after["opt"]["state"]),
    ]:
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert not any(k.startswith("model.") for k in full["net"])
    with pytest.raises(FileExistsError):
        train(cfg, None, None, "cpu", out)
    cfg["seed"] += 1
    with pytest.raises(ValueError, match="same recipe"):
        train(cfg, None, None, "cpu", tmp_path / "wrong", checkpoint)
