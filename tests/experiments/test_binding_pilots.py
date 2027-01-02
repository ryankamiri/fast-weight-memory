from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import json
from jaxtyping import Float, Int
import torch
import pytest
from transformers import AutoTokenizer
from tests.experiments.test_fixed_readout import fixture
import scripts.modal_binding_pilots as w


def test_binding_gradient_and_gate(tmp_path):
    z: Float[torch.Tensor, "2 4"] = torch.zeros(2, 4, requires_grad=True)
    target: Int[torch.Tensor, "2"] = torch.tensor([0, 1])
    loss, nll, aux = w.objective(z, target, 1.0, 1.0)
    loss.backward()
    assert z.grad[0, 0] < 0 < z.grad[0, 1] and z.grad[1, 1] < 0 < z.grad[1, 0]
    assert w.objective(z.flip(0), target, 1.0, 1.0)[2] == aux
    model, c, _ = fixture()
    before = w.logits_for(model, c, [(0, 0)])
    w.install_gate(model)
    torch.testing.assert_close(w.logits_for(model, c, [(0, 0)]), before, atol=0, rtol=0)
    with torch.no_grad():
        model.model.layers[0].taal.neural_memory.binding_gate.weight.fill_(0.7)
    model.save_pretrained(tmp_path, safe_serialization=True)
    other = w.restore_gate(fixture()[0], tmp_path)
    torch.testing.assert_close(
        w.logits_for(other, c, [(0, 0)]), w.logits_for(model, c, [(0, 0)])
    )


def test_schedule():
    d = Path("experiment_results/taal")
    small, wide = [
        json.loads(next(d.glob(p + "/dataset/contexts.json")).read_text())
        for p in ("81_*", "80_*")
    ]
    tok = AutoTokenizer.from_pretrained(
        next(d.glob("79_*/tokenizer")), local_files_only=True
    )
    sets = w.stages(small, w.panel(small, wide, "rotating"), tok)
    assert [len(stage) for stage in sets] == [2, 4, 16, 4]
    for stage in sets:
        for batch in stage:
            assert len(batch) == 8 and all(len(ids) == 253 for ids, y in batch)
    assert sets[-1] == w.batches(small)
    assert all(len(set(y for _, y in b)) == 8 for stage in sets[:3] for b in stage)
    assert all("RECORDPROBE00B" not in tok.decode(ids) for b in sets[0] for ids, _ in b)


@pytest.mark.parametrize("arm", w.ARMS)
def test_pilots(arm, tmp_path, monkeypatch):
    model, cs, _ = fixture()
    rows = [
        dict(c, id=f"{split}{i}", split=split, labels=[i % 2, 1 - i % 2])
        for split in ["train", "val", "test"]
        for i, c in enumerate(cs * 2)
    ]
    model.config.lora_rank = 0
    monkeypatch.setattr(model, "cuda", lambda: model)
    original = w.recipe
    mocks = dict(
        claim=lambda *a: (SimpleNamespace(source_sha256="test"), tmp_path),
        verify_inference_checkpoint=Mock(),
        verify_backbone=lambda *args: {},
        file_sha256=lambda p: w.B16,
        checked_data=lambda *a: rows,
        panel=lambda small, wide, arm: small,
        stages=lambda *a: [w.batches(rows)] * 4,
        diagnostic_config=Mock(),
        load_model=lambda *a, **kw: model,
        AutoTokenizer=Mock(),
        artifacts=Mock(),
        persist_summary=Mock(),
        checkpoint=Mock(),
        recipe=lambda arm: dict(original(arm), steps=2, milestones=[1, 2]),
    )
    for k, v in mocks.items():
        monkeypatch.setattr(w, k, v)
    result = w.train.local({}, dict(path="tiny", sha256="mock"), "a", "b", arm)
    assert result["target_reached"] and result["steps"] == 2
    assert (tmp_path / "answer-driving-traces.pt").exists()
    assert (tmp_path / "visible.json").exists() == (arm == "assignment")
