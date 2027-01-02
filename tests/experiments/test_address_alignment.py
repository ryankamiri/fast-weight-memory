import copy, json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import pytest, torch
import scripts.modal_address_alignment as w
from tests.experiments.test_fixed_readout import fixture


def tiny():
    model, cs, _ = fixture()
    rows = []
    for split in ("train", "val", "test"):
        for a in (0, 1):
            for o in (0, 1):
                c = copy.deepcopy(cs[a])
                prefix = c["prefix_ids"]
                if o:
                    prefix[2], prefix[9] = prefix[9], prefix[2]
                for q in c["questions"]:
                    q["prompt_input_ids"][:24] = prefix
                c.update(
                    split=split,
                    id=f"{split}{a}{o}",
                    fact_spans=[[2, 3], [9, 10]][:: 1 - 2 * o],
                    labels=[a, 1 - a],
                )
                rows.append(c)
    model.config.lora_rank = 0
    return model, rows


def test_actual_corpus():
    cs = w.select(
        json.loads(
            next(
                Path("experiment_results/taal").glob("81_*/dataset/contexts.json")
            ).read_text()
        )
    )
    assert len(cs) == 52
    assert len({tuple(c["prefix_ids"]) for c in cs if c["split"] == "train"}) == 4


def test_native_and_contrastive():
    m, cs = tiny()
    cfg = dict(w.recipe("contrastive"), layers_zero_based=[0, 1])
    items = [(0, 0), (0, 1), (1, 0), (1, 1)]
    ref = w.logits_for(m, cs, items)
    s, loss, sim = w.run_batch(m, cs, items, cfg)
    torch.testing.assert_close(s, ref, rtol=0, atol=0)
    assert sim.shape == (4, 2, 2)
    expected = -torch.stack(
        [torch.log_softmax(v / 0.1, dim=-1)[:, j] for v, (_, j) in zip(sim, items)]
    ).mean()
    torch.testing.assert_close(loss, expected)


def test_oracle_uses_record_not_value(tmp_path):
    m, cs = tiny()
    cfg = dict(w.recipe("oracle"), layers_zero_based=[0, 1])
    w.install(m, cfg)
    items = [(i, j) for i in range(4) for j in (0, 1)]
    scores, _, sim = w.run_batch(m, cs, items, cfg)
    assert sim.argmax(2).tolist() == [[j, j] for _, j in items]
    _, _, rev = w.run_batch(m, cs, items, cfg, True)
    torch.testing.assert_close(sim.flip(2), rev)
    for c in cs:
        for q in c["questions"]:
            q["answer_id"] = 0
    torch.testing.assert_close(w.run_batch(m, cs, items, cfg)[0], scores)
    m.save_pretrained(tmp_path, safe_serialization=True)
    (tmp_path / "training_metadata.json").write_text(json.dumps(dict(design=cfg)))
    other, _ = tiny()
    w.restore(other, tmp_path)
    torch.testing.assert_close(w.run_batch(other, cs, items, cfg)[0], scores)


@pytest.mark.parametrize("arm", w.ARMS)
def test_worker(arm, tmp_path, monkeypatch):
    m, cs = tiny()
    monkeypatch.setattr(m, "cuda", lambda: m)
    recipe = w.recipe
    patches = dict(
        claim=lambda *args: (SimpleNamespace(source_sha256="local"), tmp_path),
        verify_inference_checkpoint=Mock(),
        verify_backbone=Mock(return_value={}),
        file_sha256=lambda p: w.B16,
        checked_data=lambda *args: cs,
        select=lambda c: c,
        diagnostic_config=Mock(),
        load_model=lambda *args, **kw: m,
        AutoTokenizer=Mock(),
        artifacts=Mock(),
        persist_summary=Mock(),
        checkpoint=Mock(),
        recipe=lambda a: dict(
            recipe(a), layers_zero_based=[0, 1], steps=4, milestones=[2, 4]
        ),
    )
    for k, v in patches.items():
        monkeypatch.setattr(w, k, v)
    z = w.train.local({}, dict(path="tiny", sha256="x"), "test", arm)
    assert z["target_reached"] and z["step"] == 4
    logs = [
        json.loads(l) for l in (tmp_path / "training.jsonl").read_text().splitlines()
    ]
    assert all(r["parameter_delta"] > 0 for r in logs)
    final = json.loads((tmp_path / "results.json").read_text())["final"]
    assert ("flipped_test" in final) == (arm == "oracle")
    assert (
        len(torch.load(tmp_path / "answer-driving-traces.pt", weights_only=True)) == 6
    )
