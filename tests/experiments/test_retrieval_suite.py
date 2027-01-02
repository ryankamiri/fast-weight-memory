import json
from collections import Counter

import pytest
from tokenizers import Tokenizer

from architectures.taal.qwen.head_memory import make_memories
from evaluation.legacy.taal import retrieval_suite as suite
from tests.experiments.test_qwen_heads import fixture


@pytest.fixture(scope="module")
def tok():
    return Tokenizer.from_file(
        str(suite.RESULTS / "79_independent_reader_2026-12-11/tokenizer/tokenizer.json")
    )


def test_panels(tok):
    source = json.loads(suite.TEMPLATE.read_text())
    training = {frozenset(q["answer"] for q in c["questions"]) for c in source[:96]}
    suite.check_training(training)
    past = {tuple(q["prompt_input_ids"]) for c in source for q in c["questions"]}
    pairs = set()
    for split, expected in [("dev", 32), ("test", 512)]:
        rows = suite.panels(tok, dict(suite.load_config(), split=split))
        assert len(rows["single_fact"]) == expected
        multi = rows["multi_fact"]
        assert set(Counter(r["group"] for r in multi).values()) == {128}
        assert len({r["family"] for r in multi}) == 64
        assert set(Counter(r["history"] for r in multi).values()) == {2}
        edges = {frozenset(r["pair"]) for r in multi}
        assert len(edges) == 32 and not edges & pairs
        pairs.update(edges)
        for i in range(0, 512, 8):
            family = multi[i : i + 8]
            pair = frozenset(family[0]["pair"])
            assert (pair in training) == (family[0]["group"] == "seen")
            if pair not in training:
                with pytest.raises(ValueError):
                    suite.check_training([pair])
            assert (
                len(
                    {
                        (
                            r["query"],
                            r["answer"],
                            r["prompt_input_ids"].index(r["answer_id"]),
                        )
                        for r in family
                    }
                )
                == 8
            )
            for a, b in zip(family[::2], family[1::2]):
                assert a["prompt_input_ids"][:216] == b["prompt_input_ids"][:216]
                assert {a["answer"], b["answer"]} == pair
            for r in family:
                ids = tuple(r["prompt_input_ids"])
                assert ids not in past and ids.index(r["answer_id"]) in (34, 51)
                past.add(ids)
        pred = {r["example_id"]: [r["answer_id"]] for r in multi}
        pred[multi[0]["example_id"]] = [multi[1]["answer_id"]]
        score = suite.score(multi, pred, tok)["overall"]
        assert (
            score["correct"],
            score["both_correct"],
            score["complete_families"],
        ) == (511, 255, 63)
        pred.pop(multi[0]["example_id"])
        with pytest.raises(ValueError):
            suite.score(multi, pred, tok)


def test_switches(tok, tmp_path):
    for kind in ("single_fact", "multi_fact"):
        cfg = dict(
            suite.load_config(),
            single_fact=kind == "single_fact",
            multi_fact=kind == "multi_fact",
        )
        assert list(suite.freeze(tok, cfg, tmp_path / kind)) == [kind]
    bad = tmp_path / "bad.yaml"
    bad.write_text('split: dev\nsingle_fact: false\nmulti_fact: "false"\n')
    with pytest.raises(ValueError):
        suite.load_config(bad)


def test_local_shared_inference(tok, tmp_path):
    model, _, cfg = fixture("shared")
    mem = make_memories(model, cfg)
    rows = suite.panels(tok, suite.load_config())
    for k, n in (("single_fact", 4), ("multi_fact", 8)):
        rows[k] = [
            dict(r, prompt_input_ids=[x % 40 for x in r["prompt_input_ids"][:16]])
            for r in rows[k][:n]
        ]
    result = suite.evaluate(model, mem, tok, rows, tmp_path)
    assert json.loads((tmp_path / "scores.json").read_text()) == result
    assert result["multi_fact"]["overall"]["histories"] == 4
    assert result["single_fact"]["overall"]["families"] == 1
    assert len(json.loads((tmp_path / "multi_fact-predictions.json").read_text())) == 8
