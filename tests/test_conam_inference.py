"""Exercise the production reader against training on a tiny offline backbone."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from architectures.conam.checkpoint import tiny_host
from architectures.conam.memory import WINDOW
from architectures.conam.model import STOP_POSITIONS, CoNAM
from inference.conam import answer, load_model, prefill
from training.conam.curriculum import recipe
from training.conam.fit import Fit
from training.conam.train import train

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "training/configs/conam/example.yaml"


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    path = tmp_path_factory.mktemp("models") / "tiny"
    train(recipe(CONFIG), None, None, "cpu", path)
    return path


def test_runtime_is_independent_of_training_and_archives(run):
    program = """
import sys
from pathlib import Path

class RejectResearchCode:
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in {'training', 'scripts', 'data', 'evaluation'}:
            raise AssertionError(name)
        if name.startswith(('architectures.taal', 'architectures.ttcd', 'architectures.titans')):
            raise AssertionError(name)

sys.meta_path.insert(0, RejectResearchCode())
from inference.conam import answer, load_model, prefill

model = load_model(Path(sys.argv[1]))
assert answer(model, prefill(model, [1, 2, 3, 4]), [5, 6])
"""
    subprocess.run(
        [sys.executable, "-c", program, str(run)], cwd=ROOT, check=True, timeout=120
    )


def test_inference_matches_teacher_forcing_across_block_boundaries(run):
    cfg = recipe(CONFIG)
    trainer = Fit(tiny_host(cfg), cfg)
    trainer.restore(run / "tiny-continuation.pt")
    net = load_model(run)
    assert not net.training and not any(p.requires_grad for p in net.parameters())
    assert torch.equal(net.direct.weight, trainer.head)
    assert not torch.equal(net.direct.weight, trainer.net.direct.weight)

    # More than two blocks, a local window spanning two boundaries and a short tail.
    passage = list(range(1, 3 * cfg["block"] + 4))
    reference, _ = trainer.net.write(torch.tensor([passage]))
    lengths = []
    hook = net.address.register_forward_pre_hook(
        lambda _, args: lengths.append(args[0].size(1))
    )
    banks = prefill(net, passage)
    hook.remove()
    assert max(lengths) <= cfg["block"] + WINDOW
    torch.testing.assert_close(banks, reference)
    assert all(
        len(pair) == 2 and not any(t.requires_grad for t in pair) for pair in banks
    )

    # Decode with the full training prefix as an independent reference.
    saved = [tuple(w.clone() for w in pair) for pair in banks]
    for question in ([1, 2, 3], [4, 5], [1, 2, 3]):
        prior = []
        for _ in range(5):
            ids = torch.tensor([question + prior])
            x, base, _ = trainer.net.retrieve(ids, len(prior) + 1, reference, [], 1)
            scores, _, halt = trainer.net.decode(x, base, trainer.head)
            token = cfg["eos"] if halt[0, -1] > 0 else scores[0, -1].argmax().item()
            prior.append(token)
            if token == cfg["eos"]:
                break
        assert answer(net, banks, question, 5) == prior
    torch.testing.assert_close(banks, saved, rtol=0, atol=0)


def test_first_token_and_stopping_rules(run):
    net = load_model(run)
    size = STOP_POSITIONS + 2
    x = torch.zeros(1, size, net.vocab.size(1))
    base = torch.ones(1, size, len(net.vocab))
    net.halt.zero_()
    net.halt[-1] = 0.5
    scores, direct, halt = net.decode(x, base, net.direct.weight)
    assert torch.equal(scores[:, 0, :-1], direct[:, 0, :-1])
    assert torch.equal(scores[:, 1:, :-1], (base + direct)[:, 1:, :-1])
    assert (scores[:, :, net.eos] < 0).all()
    assert halt.tolist() == [[0.0] * (STOP_POSITIONS - 1) + [8.0] * 3]
    banks = prefill(net, [1, 2])
    assert len(answer(net, banks, [3], 2)) == 2
    net.halt[-STOP_POSITIONS:] = 1.0
    assert answer(net, banks, [3]) == [net.eos]


def test_invalid_model_and_empty_inputs(run):
    cfg = recipe(CONFIG)
    for bad in ({"block": 0}, {"heads": 3}, {"heads": 0}, {"eos": 128}):
        with pytest.raises(ValueError):
            CoNAM(tiny_host(cfg), cfg | bad)
    net = load_model(run)
    with pytest.raises(ValueError, match="fresh backbone"):
        CoNAM(net.model, cfg)
    with pytest.raises(ValueError, match="already attached"):
        net.attach(2)
    with pytest.raises(ValueError, match="nonempty"):
        prefill(net, [])
    for question, limit in [([], 1), ([2], 0)]:
        with pytest.raises(ValueError, match="nonempty"):
            answer(net, [], question, limit)
    with pytest.raises(ValueError, match="passage"):
        answer(net, [], [1])


@pytest.mark.parametrize("fault", ["stale", "missing", "backbone"])
def test_incompatible_checkpoints_rejected(run, tmp_path, fault):
    cfg = json.loads((run / "recipe.json").read_text())
    path = tmp_path / "tiny-continuation.pt"
    state = torch.load(run / path.name, weights_only=True)
    if fault == "stale":
        cfg["block"] *= 2
    elif fault == "missing":
        del state["net"]["halt"]
    else:
        state["net"]["model.model.norm.weight"] = torch.ones(32)
    (tmp_path / "recipe.json").write_text(json.dumps(cfg))
    torch.save(state, path)
    with pytest.raises(
        ValueError, match="final stage|CoNAM parameters|frozen backbone"
    ):
        load_model(tmp_path)
