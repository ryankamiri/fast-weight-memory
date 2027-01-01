"""Read-only paired next-token logit audit on frozen retrieval dev."""

import json
import time
from pathlib import Path
import modal
import torch
from scripts import modal_partner_dev as p
from architectures.taal.qwen.head_memory import hidden

NAME = "taal-query-margin-dec12"
LOCAL = p.ROOT / "experiment_results/taal/112_query_margin_2026-12-12"
app = modal.App(NAME, include_source=False)
RUNS = {
    "vocab24": (
        "balanced-vocabulary-24-dec12-v1",
        360,
        6120,
        "60d7a2eb393f01073de106b02881a399fa0b2ea1671f61351de09377946705b5",
    ),
    "vocab48": (
        "balanced-vocabulary-48-dec12-v1",
        480,
        6600,
        "5d626f1146f0baec461df5d04a419ebb2d3d26a17e62aba1264233a0646e8a5b",
    ),
    "gradual48": (
        "gradual-six-double-replay-dec12-v1",
        480,
        6600,
        "bba4febf0d4113d9ca52c25cc2395b06a30acb8614729fa1cd1d8fc4b49cd9b7",
    ),
}


def validate(rows):
    assert len(rows) == 512 and len({r["history"] for r in rows}) == 256
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        assert a["history"] == b["history"] and (a["query"], b["query"]) == (0, 1)
        assert a["answer_id"] != b["answer_id"]
        assert [
            j
            for j, (x, y) in enumerate(
                zip(a["prompt_input_ids"], b["prompt_input_ids"], strict=True)
            )
            if x != y
        ] == [229, 246]


@torch.inference_mode()
def measure(model, mem, rows):
    out = {}
    device = next(model.parameters()).device
    for j in range(0, len(rows), 16):
        batch = rows[j : j + 16]
        ids = torch.tensor([r["prompt_input_ids"] for r in batch], device=device)
        targets = torch.tensor([r["answer_id"] for r in batch], device=device)
        other = targets.view(-1, 2).flip(1).flatten()
        assert (targets != other).all()
        logits = model.lm_head(hidden(model, mem, ids, 128)[:, -1]).float()
        assert torch.isfinite(logits).all()
        top = logits.argmax(-1)
        ix = torch.arange(len(batch), device=device)
        a, b = logits[ix, targets], logits[ix, other]
        logits[ix, targets] = -torch.inf
        logits[ix, other] = -torch.inf
        z, idx = logits.max(1)
        for r, t, u, v, w, k in zip(
            batch,
            top.tolist(),
            a.tolist(),
            b.tolist(),
            z.tolist(),
            idx.tolist(),
            strict=True,
        ):
            out[r["example_id"]] = dict(
                top=t, correct=u, partner=v, outside=w, outside_id=k
            )
    assert len(out) == len(rows)
    json.dumps(out, allow_nan=False)
    return out


@app.function(
    image=p.dev_image,
    gpu="A100-40GB",
    timeout=360,
    retries=0,
    max_containers=1,
    volumes={"/artifacts": p.artifacts.with_mount_options(read_only=True)},
    cpu=2,
    memory=32768,
)
def compare(source):
    start = time.monotonic()
    assert source == p.source_fingerprint(p.ROOT)
    rows = p.load_dev(Path("/dev-panels"))["multi_fact"]
    validate(rows)
    p.verify_inference_checkpoint(
        p.PARENT, "77b2092ddf7a8d9112cadd7eb43b16890fb0ff0a8481d54e219486655fb6efb8"
    )
    model = p.load_model(
        str(p.PARENT), p.diagnostic_config(p.PARENT, 128), dtype=torch.float32
    )
    result = dict(
        source=source,
        dev=p.suite.FROZEN["dev"],
        backbone=p.verify_backbone(model, p.PARENT),
    )
    model.cuda().eval()
    for label, (run, step, opt, sha) in RUNS.items():
        path = Path("/artifacts/output") / run / f"step-{step}.pt"
        assert p.file_sha256(path) == sha
        ck = torch.load(path, map_location="cpu", weights_only=True)
        cfg = ck["config"]
        assert (
            cfg["backbone"] == result["backbone"]
            and cfg["condition"] == label
            and cfg["kv_window"] == 128
            and cfg["arm"] == "shared"
        )
        assert ck["step"] == step and {
            s["step"].item() for s in ck["optimizer"]["state"].values()
        } == {opt}
        mem = p.make_memories(model, cfg).cuda().eval()
        mem.load_state_dict(ck["memory"], strict=True)
        print("Measuring", label, opt, flush=True)
        result[label] = dict(sha=sha, rows=measure(model, mem, rows))
    result["seconds"] = time.monotonic() - start
    return result
