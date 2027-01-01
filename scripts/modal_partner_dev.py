"""Read-only shared memory development comparison."""

import json
import tempfile
import time
from pathlib import Path

import modal
import torch
from tokenizers import Tokenizer

from architectures.taal.qwen.head_memory import make_memories
from evaluation.models import load_model
from evaluation.storage import file_sha256
from evaluation.legacy.taal import retrieval_suite as suite
from scripts.cloud_training import source_fingerprint
from scripts.modal_binding_lora import diagnostic_config, verify_inference_checkpoint
from scripts.modal_ruler_initialization import verify_backbone
from scripts.modal_training import ROOT, artifacts, image

NAME = "taal-partner-dev-30-36-dec12"
LOCAL = ROOT / "experiment_results/taal/102_partner_dev_2026-12-12"
PARENT = Path(
    "/artifacts/checkpoints/hillclimb-hard-replay-dec03-train/step-16-immutable"
)
STAGES = Path("/artifacts/output/balanced-partners-curriculum-dec12-v1")
EXPECTED = {
    30: (4200, "573b9bec79a2b90a1a8c60afb72ba766397642350baea9d155a0e6d571f13fbe"),
    36: (5406, "77445ac4cd536c1e477216c075557415b0aa89376bb9edc5b4c4dd8919aba8c4"),
}
app = modal.App(NAME, include_source=False)
dev_image = image.add_local_dir(ROOT / "output/retrieval-suite-v1/dev", "/dev-panels")


def load_dev(path):
    selected = {}
    for k, sha in suite.FROZEN["dev"].items():
        rows = list(map(json.loads, (path / f"{k}.jsonl").read_text().splitlines()))
        assert suite.digest(rows) == sha
        selected[k] = rows
    return selected


def run_panels(model, mem, tok, selected):
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        suite.evaluate(model, mem, tok, selected, out)
        return {f.stem: json.loads(f.read_text()) for f in out.glob("*.json")}


@app.function(
    image=dev_image,
    gpu="A100-40GB",
    timeout=720,
    retries=0,
    max_containers=1,
    volumes={"/artifacts": artifacts.with_mount_options(read_only=True)},
    cpu=2,
    memory=32768,
)
def compare(source):
    start = time.monotonic()
    assert source == source_fingerprint(ROOT)
    selected = load_dev(Path("/dev-panels"))
    verify_inference_checkpoint(
        PARENT, "77b2092ddf7a8d9112cadd7eb43b16890fb0ff0a8481d54e219486655fb6efb8"
    )
    tok = Tokenizer.from_file(str(PARENT / "tokenizer.json"))
    for rows in selected.values():
        for r in rows:
            ids = r["prompt_input_ids"]
            assert tok.encode(
                tok.decode(ids) + " " + r["answer"], add_special_tokens=False
            ).ids == ids + [r["answer_id"]]
    model = load_model(str(PARENT), diagnostic_config(PARENT, 128), dtype=torch.float32)
    result = {
        "source": source,
        "dev": suite.FROZEN["dev"],
        "tokenizer": file_sha256(PARENT / "tokenizer.json"),
        "backbone": verify_backbone(model, PARENT),
    }
    model.cuda().eval()
    for n, (step, sha) in EXPECTED.items():
        path = STAGES / f"stage-{n}.pt"
        assert file_sha256(path) == sha
        ck = torch.load(path, map_location="cpu", weights_only=True)
        cfg = ck["config"]
        assert (
            cfg["arm"] == "shared"
            and cfg["kv_window"] == 128
            and cfg["backbone"] == result["backbone"]
        )
        assert cfg["initial_optimizer_step"] + ck["step"] == step
        mem = make_memories(model, cfg).cuda().eval()
        mem.load_state_dict(ck["memory"], strict=True)
        print("Scoring", n, step, flush=True)
        tick = time.monotonic()
        run = run_panels(model, mem, tok, selected)
        result[str(n)] = dict(run, step=step, sha=sha, seconds=time.monotonic() - tick)
        print(n, run["scores"]["multi_fact"]["overall"], flush=True)
    result["seconds"] = time.monotonic() - start
    return result
