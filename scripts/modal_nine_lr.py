"""Matched continuation at reduced learning rate."""
import json
from pathlib import Path
import modal
from scripts.modal_matched_partners import run_arm, validate, recipe as prior, LIMIT
from scripts.modal_training import ROOT, volumes, image as base
from scripts.cloud_training import source_fingerprint
from evaluation.storage import file_sha256

NAME="taal-nine-lr-dec12"
STAGE0=Path("output/matched-partners-nine-dec12-v1/step-216.pt")
SHA="5e12a821f675994b23bf0bb6817ae516183b5024d377c36dec38726478b66502"
LOCAL=ROOT/"experiment_results/taal/97_nine_lr_2026-12-12"
DATA=Path("/nine.json")
image=base.add_local_file(LOCAL/"contexts.json",str(DATA))
app=modal.App(NAME,include_source=False)


def recipe(arm):
    assert arm=="nine"
    return dict(prior(arm), steps=108, offset=216, parent_condition="nine", parent_step=216,
                initial_optimizer_step=1368, parent_lr=3e-4, lr=1e-4, warm_sha256=SHA,
                milestones=list(range(18,109,18)))


@app.function(image=image,cpu=1,timeout=120,retries=0)
def preflight():
    validate(json.loads(DATA.read_text()))
    return source_fingerprint(ROOT),file_sha256(DATA)


@app.function(image=image,gpu="A100-40GB",cpu=2,memory=32768,volumes=volumes,
              timeout=LIMIT,retries=0,max_containers=1,single_use_containers=True)
def train(request,parent,digest,arm):
    return run_arm(request,parent,digest,arm,recipe(arm),STAGE0,DATA,"nine-lr")
