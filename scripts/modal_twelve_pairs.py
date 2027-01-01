"""Twelve balanced pairs, restored optimizer."""
import json
from pathlib import Path
import modal
from scripts.modal_matched_partners import run_arm, validate, recipe as prior, LIMIT
from scripts.modal_training import ROOT, volumes, image as base
from scripts.cloud_training import source_fingerprint
from evaluation.storage import file_sha256

NAME="taal-twelve-pairs-dec12"
STAGE0=Path("output/lower-lr-nine-dec12-v1/memory.pt")
SHA="4ab1da0c0141ce786c429c4e76117ae4c7eda78aaa732c639587bd2e179c2c9d"
LOCAL=ROOT/"experiment_results/taal/98_twelve_pairs_2026-12-12"
DATA=Path("/nine.json")
image=base.add_local_file(LOCAL/"contexts.json",str(DATA))
app=modal.App(NAME,include_source=False)


def recipe(arm):
    assert arm=="twelve"
    return dict(prior("nine"), condition=arm, steps=432, offset=0, parent_condition="nine", parent_step=108,
                initial_optimizer_step=1476, parent_lr=1e-4, lr=1e-4, warm_sha256=SHA,
                milestones=list(range(36,433,36)))


@app.function(image=image,cpu=1,timeout=120,retries=0)
def preflight():
    validate(json.loads(DATA.read_text()))
    return source_fingerprint(ROOT),file_sha256(DATA)


@app.function(image=image,gpu="A100-40GB",cpu=2,memory=32768,volumes=volumes,
              timeout=LIMIT,retries=0,max_containers=1,single_use_containers=True)
def train(request,parent,digest,arm):
    return run_arm(request,parent,digest,arm,recipe(arm),STAGE0,DATA,"twelve-pairs")
