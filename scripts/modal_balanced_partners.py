"""Twelve-word partner balancing, with fixed evaluation panels."""
import json
from collections import Counter
from pathlib import Path
import modal
from scripts.modal_vocabulary import run_arm, validate, recipe as prior, LIMIT
from scripts.modal_training import ROOT, volumes, image as base
from scripts.cloud_training import source_fingerprint
from evaluation.storage import file_sha256

NAME="taal-balanced-partners-dec12"
STAGE0=Path("output/vocabulary-curriculum-dec12-v1/stage-24.pt")
SHA="3cbba87f21b23a8ce3caac12a740088e444937b6399f965cb46f782c4bc0ba02"
LOCAL=ROOT/"experiment_results/taal/100_balanced_partners_2026-12-12"
DATA=Path("/balance.json")
image=base.add_local_file(LOCAL/"contexts.json",str(DATA))
app=modal.App(NAME,include_source=False)
MATCHINGS=[
    [(6,8),(7,10),(9,11)],
    [(6,9),(7,11),(8,10)],
    [(6,10),(7,9),(8,11)],
    [(6,11),(7,8),(9,10)],
]


def recipe(arm):
    assert arm=="curriculum"
    return dict(prior(arm), condition="balanced", parent_step=1956,parent_condition="vocabulary",
                steps=3600, stages=[27,30,33,36],max_passes=24,probe_every=2,
                initial_optimizer_step=3576,warm_sha256=SHA,matchings=MATCHINGS)


def panels(cs,n):
    result={s:[c for c in cs if c["split"]==s] for s in ("train","old","cross","words")}
    by_pair={}
    for c in cs:
        if c["split"]=="new":
            by_pair.setdefault(tuple(sorted(c["labels"])),[]).append(c)
    for idx,group in enumerate(MATCHINGS):
        for pair in group:
            rows=by_pair.pop(pair)
            if idx<(n-24)//3:
                result["train"].extend(dict(c,split="train") for c in rows)
    assert set(by_pair)=={(6,7),(8,9),(10,11)}
    result["new"]=[c for rows in by_pair.values() for c in rows]
    counts=Counter(x for c in result["train"][::4] for x in c["labels"])
    assert counts=={i:6 if i<6 else 2+(n-24)//3 for i in range(12)}
    return result


def pass_order(rng,n):
    pool=list(range(n))+list(range(n-3,n))*2
    return rng.sample(pool,len(pool))


@app.function(image=image,cpu=1,timeout=120,retries=0)
def preflight():
    cs=json.loads(DATA.read_text())
    validate(cs)
    for n in recipe("curriculum")["stages"]:
        panels(cs,n)
    return source_fingerprint(ROOT),file_sha256(DATA)


@app.function(image=image,gpu="A100-40GB",cpu=2,memory=32768,volumes=volumes,
              timeout=LIMIT,retries=0,max_containers=1,single_use_containers=True)
def train(request,parent,digest,arm):
    return run_arm(request,parent,digest,arm,recipe(arm),STAGE0,DATA,"balanced-partners",panels,pass_order)
