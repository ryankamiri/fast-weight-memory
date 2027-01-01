"""Shared memory staged pair generalization."""

import json, random, time
from scripts.modal_shared_transfer import score
from pathlib import Path
import modal
import torch
from tokenizers import Tokenizer
from architectures.taal.qwen.head_memory import make_memories
from evaluation.models import load_model
from evaluation.storage import atomic_json, file_sha256
from scripts.modal_binding_lora import verify_inference_checkpoint, diagnostic_config
from scripts.modal_ruler_initialization import verify_backbone
from scripts.modal_matched_memory import claim, persist_summary
from scripts.modal_training import artifacts, volumes, ROOT, image as base
from scripts.cloud_training import source_fingerprint
from scripts.modal_qwen_heads import recipe as prior, advance, B16

from scripts.modal_pair_interference import restore, check_steps, recipe as parent_recipe

NAME = "taal-shared-curriculum-dec12"
LIMIT = 1800
STAGE0 = Path("output/b2-stability-overlap-dec12-v1/step-188.pt")
SHA = "718bfb6031881b77c043552b21eaf71d0003899b01a46faf20695c2fe4769e23"
LOCAL = ROOT / "experiment_results/taal/94_shared_curriculum_2026-12-12"
DATA = Path("/stability.json")
image = base.add_local_file(LOCAL / "contexts.json", str(DATA))
app = modal.App(NAME, include_source=False)



def recipe(arm):
    assert arm=="curriculum"
    return dict(parent_recipe("overlap",True),condition=arm,steps=1008,train_limit=1600,hard_timeout=LIMIT,
                milestones=[144,336,624,1008],stages=[[6,24],[12,16],[24,12],[48,8]],
                initial_optimizer_step=476,warm_sha256=SHA)


def validate(cs):
    assert len(cs)==288 and len({c["id"] for c in cs})==288
    assert len({tuple(q["prompt_input_ids"]) for c in cs for q in c["questions"]})==576
    pairs=[]
    for i in range(0,len(cs),4):
        group=cs[i:i+4]
        assert len({(tuple(c["fact_order"]),tuple(c["labels"])) for c in group})==4
        pair=frozenset(group[0]["labels"])
        pairs.append(pair)
        for c in group:
            assert c["split"]==("train" if i<192 else "pairs" if i<240 else "words")
            assert c["family"]==group[0]["family"] and set(c["labels"])==pair
            for j,q in enumerate(c["questions"]):
                ids=q["prompt_input_ids"]
                pos=c["fact_spans"][j][0]
                assert len(ids)==253 and ids[:216]==c["prefix_ids"] and ids[pos]==q["answer_id"]
                assert ids[pos-3]==ids[229]==ids[246]==32+j
    assert len(set(pairs))==72 and pairs[:3]==[{0,1},{0,3},{3,5}] and {1,3} in pairs[48:60]
    assert set().union(*pairs[:48])==set().union(*pairs[48:60])==set(range(12))
    assert set().union(*pairs[60:]).isdisjoint(range(12))


def schedule(cfg):
    rng=random.Random(cfg["seed"])
    return [(n,4*j) for n,count in cfg["stages"] for _ in range(count) for j in rng.sample(range(n),n)]


def panels(cs,n):
    train=cs[:4*n]
    known=set().union(*(c["labels"] for c in train))
    return dict(train=train,pairs=[c for c in cs if c["split"]=="pairs" and set(c["labels"])<=known],
                words=[c for c in cs if c["split"]=="words"])


@app.function(image=image, cpu=1, timeout=120, retries=0)
def preflight():
    validate(json.loads(DATA.read_text()))
    return source_fingerprint(ROOT), file_sha256(DATA)


def fit(model, cs, cfg, out, start, progress, parent=STAGE0):
    model.eval().requires_grad_(False)
    torch.manual_seed(cfg["seed"])
    mem = make_memories(model, cfg)
    if cfg["initialization"] == "warm":
        assert file_sha256(parent) == cfg["warm_sha256"]
        ck = torch.load(parent, map_location="cpu", weights_only=True)
        assert (
            ck["step"] == 188 and ck["config"]["condition"]=="overlap"
            and ck["config"]["arm"] == "shared"
            and ck["config"]["parent_sha256"] == B16
        )
        mem.load_state_dict(ck["memory"], strict=True)
    mem.to(next(model.parameters()).device)
    cfg["trainable"] = sum(p.numel() for p in mem.parameters())
    opt = torch.optim.AdamW(
        mem.parameters(), lr=cfg["lr"], betas=tuple(cfg["betas"]), weight_decay=0.0
    )
    restore(opt,ck,cfg["initial_optimizer_step"])
    order=schedule(cfg)
    assert len(order)==cfg["steps"]
    atomic_json(out/"order.json",[cs[j]["family"] for n,j in order])
    cfg["order_sha256"]=file_sha256(out/"order.json")
    atomic_json(out/"design.json",cfg)
    history=[]
    def probe(i,n):
        scores={}
        for name,rows in panels(cs,n).items():
            traces=[] if i==len(order) else None
            scores[name]=score(model,mem,rows,name,cfg,traces)
            if traces is not None:
                torch.save(traces,out/f"{name}-traces.pt")
        if i==0 and cfg["steps"]==1008:
            assert scores["train"]["correct"]==24
        history.append(dict(step=i,size=n,scores=scores))
        atomic_json(out/"milestones.json",history)
        progress(phase="probe",step=i,optimizer_step=476+i,examples_seen=i*8,size=n,
                 correct={k:v["correct"] for k,v in scores.items()},both={k:v["both_keys"] for k,v in scores.items()})
    probe(0,3)
    with (out/"training.jsonl").open("x") as log:
        for i,(n,j) in enumerate(order,1):
            if time.time()-start>cfg["train_limit"]:
                raise TimeoutError("Training cutoff reached")
            items=[(k,h) for k in range(j,j+4) for h in (0,1)]
            stats=advance(model,mem,cs,items,opt,cfg)
            row=dict(step=i,optimizer_step=476+i,family=cs[j]["family"],size=n,examples_seen=i*8,**stats)
            log.write(json.dumps(row,allow_nan=False)+chr(10))
            log.flush()
            if i in (1,2,8) or i%64==0:
                progress(phase="training",**row)
            if i in cfg["milestones"]:
                check_steps(opt,i+476)
                torch.save(dict(memory=mem.state_dict(),optimizer=opt.state_dict(),step=i,config=cfg),
                           out/("memory.pt" if i==len(order) else f"step-{i}.pt"))
                probe(i,n)
    atomic_json(out/"results.json",dict(steps=i,design=cfg,final=history[-1]["scores"],milestones=history))
    return dict(step=i,target_reached=i==cfg["steps"],optimizer_step=476+i,examples_seen=i*8)


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=2,
    memory=32768,
    volumes=volumes,
    timeout=LIMIT,
    retries=0,
    max_containers=2,
    single_use_containers=True,
)
def train(request, parent, digest, arm):
    start = time.time()
    run, out = claim(request, "shared-curriculum", LIMIT / 3600)
    cfg = recipe(arm)
    summary = dict(arm=arm, complete=False)

    def progress(**data):
        summary.update(data)
        summary["elapsed"] = time.time() - start
        atomic_json(out / "live-progress.json", summary)
        artifacts.commit()
        print(json.dumps(summary), flush=True)

    try:
        path = Path(parent["path"])
        verify_inference_checkpoint(path, parent["sha256"])
        assert (
            file_sha256(path / "model.safetensors") == B16
            and file_sha256(DATA) == digest
        )
        cs = json.loads(DATA.read_text())
        validate(cs)
        tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        for c in cs:
            for q in c["questions"]:
                assert tok.encode(" " + q["answer"], add_special_tokens=False).ids == [
                    q["answer_id"]
                ]
        model = load_model(str(path), diagnostic_config(path, 128), dtype=torch.float32)
        assert not model.config.lora_rank
        cfg.update(
            source_sha256=run.source_sha256,
            backbone=verify_backbone(model, path),
            parent=parent,
            parent_sha256=B16,
            dataset_sha256=digest,
        )
        progress(phase="verified")
        result = fit(model.cuda(), cs, cfg, out, start, progress)
        verify_backbone(model, path)
        assert (
            file_sha256(path / "model.safetensors") == B16
            and file_sha256(STAGE0) == SHA
        )
        summary.update(result, phase="completed", complete=True, parent_unchanged=True)
        return summary
    except Exception as err:
        summary["error"] = repr(err)
        raise
    finally:
        summary["gpu_estimate_usd"] = (time.time() - start) * 3 / 3600
        persist_summary(out, summary, start)
