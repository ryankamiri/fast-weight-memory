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
from scripts.modal_qwen_heads import advance, B16

from scripts.modal_pair_interference import restore, check_steps, recipe as parent_recipe

NAME = "taal-matched-partners-dec12"
LIMIT = 900
STAGE0 = Path("output/gated-pairs-curriculum-dec12-v1/stage-6.pt")
SHA = "c7e89f406bdfed7e20c29bea21052963550f1679bcb4c5a336a21856cd26825e"
LOCAL = ROOT / "experiment_results/taal/96_matched_partners_2026-12-12"
DATA = Path("/stability.json")
image = base.add_local_file(LOCAL / "contexts.json", str(DATA))
app = modal.App(NAME, include_source=False)




def recipe(arm):
    assert arm in ("six","nine")
    cfg=parent_recipe("overlap",True)
    return dict(cfg,condition=arm,steps=324,train_limit=790,hard_timeout=LIMIT,
                milestones=list(range(54,325,54)),initial_optimizer_step=1152,warm_sha256=SHA)


def validate(cs):
    assert len(cs)==108 and len({c["id"] for c in cs})==108
    assert len({tuple(q["prompt_input_ids"]) for c in cs for q in c["questions"]})==216
    pairs=[]
    for i in range(0,len(cs),4):
        group=cs[i:i+4]
        pair=frozenset(group[0]["labels"])
        pairs.append(pair)
        assert len({(tuple(c["fact_order"]),tuple(c["labels"])) for c in group})==4
        for c in group:
            assert c["family"]==group[0]["family"] and set(c["labels"])==pair
            assert c["split"]==("original" if i<24 else "added" if i<36 else "held" if i<60 else "words")
            for j,q in enumerate(c["questions"]):
                ids=q["prompt_input_ids"]
                pos=c["fact_spans"][j][0]
                assert ids[:216]==c["prefix_ids"] and ids[pos]==q["answer_id"] and len(ids)==253
                assert ids[pos-3]==ids[229]==ids[246]==32+j
    assert len(set(pairs))==27 and set().union(*pairs[:15])==set(range(6))
    assert set().union(*pairs[15:]).isdisjoint(range(6))
    assert pairs[6:9]==[{1,3},{5,4},{0,2}]


def twelve_panels(cs):
    groups=[*range(9),9,12,13,10,11,14,*range(15,27)]
    ordered=[]
    for i,j in enumerate(groups):
        split="original" if i<9 else "added" if i<12 else "held" if i<15 else "words"
        ordered.extend(dict(c,split=split) for c in cs[4*j:4*j+4])
    return ordered


def schedule(cfg):
    n={"six":6,"nine":9,"twelve":12}[cfg["condition"]]
    rng=random.Random(cfg["seed"])
    assert cfg["steps"]%n==0
    offset=cfg.get("offset",0)
    assert offset%n==0
    return [4*j for _ in range((offset+cfg["steps"])//n) for j in rng.sample(range(n),n)][offset:]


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
            ck["step"] == cfg.get("parent_step",676) and ck["config"]["condition"]==cfg.get("parent_condition","gated")
            and ck["config"]["arm"] == "shared"
            and ck["config"]["parent_sha256"] == B16
        )
        mem.load_state_dict(ck["memory"], strict=True)
    mem.to(next(model.parameters()).device)
    cfg["trainable"] = sum(p.numel() for p in mem.parameters())
    opt = torch.optim.AdamW(
        mem.parameters(), lr=cfg.get("parent_lr",cfg["lr"]), betas=tuple(cfg["betas"]), weight_decay=0.0
    )
    restore(opt,ck,cfg["initial_optimizer_step"])
    for group in opt.param_groups:
        group["lr"]=cfg["lr"]
    initial=cfg["initial_optimizer_step"]
    if cfg["condition"]=="twelve":
        cs=twelve_panels(cs)
    order=schedule(cfg)
    atomic_json(out/"order.json",[cs[j]["family"] for j in order])
    cfg["order_sha256"]=file_sha256(out/"order.json")
    atomic_json(out/"design.json",cfg)
    history=[]
    def probe(i):
        check_steps(opt,initial+i)
        scores={}
        for k in ("original","added","held","words"):
            traces=[] if i==cfg["steps"] else None
            scores[k]=score(model,mem,cs,k,cfg,traces)
            if traces is not None:
                torch.save(traces,out/f"{k}-traces.pt")
        if i==0 and cfg.get("offset")==216 and cfg["steps"]==108:
            assert [scores[k]["correct"] for k in ("original","added")]==[48,22]
            assert scores["held"]["both_keys"]==14
        if i==0 and cfg["condition"]=="twelve" and cfg["steps"]==432:
            assert scores["original"]["correct"]==72
        if i==0 and cfg["steps"]==324:
            assert scores["original"]["correct"]==48
        history.append(dict(step=i,scores=scores))
        atomic_json(out/"milestones.json",history)
        progress(phase="probe",step=i,optimizer_step=initial+i,examples_seen=i*8,
                 correct={k:v["correct"] for k,v in scores.items()},both={k:v["both_keys"] for k,v in scores.items()})
    probe(0)
    with (out/"training.jsonl").open("x") as log:
        for i,j in enumerate(order,1):
            if time.time()-start>cfg["train_limit"]:
                raise TimeoutError("Training cutoff")
            stats=advance(model,mem,cs,[(k,h) for k in range(j,j+4) for h in (0,1)],opt,cfg)
            row=dict(step=i,optimizer_step=initial+i,family=cs[j]["family"],examples_seen=i*8,**stats)
            log.write(json.dumps(row,allow_nan=False)+chr(10))
            log.flush()
            if i in (1,8) or i%54==27:
                progress(phase="training",**row)
            if i in cfg["milestones"]:
                torch.save(dict(memory=mem.state_dict(),optimizer=opt.state_dict(),step=i,config=cfg),
                           out/("memory.pt" if i==len(order) else f"step-{i}.pt"))
                probe(i)
    atomic_json(out/"results.json",dict(steps=i,design=cfg,final=history[-1]["scores"],milestones=history))
    return dict(step=i,target_reached=i==cfg["steps"],optimizer_step=initial+i,examples_seen=i*8)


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
    return run_arm(request,parent,digest,arm,recipe(arm),STAGE0,DATA,"matched-partners")


def run_arm(request,parent,digest,arm,cfg,checkpoint,dataset,role):
    start = time.time()
    run, out = claim(request,role,LIMIT/3600)
    summary = dict(arm=arm, complete=False)

    def progress(**data):
        summary.clear()
        summary.update(data,arm=arm,complete=False)
        summary["elapsed"] = time.time() - start
        atomic_json(out / "live-progress.json", summary)
        artifacts.commit()
        print(json.dumps(summary), flush=True)

    try:
        path = Path(parent["path"])
        verify_inference_checkpoint(path, parent["sha256"])
        assert (
            file_sha256(path / "model.safetensors") == B16
            and file_sha256(dataset) == digest
        )
        cs = json.loads(dataset.read_text())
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
        result = fit(model.cuda(), cs, cfg, out, start, progress,checkpoint)
        verify_backbone(model, path)
        assert (
            file_sha256(path / "model.safetensors") == B16
            and file_sha256(checkpoint) == cfg["warm_sha256"]
        )
        summary.update(result, phase="completed", complete=True, parent_unchanged=True)
        return summary
    except Exception as err:
        summary["error"] = repr(err)
        raise
    finally:
        summary["gpu_estimate_usd"] = (time.time() - start) * 3 / 3600
        persist_summary(out, summary, start)
