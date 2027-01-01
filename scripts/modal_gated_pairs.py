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

NAME = "taal-gated-pairs-dec12"
LIMIT = 2400
STAGE0 = Path("output/b2-stability-overlap-dec12-v1/step-188.pt")
SHA = "718bfb6031881b77c043552b21eaf71d0003899b01a46faf20695c2fe4769e23"
LOCAL = ROOT / "experiment_results/taal/95_gated_pairs_2026-12-12"
DATA = Path("/stability.json")
image = base.add_local_file(LOCAL / "contexts.json", str(DATA))
app = modal.App(NAME, include_source=False)



from scripts.modal_shared_curriculum import panels, validate


def recipe(arm):
    assert arm=="curriculum"
    cfg = parent_recipe("overlap",True)
    cfg.pop("milestones")
    return dict(cfg, condition="gated", steps=1728,train_limit=2150,hard_timeout=LIMIT,
                stages=[3,4,5,6],max_passes=96,probe_every=4,required=3,
                initial_optimizer_step=476,warm_sha256=SHA)


def next_streak(streak,z,n):
    assert z["questions"]==8*n and z["contexts"]==4*n
    if z["correct"]==8*n and z["both_keys"]==4*n:
        return streak+1
    return 0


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
    rng=random.Random(cfg["seed"])
    order=[]
    history=[]
    i=0
    atomic_json(out/"design.json",cfg)

    def save(name):
        check_steps(opt,476+i)
        torch.save(dict(memory=mem.state_dict(),optimizer=opt.state_dict(),step=i,config=cfg),out/name)

    with (out/"training.jsonl").open("x") as log:
        for n in cfg["stages"]:
            subsets=panels(cs,n)
            streak=0
            for epoch in range(cfg["max_passes"]+1):
                if epoch:
                    for pair in rng.sample(range(n),n):
                        if time.time()-start>cfg["train_limit"]:
                            save("cutoff.pt")
                            raise TimeoutError("Saved partial continuation")
                        j=4*pair
                        items=[(k,h) for k in range(j,j+4) for h in (0,1)]
                        stats=advance(model,mem,cs,items,opt,cfg)
                        i+=1
                        order.append(cs[j]["family"])
                        row=dict(step=i,optimizer_step=476+i,family=order[-1],size=n,epoch=epoch,examples_seen=i*8,**stats)
                        log.write(json.dumps(row,allow_nan=False)+chr(10))
                        log.flush()
                        if i==1 or i%64==0:
                            progress(phase="training",**row)
                if epoch%cfg["probe_every"]:
                    continue
                check_steps(opt,476+i)
                z=score(model,mem,subsets["train"],"train",cfg)
                if i==0 and cfg["steps"]==1728:
                    assert z["correct"]==24
                if epoch:
                    streak=next_streak(streak,z,n)
                passed=streak>=cfg["required"]
                end=passed or epoch==cfg["max_passes"]
                scores={"train":z}
                if not epoch or end:
                    for name,rows in subsets.items():
                        traces=[] if end else None
                        if end or name!="train":
                            scores[name]=score(model,mem,rows,name,cfg,traces)
                        if end:
                            torch.save(traces,out/f"{n}-{name}-traces.pt")
                    if end:
                        assert scores["train"]["tokens"]==z["tokens"]
                        save(f"stage-{n}.pt")
                history.append(dict(step=i,size=n,epoch=epoch,streak=streak,passed=passed,scores=scores))
                atomic_json(out/"milestones.json",history)
                progress(phase="probe",step=i,optimizer_step=476+i,examples_seen=i*8,size=n,epoch=epoch,
                         correct=z["correct"],both=z["both_keys"],streak=streak)
                if end:
                    break
            if not passed:
                break
    save("memory.pt")
    atomic_json(out/"order.json",order)
    atomic_json(out/"results.json",dict(steps=i,design=cfg,final=scores,milestones=history))
    return dict(step=i,target_reached=passed and n==6,optimizer_step=476+i,examples_seen=i*8,
                stop_reason="solved" if passed else "stage_cap",size=n)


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
    run, out = claim(request, "gated-pairs", LIMIT / 3600)
    cfg = recipe(arm)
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
