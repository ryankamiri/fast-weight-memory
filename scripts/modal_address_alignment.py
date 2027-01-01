"""Tiny counterbalanced acquisition with learned or oracle memory addresses."""

import json
import time
from pathlib import Path
from types import MethodType
import modal
from jaxtyping import Float
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from evaluation.models import load_model
from evaluation.storage import atomic_json, file_sha256
from evaluation.legacy.taal.selection_acquisition import (
    initialize_arm,
    NativeFeatures,
    logits_for,
)
from scripts.modal_pair_coverage import B16, measure
from scripts.modal_fixed_readout import validate
from scripts.modal_independent_reader import checked_data
from scripts.modal_binding_lora import verify_inference_checkpoint, diagnostic_config
from scripts.modal_ruler_initialization import verify_backbone
from scripts.modal_matched_memory import claim, persist_summary
from scripts.modal_selection_acquisition import (
    image,
    checkpoint,
    recipe as prior_recipe,
)
from scripts.modal_training import artifacts, volumes

app = modal.App("taal-address-alignment-dec11", include_source=False)
ARMS = ("native", "contrastive", "oracle")
LIMIT = 1440


@app.function(image=image, cpu=1, timeout=120, retries=0)
def preflight():
    from scripts.cloud_training import source_fingerprint
    from scripts.modal_training import ROOT

    return source_fingerprint(ROOT)


def recipe(arm):
    assert arm in ARMS
    return prior_recipe("b16") | dict(
        arm=arm,
        steps=96,
        milestones=[8, 16, 32, 64, 96],
        training_cutoff_seconds=1120,
        hard_timeout_seconds=LIMIT,
        layers_zero_based=[12, 18, 24],
        temperature=0.1,
        alignment_weight=0.1 if arm == "contrastive" else 0.0,
        family="reader-train-00",
        oracle=arm == "oracle",
    )


def select(cs):
    rows = [c for c in cs if c["split"] != "train" or c["family"] == "reader-train-00"]
    assert [sum(c["split"] == s for c in rows) for s in ("train", "val", "test")] == [
        4,
        16,
        32,
    ]
    assert all(set(c["labels"]) == {0, 1} for c in rows if c["split"] == "train")
    for c in rows:
        assert c["key_names"] == ["RECORDPROBE00A", "RECORDPROBE00B"]
        for j, q in enumerate(c["questions"]):
            ids = q["prompt_input_ids"]
            pos = c["fact_spans"][j][0]
            assert len(ids) == 253 and ids[:216] == c["prefix_ids"]
            assert pos in (34, 51) and ids[pos] == q["answer_id"]
            assert ids[pos - 3] == ids[229] == ids[246] == 32 + j
    return rows


def install(model, cfg):
    if cfg["oracle"]:
        for i in cfg["layers_zero_based"]:
            mem = model.model.layers[i].taal.neural_memory
            w = mem.query_projection.weight
            mem.record_addresses = torch.nn.Parameter(
                torch.eye(2, w.shape[0], device=w.device, dtype=w.dtype)
            )


def restore(model, path):
    from safetensors.torch import load_file

    cfg = json.loads((Path(path) / "training_metadata.json").read_text())["design"]
    install(model, cfg)
    model.load_state_dict(load_file(str(Path(path) / "model.safetensors")), strict=True)
    return cfg


def intercept(mem, state, queries, keys, *args, **kwargs):
    tap = mem._address_tap
    start = tap["offset"]
    end = start + queries.shape[1]
    tap["offset"] = end
    # The two fact positions are common across the batch, but key identity follows fact order.
    for n, pos in enumerate(tap["positions"]):
        if start <= pos < end:
            if tap["oracle"]:
                keys = keys.clone()
                keys[:, pos - start] = tap["addresses"][tap["order"][:, n]]
            tap["keys"].append(keys[:, pos - start])
    if end == tap["length"]:
        if tap["oracle"]:
            queries = queries.clone()
            queries[:, -1] = tap["addresses"][tap["selector"]]
        tap["q"] = queries[:, -1]
    return type(mem)._process_chunk(mem, state, queries, keys, *args, **kwargs)


def run_batch(model, cs, items, cfg, flip=False):
    assert not model.is_gradient_checkpointing
    device = next(model.parameters()).device
    offset = model.config.num_persistent_tokens
    positions = sorted(s[0] + offset for s in cs[items[0][0]]["fact_spans"])
    assert len(set(positions)) == 2
    order = []
    for i, j in items:
        spans = cs[i]["fact_spans"]
        assert sorted(s[0] + offset for s in spans) == positions
        order.append(sorted(range(2), key=lambda k: spans[k][0]))
    order = torch.tensor(order, device=device)
    labels = torch.tensor([j for _, j in items], device=device)
    length = len(cs[items[0][0]]["questions"][0]["prompt_input_ids"]) + offset
    taps = []
    try:
        for l in cfg["layers_zero_based"]:
            mem = model.model.layers[l].taal.neural_memory
            assert "_process_chunk" not in vars(mem)
            tap = dict(
                offset=0,
                positions=positions,
                length=length,
                keys=[],
                order=order,
                oracle=cfg["oracle"],
                selector=1 - labels if flip else labels,
            )
            if cfg["oracle"]:
                tap["addresses"] = F.normalize(mem.record_addresses, dim=-1)
            mem._address_tap = tap
            mem._process_chunk = MethodType(intercept, mem)
            taps.append((mem, tap))
        scores = logits_for(model, cs, items).float()
    finally:
        for mem, _ in taps:
            del mem._process_chunk, mem._address_tap
    similarities = []
    for _, tap in taps:
        assert tap["offset"] == length and len(tap["keys"]) == 2
        keys = torch.stack(tap["keys"], 1)
        sim = (keys * tap["q"][:, None, :]).sum(-1)
        similarities.append(sim.gather(1, order.argsort(1)))
    sim = torch.stack(similarities, 1)
    align: Float[torch.Tensor, ""] = F.cross_entropy(
        (sim / cfg["temperature"]).flatten(0, 1), labels.repeat_interleave(len(taps))
    )
    return scores, align, sim


def advance(model, cs, items, opt, params, cfg, step):
    model.train()
    opt.zero_grad(set_to_none=True)
    layer = model.model.layers[cfg["layers_zero_based"][0]].taal.neural_memory
    probe = layer.record_addresses if cfg["oracle"] else layer.query_projection.weight
    old = probe.detach().clone()
    record = dict(answer_nll=0.0, alignment_loss=0.0, total_loss=0.0)
    for start in (0, 4):
        batch = items[start : start + 4]
        scores, align, _ = run_batch(model, cs, batch, cfg)
        y = torch.tensor(
            [cs[i]["questions"][j]["answer_id"] for i, j in batch], device=scores.device
        )
        nll: Float[torch.Tensor, ""] = F.cross_entropy(scores, y)
        loss = nll + cfg["alignment_weight"] * align if cfg["alignment_weight"] else nll
        if step == 1 and start == 0 and cfg["alignment_weight"]:
            g = torch.autograd.grad(
                align, (probe, layer.key_projection.weight), retain_graph=True
            )
            record["alignment_gradients"] = [float(t.norm()) for t in g]
            assert all(0 < x < float("inf") for x in record["alignment_gradients"])
        assert torch.isfinite(loss)
        (loss * 0.5).backward()
        for k, t in zip(
            ("answer_nll", "alignment_loss", "total_loss"), (nll, align, loss)
        ):
            record[k] += float(t.detach()) * 0.5
    norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    opt.step()
    record.update(
        preclip_gradient_norm=float(norm),
        parameter_delta=float((probe.detach() - old).norm()),
    )
    return record


def evaluate(model, cs, split, cfg, flip=False, traces=None):
    model.eval()
    sims = []

    def forward(items):
        if traces is not None:
            with NativeFeatures(model) as capture:
                scores, _, sim = run_batch(model, cs, items, cfg, flip)
            traces.append(
                dict(
                    items=[(cs[i]["id"], j) for i, j in items],
                    features=capture.stacked(),
                )
            )
        else:
            scores, _, sim = run_batch(model, cs, items, cfg, flip)
        sims.extend(sim.cpu().tolist())
        return scores

    r = measure(cs, split, forward)
    t = torch.tensor(sims)
    y = torch.tensor([z["query"] for z in r["tokens"]])
    assert len(y) == len(sims)
    r.update(
        similarities=sims,
        aligned_per_layer=(t.argmax(2) == y[:, None]).sum(0).tolist(),
        candidate_correct=sum(z["margin"] > 0 for z in r["tokens"]),
    )
    return r


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=2,
    memory=32768,
    volumes=volumes,
    timeout=LIMIT,
    retries=0,
    max_containers=3,
    single_use_containers=True,
)
def train(request, parent, dataset_digest, arm):
    start = time.time()
    run, out = claim(request, "address-alignment", LIMIT / 3600)
    cfg = recipe(arm)
    summary = dict(arm=arm, complete=False)

    def progress(**kw):
        summary.update(kw)
        atomic_json(out / "live-progress.json", summary)
        artifacts.commit()
        print(json.dumps(summary), flush=True)

    try:
        path = Path(parent["path"])
        verify_inference_checkpoint(path, parent["sha256"])
        assert file_sha256(path / "model.safetensors") == B16
        cs = select(
            checked_data(path, dataset_digest, Path("/acquisition-data"), validate)
        )
        atomic_json(out / "contexts.json", cs)
        torch.manual_seed(cfg["seed"])
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = load_model(str(path), diagnostic_config(path, 128), dtype=torch.float32)
        assert (
            model.config.memory_chunk_size == 8
            and model.config.num_persistent_tokens == 8
            and not model.config.lora_rank
        )
        install(model, cfg)
        model.cuda()
        params = initialize_arm(model, "b16")
        opt = torch.optim.AdamW(
            params, lr=cfg["lr"], betas=tuple(cfg["betas"]), weight_decay=0.0
        )
        cfg.update(
            source_sha256=run.source_sha256,
            backbone=verify_backbone(model, path),
            parent=parent,
            parent_sha256=B16,
            dataset_sha256=dataset_digest,
            contexts_sha256=file_sha256(out / "contexts.json"),
            fresh_optimizer=not opt.state,
            trainable_parameters=sum(t.numel() for t in params),
        )
        atomic_json(out / "design.json", cfg)
        items = [
            (i, j) for i, c in enumerate(cs) if c["split"] == "train" for j in (0, 1)
        ]
        assert len(items) == 8
        milestones = []

        def score(step):
            r = evaluate(model, cs, "train", cfg)
            milestones.append(dict(step=step, train=r))
            atomic_json(out / "milestones.json", milestones)
            progress(
                step=step,
                phase="milestone",
                train_correct=r["correct"],
                train_pairs=r["both_keys"],
                aligned=r["aligned_per_layer"],
            )

        score(0)
        step = 0
        with (out / "training.jsonl").open("w") as log:
            for i in range(1, cfg["steps"] + 1):
                if time.time() - start > cfg["training_cutoff_seconds"]:
                    break
                tick = time.time()
                metrics = advance(model, cs, items, opt, params, cfg, i)
                step = i
                row = dict(
                    step=step,
                    examples_seen=step * 8,
                    update_seconds=time.time() - tick,
                    **metrics,
                )
                log.write(json.dumps(row) + "\n")
                log.flush()
                if step in (1, 2, 4) or step % 8 == 0:
                    progress(phase="training", **row)
                if step in cfg["milestones"]:
                    score(step)
        assert step > 0
        progress(phase="evaluating", step=step)
        checkpoint(model, tok, opt, out, step, cfg)
        traces = []
        final = {
            s: evaluate(model, cs, s, cfg, traces=traces)
            for s in ("train", "val", "test")
        }
        if cfg["oracle"]:
            final["flipped_train"] = evaluate(model, cs, "train", cfg, flip=True)
            final["flipped_test"] = evaluate(model, cs, "test", cfg, flip=True)
        torch.save(traces, out / "answer-driving-traces.pt")
        verify_backbone(model, path)
        verify_inference_checkpoint(path, parent["sha256"])
        assert file_sha256(path / "model.safetensors") == B16
        atomic_json(
            out / "results.json",
            dict(design=cfg, steps=step, milestones=milestones, final=final),
        )
        summary.update(
            phase="completed",
            complete=True,
            target_reached=step == cfg["steps"],
            parent_unchanged=True,
            test_correct=final["test"]["correct"],
            test_pairs=final["test"]["both_keys"],
        )
        return summary
    except Exception as err:
        summary["error"] = repr(err)
        raise
    finally:
        persist_summary(out, summary, start)
