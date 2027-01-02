"""Frozen retrieval panels for shared Qwen memory. No training or cloud calls."""

from jaxtyping import Float, Int
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import yaml
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "evaluation/legacy/configs/taal/retrieval_suite.yaml"
RESULTS = ROOT / "experiment_results/taal"
SINGLE = RESULTS / "65_matched_memory_confirmation_2026-12-03/prepared"
TEMPLATE = RESULTS / "100_balanced_partners_2026-12-12/contexts.json"
DIGEST = {
    "test": "b0995aadc1c9eb21ffce37a11ee306237368ffd457f524b011b0bbbe72568aac",
    "dev": "9d404cfd2c9d1dc71444f6c1bde1a5b8537662c9e272259031c82986297466b5",
    "template": "f913738067c9c17ca492980f1704994bb53b702974eba2f5130445051cdee416",
}
FROZEN = {
    "dev": {
        "single_fact": "1600ed92d64ecf3ffec260235c231e25c72abcc27577027f052d05eca1258178",
        "multi_fact": "6f1aeff878fd7483cb10bbbd8f4e2d8427e6bc63cc96342cef83b696c00888cd",
    },
    "test": {
        "single_fact": "2df941730be8435a7cac65f302c1daaf14b4ebdc1ec3418778c534ca3d7b4de9",
        "multi_fact": "059ab1dda0365760e1e9b3949d2556ac260c7807ca0618938084a155f5319aff",
    },
}
OLD = ["bronze", "candle", "maple", "star", "coral", "green"]
NEW = ["cedar", "castle", "blue", "red", "gold", "silver"]
NOVEL = {
    "dev": ["forest", "winter", "summer", "spring", "rain", "snow", "wind", "fire"],
    "test": ["bridge", "tower", "island", "village", "valley", "rock", "wall", "door"],
}


def pairs(split):
    """Six cross-cohort edges plus two more pairs in each familiar condition."""
    novel = NOVEL[split]

    def matching(offset):
        return [(NEW[i], OLD[(i + offset) % 6]) for i in range(6)]

    if split == "dev":
        seen = matching(0) + [("candle", "bronze"), ("star", "green")]
        held = matching(1) + [("bronze", "green"), ("candle", "maple")]
    else:
        seen = matching(3) + [("maple", "bronze"), ("green", "coral")]
        held = matching(2) + matching(5)[:2]
    return {
        "seen": seen,
        "unseen_pair": held,
        "one_novel": list(zip(OLD[:4] + NEW[:4], novel)),
        "both_novel": list(zip(novel, novel[1:] + novel[:1])),
    }


def check_training(training_pairs):
    """Call on cumulative answer pairs before training a continuation."""
    reserved = {tuple(sorted(p)) for s in NOVEL for p in pairs(s)["unseen_pair"]}
    words = set().union(*NOVEL.values())
    for pair in training_pairs:
        key = tuple(sorted(w.strip().casefold() for w in pair))
        if len(key) != 2 or words.intersection(key) or key in reserved:
            raise ValueError(f"Invalid or reserved training pair {key}")


def checked(path, key):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGEST[key]:
        raise ValueError(f"Source changed: {path}")
    return data


def multi_rows(tok, split):
    templates = json.loads(checked(TEMPLATE, "template"))[:4]
    rows = []
    for group, edges in pairs(split).items():
        for i, edge in enumerate(edges):
            for adj in ("small", "large"):
                family = f"{split}-{group}-{i}-{adj}"
                for h, c in enumerate(templates):
                    vals = edge[::-1] if c["assignment_index"] else edge
                    prefix = c["prefix_ids"].copy()
                    for word, (pos, end) in zip(vals, c["fact_spans"], strict=True):
                        (token,) = tok.encode(" " + word, add_special_tokens=False).ids
                        prefix[pos] = token
                        if len(prefix) - end <= 128:
                            raise ValueError("Fact still visible")
                    text = tok.decode(prefix).replace(" quiet room", f" {adj} room", 1)
                    if f" {adj} room" not in text:
                        raise ValueError("Unexpected filler")
                    for j, q in enumerate(c["questions"]):
                        prompt = text + tok.decode(q["prompt_input_ids"][len(prefix) :])
                        ids = tok.encode(prompt, add_special_tokens=False).ids
                        key = c["key_names"][j]
                        if (
                            len(ids) != 253
                            or prompt.count(key) != 3
                            or f"{key} is: {vals[j]}." not in prompt
                        ):
                            raise ValueError("Invalid query or assignment")
                        rows.append(
                            {
                                "example_id": f"{family}-{h}-{j}",
                                "group": group,
                                "family": family,
                                "history": f"{family}-{h}",
                                "query": j,
                                "pair": list(edge),
                                "answer": vals[j],
                                "prompt_input_ids": ids,
                            }
                        )
    return rows


def panel(tok, split, kind):
    if split not in NOVEL or kind not in ("single_fact", "multi_fact"):
        raise ValueError("Unknown panel")
    if kind == "single_fact":
        data = checked(
            SINGLE / ("test.jsonl" if split == "test" else "val.jsonl"), split
        )
        rows = [
            {
                "example_id": r["example_id"],
                "family": r["group_id"],
                "group": r["metadata"]["condition"],
                "prompt_input_ids": r["prompt_input_ids"],
                "answer": r["answer"],
            }
            for r in map(json.loads, data.splitlines())
        ]
    else:
        rows = multi_rows(tok, split)
    for row in rows:
        ids = row["prompt_input_ids"]
        (target,) = tok.encode(" " + row["answer"], add_special_tokens=False).ids
        if tok.encode(
            tok.decode(ids) + " " + row["answer"], add_special_tokens=False
        ).ids != ids + [target]:
            raise ValueError("Answer boundary changed")
        row["answer_id"] = target
    expected = 32 if kind == "single_fact" and split == "dev" else 512
    if (
        len({tuple(r["prompt_input_ids"]) for r in rows}) != expected
        or len(rows) != expected
    ):
        raise ValueError("Missing or duplicated prompts")
    if digest(rows) != FROZEN[split][kind]:
        raise ValueError(
            "Panel changed. Version the benchmark before changing questions."
        )
    return rows


def load_config(path=CONFIG):
    cfg = yaml.safe_load(Path(path).read_text())
    flags = ("single_fact", "multi_fact")
    if (
        set(cfg) != {"split", *flags}
        or cfg["split"] not in NOVEL
        or any(type(cfg[k]) is not bool for k in flags)
        or not any(cfg[k] for k in flags)
    ):
        raise ValueError("Select dev/test and at least one boolean panel")
    return cfg


def panels(tok, cfg):
    return {
        k: panel(tok, cfg["split"], k) for k in ("single_fact", "multi_fact") if cfg[k]
    }


def digest(rows):
    return hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def score(rows, predictions, tok):
    """Predictions map unique example IDs to greedy token ID lists."""
    if len(rows) != len(predictions) or set(predictions) != {
        r["example_id"] for r in rows
    }:
        raise ValueError("Predictions must cover the selected panel exactly")
    multi = "history" in rows[0]

    def summarize(subset):
        histories = defaultdict(list)
        families = defaultdict(list)
        first = exact = 0
        for r in subset:
            ids = predictions[r["example_id"]]
            if not 1 <= len(ids) <= (1 if multi else 16):
                raise ValueError("Invalid generation length")
            text = tok.decode(ids, skip_special_tokens=True).strip().casefold()
            hit = ids[0] == r["answer_id"]
            first += hit
            exact += text == r["answer"].casefold()
            correct = hit if multi else r["answer"].casefold() in text
            families[r["family"]].append(correct)
            if multi:
                histories[r["history"]].append(correct)
        if any(len(v) != (8 if multi else 4) for v in families.values()) or any(
            len(v) != 2 for v in histories.values()
        ):
            raise ValueError("Incomplete family")
        out = {
            "questions": len(subset),
            "correct": sum(map(sum, families.values())),
            "first_token_correct": first,
            "families": len(families),
            "complete_families": sum(map(all, families.values())),
        }
        if multi:
            out.update(
                histories=len(histories), both_correct=sum(map(all, histories.values()))
            )
        else:
            out["exact"] = exact
        return out

    return {
        "metric": "first_token" if multi else "containment",
        "overall": summarize(rows),
        "groups": {
            g: summarize([r for r in rows if r["group"] == g])
            for g in sorted({r["group"] for r in rows})
        },
    }


def freeze(tok, cfg, out):
    selected = panels(tok, cfg)
    out.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for name, rows in selected.items():
        hashes[name] = digest(rows)
        with (out / f"{name}.jsonl").open("x") as f:
            for row in rows:
                print(json.dumps(row, separators=(",", ":")), file=f)
    (out / "manifest.json").write_text(
        json.dumps({"config": cfg, "sha256": hashes}, indent=2)
    )
    return selected


def predict(model, mem, rows, batch_size=4):
    """Full-prefix greedy decoding for the uncached head memory implementation."""
    import torch

    from architectures.taal.qwen.head_memory import hidden

    buckets = defaultdict(list)
    for r in rows:
        buckets[len(r["prompt_input_ids"])].append(r)
    eos = model.config.eos_token_id
    stops = set(eos if isinstance(eos, list) else [eos])
    pred = {}
    with torch.inference_mode():
        for bucket in buckets.values():
            for i in range(0, len(bucket), batch_size):
                group = bucket[i : i + batch_size]
                ids: Int[torch.Tensor, "B S"] = torch.tensor(
                    [r["prompt_input_ids"] for r in group],
                    device=next(model.parameters()).device,
                )
                answers = [[] for r in group]
                for _ in range(1 if "history" in group[0] else 16):
                    logits: Float[torch.Tensor, "B vocab_size"] = model.lm_head(
                        hidden(model, mem, ids, 128)[:, -1]
                    ).float()
                    if not torch.isfinite(logits).all():
                        raise ValueError("Nonfinite logits")
                    next_ids: Int[torch.Tensor, "B"] = logits.argmax(-1)
                    for a, t in zip(answers, next_ids.tolist()):
                        if not a or a[-1] not in stops:
                            a.append(t)
                    if all(a[-1] in stops for a in answers):
                        break
                    ids = torch.cat((ids, next_ids[:, None]), dim=1)
                pred.update((r["example_id"], a) for r, a in zip(group, answers))
    return pred


def evaluate(model, mem, tok, selected, out):
    results = {}
    for name, rows in selected.items():
        predictions = predict(model, mem, rows)
        results[name] = score(rows, predictions, tok)
        (out / f"{name}-predictions.json").write_text(json.dumps(predictions))
    (out / "scores.json").write_text(json.dumps(results, indent=2))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--split", choices=NOVEL)
    parser.add_argument("--multi-fact", action=argparse.BooleanOptionalAction)
    parser.add_argument("--single-fact", action=argparse.BooleanOptionalAction)
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=RESULTS / "79_independent_reader_2026-12-11/tokenizer/tokenizer.json",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backbone", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--check-training",
        type=Path,
        help="JSON list of [word, partner] pairs to check against reservations",
    )
    args = parser.parse_args()
    if args.check_training:
        check_training(json.loads(args.check_training.read_text()))
    cfg = load_config(args.config)
    cfg.update({k: getattr(args, k) for k in cfg if getattr(args, k) is not None})
    if not (cfg["single_fact"] or cfg["multi_fact"]) or bool(args.checkpoint) != bool(
        args.backbone
    ):
        parser.error(
            "Enable at least one panel. Supply both checkpoint and backbone for inference."
        )
    tokenizer = args.backbone / "tokenizer.json" if args.backbone else args.tokenizer
    tok = Tokenizer.from_file(str(tokenizer))
    selected = freeze(tok, cfg, args.out)
    print(cfg, {k: len(v) for k, v in selected.items()})
    if args.checkpoint:
        import torch

        from architectures.taal.qwen.configuration import TaalQwen3Config
        from architectures.taal.qwen.head_memory import make_memories
        from evaluation.models import load_model
        from evaluation.storage import file_sha256

        ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        recipe = ck["config"]
        if (
            recipe["arm"] != "shared"
            or recipe["kv_window"] != 128
            or file_sha256(args.backbone / "model.safetensors")
            != recipe["parent_sha256"]
        ):
            raise ValueError(
                "Expected matching frozen backbone and shared 128-token memory"
            )
        config = TaalQwen3Config.from_pretrained(args.backbone, local_files_only=True)
        config.working_memory_size = 128
        model = (
            load_model(str(args.backbone), config, dtype=torch.float32)
            .to(args.device)
            .eval()
        )
        mem = make_memories(model, recipe).to(args.device).eval()
        mem.load_state_dict(ck["memory"], strict=True)
        (args.out / "model.json").write_text(
            json.dumps(
                {
                    "checkpoint": file_sha256(args.checkpoint),
                    "backbone": recipe["parent_sha256"],
                    "tokenizer": file_sha256(tokenizer),
                    "step": ck["step"],
                },
                indent=2,
            )
        )
        print(evaluate(model, mem, tok, selected, args.out))


if __name__ == "__main__":
    main()
