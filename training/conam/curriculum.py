"""Deterministic, teacher-forced batches from the frozen CoNAM streams."""

import hashlib
import json
import random
from pathlib import Path

import torch
import yaml

from data.conam.sources import digest, manifest

REFERENCE = Path(__file__).with_name("reference.json")


def fingerprint(obj: object) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def run_id(stage: dict) -> str:
    """The original study name is stable across changes to the readable filename."""
    return stage.get("run_id", stage["name"])


def recipe_fingerprint(config: dict) -> str:
    """Reconstruct the pinned recipe without changing the archived hashes."""
    stages = []
    for stage in config["stages"]:
        original = stage.copy()
        original["name"] = original.pop("run_id", stage["name"])
        stages.append(original)
    return fingerprint(dict(config, stages=stages))


def recipe(path: Path) -> dict:
    config = yaml.safe_load(path.read_text())
    name = config["checkpoint"]
    names = [stage["name"] for stage in config["stages"]]
    if (
        not names
        or len(set(names)) != len(names)
        or any(not n or Path(n).name != n for n in names)
    ):
        raise ValueError("Stage names must be unique filenames")
    if name == "example":
        return config
    ref = json.loads(REFERENCE.read_text())[name]
    if recipe_fingerprint(config) != ref["recipe"]:
        raise ValueError(f"Recipe differs from the frozen {name} curriculum")
    return config


def check_files(config: dict, root: Path) -> None:
    pins = manifest("frozen.json")
    # Study 193 was originally classified as an intermediate dataset.
    streams = pins["training"] | pins["intermediate"]
    for filename in sorted({s["data"] for s in config["stages"]}):
        if digest(root / filename) != streams[filename]:
            raise ValueError(f"SHA-256 mismatch for {filename}")


def stages(config: dict, root: Path):
    previous = None
    for stage in config["stages"]:
        if previous != stage["data"]:
            previous = stage["data"]
            data = json.loads((root / previous).read_bytes())
        yield stage, data


def micro_batches(data, stage, seed):
    # Reconstruct the queue from step zero even at the mid-epoch step-192 resume.
    rng = random.Random(seed)
    queue = []
    for i in range(stage["offset"] + stage["steps"]):
        if not queue:
            queue = data["C"].copy()
            rng.shuffle(queue)
        batch = [queue.pop(), queue.pop()]
        if i >= stage["offset"]:
            yield batch


def decoder_batches(data, paired, seed):
    rng = torch.Generator().manual_seed(seed)
    rows = data["fit"]["replay" if paired else "2048"]
    for _ in range(2 if paired else 4):
        for indices in torch.randperm(len(rows), generator=rng).split(
            8 if paired else 16
        ):
            batch = []
            for i in indices.tolist():
                batch.append(rows[i])
                if paired:
                    batch.append(data["fit"]["fresh"][i])
            yield batch


def render_word(data, stage, i, eos):
    mode = stage["mode"]
    if mode == "single":
        return data["single"][i]
    if mode in ("mastery", "replay"):
        # Replay the actual gate decisions. A new fit's validation scores must
        # never change which training examples it sees.
        size = 1 if mode == "mastery" else 2
        for check, hits in enumerate(stage["gate_hits"][: i // 216], 1):
            if hits >= 10 and (mode == "mastery" or check * 216 >= 1296):
                size = min(size * 2, 4 if mode == "mastery" else 8)
        if mode == "replay" and i % 5 == 4:
            size = 1
        if size == 8 and i % 2 == 0:
            return data["long"][i // 2]
        return data[str(min(size, 4))][i]

    passage = data["train"][i]
    if mode == "numeric":
        start = passage["start"]
        ctx = data[passage["typ"]][start : start + passage["n"]]
        value = passage["v"][: passage[stage["distribution"]]]
        part = passage["pre"] + value + passage["end"]
        pos = passage["pos"]
        ctx[pos : pos + len(part)] = part
        return {"ctx": ctx, "rows": [{"q": passage["q"], "y": value + [eos]}]}

    if mode == "binding":
        counts = stage["counts"]
        count = counts[i % len(counts)]
        positions = passage["pos"][:count]
        parts = passage["parts"][:count]
        rows = passage["rows"][: min(2, count)]
        ctx = passage["ctx"].copy()
    elif mode == "length":
        extended = bool(passage["ext"])
        ctx = passage["ext" if extended else "ctx"].copy()
        shift = passage["pad"] if extended else 0
        positions = [pos + shift for pos in passage["pos"]]
        facts = passage["options"][stage["option"]]
        parts = [fact["part"] for fact in facts]
        rows = [fact["row"] for fact in facts]
    elif mode in ("stress", "options"):
        repeat = mode == "stress" and passage["noise"]
        ctx = passage["background" if repeat else "ctx"].copy()
        positions = passage["pos"]
        option = passage["options"][stage["option"]]
        parts, rows = option["parts"], option["rows"]
    else:
        raise ValueError(f"Unknown training mode {mode}")
    for pos, part in zip(positions, parts, strict=True):
        ctx[pos : pos + len(part)] = part
    return {"ctx": ctx, "rows": rows, "count": len(positions)}


def contrast_batch(data, phase, i, eos):
    train = data[f"{phase}train"]
    rooms = data["rooms"]
    schedule = [
        (j, k) for j in range(len(train)) for k in range(1 if phase == 1 else 5)
    ]
    epoch, index = divmod(i, len(schedule))
    random.Random(227 + epoch).shuffle(schedule)
    j, k = schedule[index]
    order = random.Random(227 + i).randrange(2) if phase == 3 else 0
    block = train[j][order]
    pairs = [(5, k), ((k + 1) % 5, (k - 1) % 5), ((k + 2) % 5, (k - 2) % 5)]
    labels = (
        [(n,) for n in range(6)]
        if phase == 1
        else [a for p in pairs for a in (p, p[::-1])]
    )
    batch = []
    for assignment in labels:
        ctx = block["ctx"].copy()
        for pos, label in zip(block["pos"], assignment, strict=True):
            ctx[pos] = rooms[label]
        rows = [
            {"q": q, "y": [rooms[label], eos]}
            for q, label in zip(block["q"], assignment, strict=True)
        ]
        batch.append({"ctx": ctx, "rows": rows})
    return batch


def story_batch(data, stage, i, eos):
    key, form = stage["schedule"][i % len(stage["schedule"])]
    rng = random.Random(228 + stage["offset"] + i - 288)
    story = rng.choice(data["train"][key])
    rooms = data["rooms"]
    perm = rooms.copy()
    rng.shuffle(perm)
    batch = []
    for j in range(stage["batch"]):
        change = dict(zip(rooms, perm[j:] + perm[:j], strict=True))
        ctx = story[form].copy()
        if stage["strategy"] == "all" and key.startswith("qa1"):
            positions = story["pos"][form]
            for pos in positions:
                ctx[pos] = change[story[form][pos]]
            rows = [
                {"q": q, "y": [ctx[positions[last]], eos]}
                for q, last in zip(story["qs"], story["last"], strict=True)
            ]
        else:
            cut = 0 if form == "bare" else story["cut"]
            ctx[cut:] = [change.get(v, v) for v in ctx[cut:]]
            rows = [{k: [change.get(v, v) for v in story[k]] for k in ("q", "y")}]
        batch.append({"ctx": ctx, "rows": rows})
    return batch


def batches(config, stage, data):
    mode, eos = stage["mode"], config["eos"]
    if mode == "micro":
        yield from micro_batches(data, stage, config["seed"])
    elif mode in ("decoder", "partners"):
        yield from decoder_batches(data, mode == "partners", config["seed"])
    elif mode in ("address", "mixed"):
        yield from data[mode]
    elif mode == "fixed":
        yield from data["streams"]["fixed"]
    elif mode == "reversal":
        yield from data["stream"]
    else:
        for i in range(stage["steps"]):
            if mode == "joint":
                train = data["joint"]["train"]
                order = list(range(len(train) // 2))
                epoch, j = divmod(i, len(order))
                random.Random(206 + epoch).shuffle(order)
                start = 2 * order[j]
                yield train[start : start + 2]
            elif mode == "contrast":
                yield contrast_batch(data, stage["phase"], i, eos)
            elif mode == "stories":
                yield story_batch(data, stage, i, eos)
            else:
                yield [render_word(data, stage, i, eos)]


def batch_digest(batch):
    # Omit unused study metadata, retain passage boundaries, order and targets.
    return fingerprint(
        [
            [b["ctx"], [[row["q"], row["y"], row.get("pos")] for row in b["rows"]]]
            for b in batch
        ]
    )


def audit_stage(config, stage, data):
    stream = hashlib.sha256()
    updates = questions = 0
    for batch in batches(config, stage, data):
        stream.update(bytes.fromhex(batch_digest(batch)))
        updates += 1
        questions += sum(len(b["rows"]) for b in batch)
    if updates != stage["steps"]:
        raise ValueError(f"Incorrect update count for {stage['name']}")
    return {"questions": questions, "sha256": stream.hexdigest()}
