"""Recreate the frozen comparison inputs from studies 263 and 264 without loading model weights."""

import hashlib
import json
import struct
import zlib
from pathlib import Path

from tokenizers import Tokenizer

from data.conam.sources import Replay

COMPARISONS = "263_frozen_comparators"
EXTENSION = "264_gated_delta_extrapolation"
BASELINES = ("SWA", "hybrid", "pure")


def pack(records: list[dict]) -> bytes:
    """Serialize with study 263's gzip header (mtime 0, level 9, Darwin OS tag)."""
    raw = json.dumps(records, separators=(",", ":"), ensure_ascii=False).encode()
    compressor = zlib.compressobj(9, wbits=-15)
    payload = compressor.compress(raw) + compressor.flush()
    header = bytes.fromhex("1f8b0800000000000213")
    return header + payload + struct.pack("<II", zlib.crc32(raw), len(raw))


def evaluation_panels(root: Path) -> dict:
    short = json.loads((root / "223_confirmation/stream.json").read_bytes())
    long = json.loads((root / "224_frozen/stream.json").read_bytes())["length"]
    stories = json.loads((root / "242_group4/reserve.json").read_bytes())
    # The four-question records replace the single requested question in
    # each multikey group. Keep dict insertion order for the locked bytes.
    return {
        **short["final"],
        **short["all"],
        **{k.removeprefix("niah_"): rows for k, rows in long.items() if k.endswith(("-8k", "-16k"))},
        **stories,
    }


def locked(replay: Replay) -> list[dict]:
    tok = replay.tokenizer
    records = []
    for task, items in evaluation_panels(replay.root).items():
        story = task.startswith("qa")
        for index, item in enumerate(items):
            ctx = tok.decode(item["ctx"], skip_special_tokens=False)
            rows = []
            for row in [item] if story else item["rows"]:
                gold = row["gold"] if story else tok.decode(row["y"]).strip()
                if not story and gold.lower() not in ctx.lower():
                    raise ValueError(f"Missing answer in {task}/{index}")
                q = tok.decode(row["q"], skip_special_tokens=False)
                rows.append({"q": row["q"], "text": q, "gold": gold, "cap": 32 if story else 9})
            records.append(
                {
                    "id": f"{task}/{index}",
                    "k": task,
                    "idx": index,
                    "n": int(task.split("-")[1][:-1]),
                    "story": story,
                    "ctx": item["ctx"],
                    "text": ctx,
                    "rows": rows,
                    "ctxsha": hashlib.sha256(ctx.encode()).hexdigest(),
                }
            )
    if len(records) != 1120 or sum(len(r["rows"]) for r in records) != 1840:
        raise ValueError("Unexpected number of evaluation passages or questions")
    (replay.study(COMPARISONS) / "locked.gz").write_bytes(pack(records))
    return records


def baseline_inputs(label: str, tokenizer: Tokenizer, records: list[dict]) -> list[dict]:
    """Retokenize each locked text in the comparator’s native vocabulary."""
    native = []
    for record in records:
        ctx = (
            record["ctx"]
            if label == "SWA"
            else tokenizer.encode(record["text"], add_special_tokens=label == "pure").ids
        )
        rows = []
        for row in record["rows"]:
            common = len(ctx)
            query = row["q"]
            if label != "SWA":
                # A separate call can insert a dummy prefix. Tokenize jointly
                # and replace only the changed tail at the question boundary.
                both = tokenizer.encode(
                    record["text"] + row["text"], add_special_tokens=label == "pure"
                ).ids
                common = next((i for i, (a, b) in enumerate(zip(both, ctx)) if a != b), len(ctx))
                if common < len(ctx) - 3:
                    raise ValueError(f"Unstable tokenizer boundary in {record['id']}")
                query = both[common:]
            rows.append({"q": query, "trim": len(ctx) - common, "cap": row["cap"]})
        native.append(
            {"id": record["id"], "n": record["n"], "story": record["story"], "ctx": ctx, "rows": rows}
        )
    return native


def split_recurrent(records: list[dict]) -> tuple[list[dict], list[dict]]:
    """Study 263 used only passages that fit. Study 264 took the exact complement."""
    short, extended = [], []
    for item in records:
        size = max(len(item["ctx"]) - r["trim"] + len(r["q"]) + r["cap"] for r in item["rows"])
        if item["n"] <= 2 and size <= 2048:
            short.append(item)
        else:
            extended.append(item)
    return short, extended


def comparators(replay: Replay, records: list[dict]) -> None:
    for label in BASELINES:
        tokenizer = Tokenizer.from_file(str(replay.sources / COMPARISONS / f"{label}.tokenizer.json"))
        data = baseline_inputs(label, tokenizer, records)
        if label == "pure":
            data, extended = split_recurrent(data)
            (replay.study(EXTENSION) / "pure.gz").write_bytes(pack(extended))
        (replay.study(COMPARISONS) / f"{label}.gz").write_bytes(pack(data))
