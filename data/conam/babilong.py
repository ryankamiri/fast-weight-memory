"""Recreate the story curriculum and held-out panel from pinned training-release rows."""

import hashlib
import json
import re

from data.conam.sources import Replay, manifest
from evaluation.shared.vendor.babilong import prompts


def mastery(replay: Replay) -> None:
    """Counterfactual moves and order changes before adding background text (study 227)."""
    d = replay.study("227_mastery")
    t = replay.tokenizer

    def ids(s):
        return t.encode(s, add_special_tokens=False).ids

    rooms = [" kitchen", " bedroom", " garden", " hallway", " office", " bathroom"]
    assert all(len(ids(x)) == 1 for x in rooms)

    def make(names, verb, pre="", gap="", end="", reverse=False):
        order = list(names)[::-1] if reverse else list(names)
        parts = [person + " " + verb + " to the kitchen." for person in order]
        text = pre + (" " + gap).join(parts) + end + "\n"
        ctx = ids(text)
        pos = [i for i, v in enumerate(ctx) if v == ids(rooms[0])[0]]
        assert len(pos) == len(names)
        qs = [ids("Question: Where is " + person + "?\nAnswer:") for person in names]
        assert len(set(map(len, qs))) == 1
        return {"ctx": ctx, "pos": pos[::-1] if reverse else pos, "q": qs, "text": text}

    people = ["Mary", "John", "Sandra", "Daniel"]
    ds = {"rooms": [ids(x)[0] for x in rooms]}
    for phase in (1, 2, 3):
        names = [[p] for p in people] if phase == 1 else [people[:2], people[2:]]
        for held in [False, True]:
            blocks = []
            for j, group in enumerate(names):
                verb = "travelled" if held else "went"
                fills = (
                    [("", "", "")]
                    if phase < 3
                    else [
                        ("The sun was out. ", "It was warm. ", ""),
                        ("", "The birds sang. ", " It was late."),
                    ]
                )
                if held:
                    fills = [("It was quiet. ", "A car passed. ", "")]
                for pre, gap, end in fills:
                    blocks.append(
                        [
                            make(group, verb, pre, gap, end, rev)
                            for rev in ([False, True] if phase > 1 else [False])
                        ]
                    )
            ds[str(phase) + ("held" if held else "train")] = blocks
    (d / "stories.json").write_text(json.dumps(ds))


def stories(replay: Replay) -> None:
    """Build raw, shortened, and fact-only variants, plus the held-out study 242 panel (study 228)."""
    d = replay.study("228_original")
    t = replay.tokenizer

    def ids(s):
        return t.encode(s, add_special_tokens=False).ids

    rooms = [5163, 50802, 9780, 14852, 13551, 13829]

    def rawsig(r):
        facts = re.findall(r"\b(?:Mary|Daniel|John|Sandra) [^.!?]{1,72}[.]", r["input"])
        return hashlib.sha256((" ".join(facts) + r["question"].strip()).encode()).hexdigest()

    def convert(r, i, p, task):
        text = (
            p.get_formatted_input(r["input"], r["question"], **p.DEFAULT_PROMPTS[task]).rstrip()
            + "\nAnswer:"
        )
        split = text.rindex("Question: Where")
        ctx, q = ids(text[:split]), ids(text[split:])
        assert ctx + q == ids(text)
        return {"ctx": ctx, "q": q, "ix": i, "gold": r["target"].strip(), "signature": rawsig(r)}

    def events(r):
        return re.findall(
            r"\b(?:Mary|Daniel|John|Sandra) [^.!?]{1,72}[.]", t.decode(r["ctx"]).split("<context>")[-1]
        )

    def shape(r):
        return re.sub(
            r"\b(?:bedroom|bathroom|kitchen|garden|hallway|office)\b", "ROOM", " ".join(events(r))
        )

    def family(x):
        return re.sub(
            r" (?:travelled|moved|journeyed|went)(?: back)? to | (?:got|picked up|grabbed|took) | (?:dropped|put down|left|discarded) ",
            lambda m: (
                " "
                + (
                    "GO"
                    if m[0].endswith(" to ")
                    else "GET"
                    if m[0].strip() in ["got", "picked up", "grabbed", "took"]
                    else "DROP"
                )
                + " "
            ),
            x,
        )

    def pack(r, k):
        text = t.decode(r["ctx"])
        ev = events(r)
        q = t.decode(r["q"])
        rep = 0
        if k.startswith("qa1"):
            ev = re.findall(
                r"(?:Mary|John|Sandra|Daniel) (?:went|travelled|journeyed|moved)(?: back)? to the (?:bedroom|kitchen|office|bathroom|hallway|garden)[.]",
                text.split("<context>")[-1],
            )
            who = q.split("is ")[1].split("?")[0]
            selected = [e for e in ev if e.startswith(who + " ")]
            assert selected and selected[-1].endswith(" " + r["gold"] + "."), (who, ev, r["gold"])
            rep = len(selected)
        prefix = text.split("<context>")[0] + "<context>\n"
        bare = " ".join(ev) + "\n"
        cut = len(ids(prefix))
        assert r["ctx"][:cut] == ids(prefix)
        extra = {}
        if k.startswith("qa1"):
            parts = text.split("<context>")[-1].split("</context>")[0]
            gaps = []
            for event in ev:
                gap, parts = parts.split(event, 1)
                gaps.append(ids(gap))
            gaps.append(ids(parts))
            for budget in (64, 192, 300):
                seq = prefix
                for idx, gap in enumerate(gaps):
                    seq += t.decode(gap[: budget // len(gaps)]) + " "
                    if idx < len(ev):
                        seq += ev[idx]
                extra["gap" + str(budget)] = ids(seq + "\n</context>\n\n")
        return dict(
            **extra,
            ix=r["ix"],
            ctx=r["ctx"],
            q=r["q"],
            gold=r["gold"],
            y=ids(" " + r["gold"]) + [151645],
            cut=cut,
            bare=ids(bare),
            short=ids(prefix + bare + "</context>\n\n"),
            rep=rep,
        )

    # Selection was done once, across earlier experiments. Preserve the original
    # row order and skip all subsequent tuning when recreating the splits.
    index = manifest("babilong_indices.json")
    data = {"rooms": rooms, "train": {}, "dev": {}, "final": {}}
    reserve = {}
    for k in index["train"]:
        task, length = k.split("-")
        source = json.loads((replay.stories / task / (length + ".json")).read_bytes())
        seen = set()
        for split, groups in index.items():
            rows = []
            for i in groups[k]:
                if not 0 <= i < len(source) or i in seen:
                    raise ValueError(f"Invalid or repeated story {k} row {i}")
                seen.add(i)
                row = convert(source[i], i, prompts, task)
                if split == "reserve":
                    row["family"] = hashlib.sha256(family(shape(row)).encode()).hexdigest()
                    rows.append(row)
                else:
                    rows.append(pack(row, k))
            if split == "reserve":
                reserve[k] = rows
            else:
                data[split][k] = rows
    (d / "stream.json").write_text(json.dumps(data, separators=(",", ":")))
    (replay.study("242_group4") / "reserve.json").write_text(json.dumps(reserve))


def multi(replay: Replay) -> None:
    """Add every person’s last location and token positions for counterfactual training (study 228)."""
    d = replay.study("228_original")
    data = json.loads((d / "stream.json").read_bytes())
    t = replay.tokenizer

    def ids(s):
        return t.encode(s, add_special_tokens=False).ids

    rooms = data["rooms"]
    for key, rows in data["train"].items():
        if not key.startswith("qa1"):
            continue
        for row in rows:
            events = re.findall(
                r"(Mary|John|Daniel|Sandra) (?:went|travelled|journeyed|moved)(?: back)? to the (\w+)[.]",
                t.decode(row["bare"]),
            )
            names = list(dict(events))
            row["who"] = [names.index(n) for n, r in events]
            row["qs"] = [ids("Question: Where is " + n + "?\nAnswer:") for n in names]
            row["last"] = [max(i for i, (n, _) in enumerate(events) if n == name) for name in names]
            row["pos"] = {}
            for form in ["bare", "short", "gap64", "gap192", "gap300", "ctx"]:
                seq = row[form]
                pos = [
                    j
                    for j, v in enumerate(seq)
                    if v in rooms
                    and j >= (0 if form == "bare" else row["cut"])
                    and seq[j - 2 : j] == ids(" to the")
                ]
                if len(pos) != len(events):
                    pos = []
                    for n, room in events:
                        j = seq.index(
                            ids(" " + room)[0],
                            pos[-1] + 1 if pos else (row["cut"] if form != "bare" else 0),
                        )
                        pos.append(j)
                assert [seq[j] for j in pos] == [ids(" " + room)[0] for n, room in events]
                row["pos"][form] = pos
            assert row["short"][row["pos"]["short"][row["last"][row["qs"].index(row["q"])]]] == row["y"][0]
    (d / "multi.json").write_text(json.dumps(data, separators=(",", ":")))
