"""Word-valued RULER training curriculum. RNG order and the split exclusions are part of the study."""

import collections
import hashlib
import itertools
import json
import random
import re
import zipfile

from data.conam.sources import Replay, manifest

WORD_STAGES = {
    211: "211_words",
    212: "212_replay",
    213: "213_specialists",
    214: "214_binding",
    215: "215_familiarity",
    216: "216_diversity",
}


def compound_values(replay: Replay, stage: int) -> None:
    """Replay one stage, excluding the earlier stages' exact word assignments."""
    p = replay.study(WORD_STAGES[stage])
    t = replay.tokenizer

    def enc(s):
        return t.encode(s, add_special_tokens=False).ids

    rng = random.Random(211)
    raw = replay.essay
    essay = enc(raw[:650000])

    def lex(name):
        words = sorted(
            {
                x.strip()
                for x in (replay.assets / (name + "list.txt")).read_text().splitlines()
                if x.strip().isalpha()
            }
        )
        rng.shuffle(words)
        return words

    ad = lex("adjective")
    no = lex("noun")
    held = set(ad[:220] + no[:360])

    def label(a, b):
        return a + "-" + b

    train = [[w for w in words if w not in held] for words in [ad, no]]
    seen = set()

    def draw(pool=train):
        while True:
            a, b = [rng.choice(v) for v in pool]
            v = label(a, b)
            if v not in seen:
                seen.add(v)
                return v

    def query(key):
        return enc(
            "What is the special magic word for "
            + key
            + " mentioned in the provided text? The special magic word for "
            + key
            + " mentioned in the provided text is"
        )

    intro = enc(
        "A special magic word is hidden within the following text. Make sure to memorize it. I will quiz you about the word afterwards.\n"
    )
    lengths = []

    def passage(n, size, split, paired=False, source=train, orig=None):
        pool = source
        keys = [draw()]
        vals = [draw(pool)]
        while len(keys) < n:
            k = draw()
            if paired and len(keys) == 1 and len(query(k)) != len(query(keys[0])):
                continue
            keys.append(k)
            vals.append(draw(pool))
        if orig:
            keys[0], vals[0] = orig
        pre = [enc(" One of the special magic words for " + k + " is:") for k in keys]
        y = [enc(" " + v) for v in vals]
        lengths.extend(map(len, y))
        end = enc(". ")
        lo, hi = {"train": (0, 65), "gate": (65, 75), "dev": (75, 88), "final": (88, 100)}[split]
        j = rng.randrange(len(essay) * lo // 100, len(essay) * hi // 100 - size)
        ids = intro + essay[j : j + size - len(intro)]
        loc = sorted(rng.sample(range(len(intro), size - 40), n))
        while any(b - a < 40 for a, b in itertools.pairwise(loc)):
            loc = sorted(rng.sample(range(len(intro), size - 40), n))
        rng.shuffle(loc)

        def make(order):
            ctx = ids.copy()
            for i, idx in enumerate(order):
                part = pre[i] + y[idx] + end
                assert len(part) <= 40
                ctx[loc[i] : loc[i] + len(part)] = part
            rows = [
                {"q": query(keys[i]), "y": y[order[i]] + [151645]}
                for i in range(2 if paired and n > 1 else 1)
            ]
            assert len({len(r["q"]) for r in rows}) == 1
            return {"ctx": ctx, "rows": rows, "count": n}

        a = make(list(range(n)))
        if paired and n > 1 and split in ["dev", "final"]:
            return [a, make([1, 0] + list(range(2, n)))]
        return a

    # Single values and mixed fact counts
    if stage == 211:
        ds = {"single": [], "mix": [], "gate": {}, "dev": {}, "final": {}}
        for i in range(1296):
            a = passage(1, 1024 * (1 + i % 2), "train")
            ds["single"].append(a)
            if (i // 2) % 2:
                r = a["rows"][0]
                key = t.decode(r["q"]).split(" for ")[1].split(" mentioned")[0]
                ds["mix"].append(
                    passage(4, len(a["ctx"]), "train", orig=(key, t.decode(r["y"][:-1]).strip()))
                )
            else:
                ds["mix"].append(a)
        assert all(x["rows"] == y["rows"] for x, y in zip(ds["single"], ds["mix"]))
        known = [t.decode(b["rows"][0]["y"][:-1]).strip().split("-") for b in ds["single"]]
        recomb = [sorted(set(v)) for v in zip(*known)]
        for n in [1, 2, 4]:
            ds[str(n)] = [passage(n, 1024 * (1 + i % 2), "train", True) for i in range(1296)]
            ds["gate"][str(n)] = [passage(n, 1024 * (1 + i % 2), "gate", True) for i in range(12)]
        for split in ["dev", "final"]:
            for n in [1, 4]:
                for size in [1, 2, 4]:
                    for name, pool in [("recombined", recomb), ("new", [ad[:220], no[:360]])]:
                        ds[split][f"{n}-{size}-{name}"] = [
                            passage(n, 1024 * size, split, False, pool) for _ in range(8)
                        ]
            for n in [2, 4]:
                ds[split][f"swap-{n}"] = list(
                    itertools.chain.from_iterable(
                        [passage(n, 1024 * (1 + i % 2), split, True, recomb) for i in range(8)]
                    )
                )
        assert max(lengths) < 16
        (p / "words.json").write_text(json.dumps(ds, separators=(",", ":")))
        return
    prev = json.loads((p.parent / "211_words/words.json").read_bytes())
    for rows in [prev[k] for k in ["single", "mix", "1", "2", "4"]] + [
        v for k in ["dev", "gate", "final"] for v in prev[k].values()
    ]:
        for b in rows:
            for a, v in re.findall(r"words for (\S+) is: (\S+?)\. ", t.decode(b["ctx"])):
                seen.update((a, v))
    rng.seed(212)

    def enrich(b):
        for row in b["rows"]:
            val = t.decode(row["y"][:-1])
            assert val in t.decode(b["ctx"]) and len(row["y"]) <= 9
            adj = val.split("-")[0]
            row["cut"] = next(i for i in range(1, len(row["y"])) if len(t.decode(row["y"][:i])) >= len(adj))
            assert t.decode(row["y"][: row["cut"]]) == adj
        return b

    # Replay two- and four-key passages
    if stage == 212:
        ds = {"gate": {}, "final": {}, "probe": []}
        for n in [1, 2, 4]:
            ds[str(n)] = [passage(n, 1024 * (1 + i % 2), "train", True) for i in range(2592)]
            if n > 1:
                ds["gate"][str(n)] = [passage(n, 1024 * (1 + i % 2), "gate", True) for i in range(12)]
        for n in [1, 2, 4]:
            for size in [1, 2, 4]:
                if size < 4:
                    ds["probe"] += [enrich(passage(n, size * 1024, "dev")) for i in range(2)]
                for name, pool in [("regular", train), ("novel", [ad[:220], no[:360]])]:
                    ds["final"][f"{n}-{size}-{name}"] = [
                        enrich(passage(n, size * 1024, "final", False, pool)) for i in range(8)
                    ]
        for n in [2, 4]:
            ds["final"][f"swap-{n}"] = list(
                itertools.chain.from_iterable(
                    [passage(n, 1024 * (1 + i % 2), "final", True) for i in range(12)]
                )
            )
        # Use 4K only after four-key mastery. Keep 1K and 2K in the stream.
        ds["long"] = [passage(4, 4096, "train", True) for i in range(1296)]
        assert max(lengths) <= 8
        (p / "replay.json").write_text(json.dumps(ds, separators=(",", ":")))
        return
    prev = json.loads((p.parent / "212_replay/replay.json").read_bytes())
    for rows in [prev[k] for k in ["1", "2", "4", "long", "probe"]] + [
        v for k in ["gate", "final"] for v in prev[k].values()
    ]:
        for b in rows:
            for a, v in re.findall(r"words for (\S+) is: (\S+?)\. ", t.decode(b["ctx"])):
                seen.update((a, v))
    del prev
    # Specialize by fact count and endpoint supervision
    if stage == 213:
        rng.seed(213)
        ds = {"gate": {}, "final": {}, "probe": [], "mix": [], "train": []}
        for i in range(1296):
            n = 1024 * (1 + i % 2)
            keys = [draw()]
            while len(keys) < 4:
                k = draw()
                if len(keys) == 1 and len(query(keys[0])) != len(query(k)):
                    continue
                keys.append(k)
            vals = [draw() for _ in keys]
            start = rng.randrange(len(essay) * 65 // 100 - n)
            ctx = intro + essay[start : start + n - len(intro)]
            pos = sorted(rng.sample(range(len(intro), n - 40), 4))
            while any(y - x < 40 for x, y in itertools.pairwise(pos)):
                pos = sorted(rng.sample(range(len(intro), n - 40), 4))
            rng.shuffle(pos)
            parts = [
                enc(" One of the special magic words for " + k + " is:") + enc(" " + v) + enc(". ")
                for k, v in zip(keys, vals)
            ]
            assert max(map(len, parts)) <= 40
            rows = [{"q": query(k), "y": enc(" " + v) + [151645]} for k, v in zip(keys[:2], vals[:2])]
            assert max(len(row["y"]) for row in rows) <= 9
            ds["train"].append({"ctx": ctx, "pos": pos, "parts": parts, "rows": rows})
        for i in range(216):
            a, b = [1, 2, 4], [1, 2, 4]
            rng.shuffle(a)
            rng.shuffle(b)
            ds["mix"] += list(itertools.chain.from_iterable(([x, y] for x, y in zip(a, b))))
        for n in [1, 2, 4]:
            ds["gate"][str(n)] = [passage(n, 1024 * (1 + i % 2), "gate", True) for i in range(12)]
            for length in [1, 2]:
                ds["probe"] += [passage(n, length * 1024, "dev") for _ in range(2)]
                for name, pool in [("regular", train), ("novel", [ad[:220], no[:360]])]:
                    ds["final"][f"{n}-{length}-{name}"] = [
                        enrich(passage(n, 1024 * length, "final", False, pool)) for _ in range(8)
                    ]
            if n > 1:
                ds["final"][f"swap-{n}"] = list(
                    itertools.chain.from_iterable(
                        [passage(n, 1024 * (1 + i % 2), "final", True) for i in range(8)]
                    )
                )
        labels = {tuple(row["y"]) for b in ds["train"] for row in b["rows"]}
        reserved = {
            tuple(r["y"])
            for rows in [*ds["gate"].values(), ds["probe"], *ds["final"].values()]
            for b in rows
            for r in b["rows"]
        }
        assert not labels & reserved and max(lengths) <= 8
        (p / "stream.json").write_text(json.dumps(ds, separators=(",", ":")))
        return
    old = json.loads((p.parent / "213_specialists/stream.json").read_bytes())
    for b in old["train"]:
        for part in b["parts"]:
            for a, v in re.findall(r"words for (\S+) is: (\S+?)\.", t.decode(part)):
                seen.update((a, v))
    for group in [*old["gate"].values(), old["probe"], *old["final"].values()]:
        for b in group:
            for a, v in re.findall(r"words for (\S+) is: (\S+?)\.", t.decode(b["ctx"])):
                seen.update((a, v))
    # Paired queries and binding controls
    if stage == 214:
        rng.seed(214)
        ds = {"gate": {}, "final": {}, "probe": [], "mix": [], "train": []}
        for i in range(1296):
            n = 1024 * (1 + i % 2)
            keys = [draw()]
            while len(keys) < 4:
                k = draw()
                if len(keys) == 1 and len(query(keys[0])) != len(query(k)):
                    continue
                keys.append(k)
            vals = [draw() for _ in keys]
            start = rng.randrange(len(essay) * 65 // 100 - n)
            ctx = intro + essay[start : start + n - len(intro)]
            pos = sorted(rng.sample(range(len(intro), n - 40), 4))
            while any(y - x < 40 for x, y in itertools.pairwise(pos)):
                pos = sorted(rng.sample(range(len(intro), n - 40), 4))
            rng.shuffle(pos)
            parts = [
                enc(" One of the special magic words for " + k + " is:") + enc(" " + v) + enc(". ")
                for k, v in zip(keys, vals)
            ]
            assert max(map(len, parts)) <= 40
            rows = [{"q": query(k), "y": enc(" " + v) + [151645]} for k, v in zip(keys[:2], vals[:2])]
            assert max(len(row["y"]) for row in rows) <= 9
            ds["train"].append({"ctx": ctx, "pos": pos, "parts": parts, "rows": rows})
        for i in range(216):
            a, b = [1, 2, 4], [1, 2, 4]
            rng.shuffle(a)
            rng.shuffle(b)
            ds["mix"] += list(itertools.chain.from_iterable(([x, y] for x, y in zip(a, b))))
        for n in [1, 2, 4]:
            ds["gate"][str(n)] = [passage(n, 1024 * (1 + i % 2), "gate", True) for i in range(12)]
            for length in [1, 2]:
                ds["probe"] += [passage(n, length * 1024, "dev") for _ in range(2)]
                for name, pool in [("regular", train), ("novel", [ad[:220], no[:360]])]:
                    ds["final"][f"{n}-{length}-{name}"] = [
                        enrich(passage(n, 1024 * length, "final", False, pool)) for _ in range(8)
                    ]
            if n > 1:
                ds["final"][f"swap-{n}"] = list(
                    itertools.chain.from_iterable(
                        [passage(n, 1024 * (1 + i % 2), "final", True) for i in range(8)]
                    )
                )

        # Exchange nouns while preserving adjective, token lengths and all other positions.
        for n in [2, 4]:
            out = []
            for i in range(16):
                b = passage(n, 1024 * (1 + i % 2), "final", True)[0]
                while True:
                    u, v = [t.decode(r["y"][:-1]).strip().split("-") for r in b["rows"]]
                    new = [label(u[0], v[1]), label(v[0], u[1])]
                    if not set(new) & seen and all(
                        len(enc(" " + a)) + 1 == len(r["y"]) for a, r in zip(new, b["rows"])
                    ):
                        break
                    b = passage(n, 1024 * (1 + i % 2), "final", True)[0]
                seen.update(new)
                ctx = b["ctx"].copy()
                rows = []
                for a, r in zip(new, b["rows"]):
                    val = enc(" " + a)
                    prior = r["y"][:-1]
                    (idx,) = [j for j in range(len(ctx)) if ctx[j : j + len(prior)] == prior]
                    ctx[idx : idx + len(prior)] = val
                    rows.append({"q": r["q"], "y": val + [151645]})
                out.extend([b, dict(b, ctx=ctx, rows=rows)])
            ds["final"]["noun-" + str(n)] = out
        labels = {tuple(row["y"]) for b in ds["train"] for row in b["rows"]}
        reserved = {
            tuple(r["y"])
            for rows in [*ds["gate"].values(), ds["probe"], *ds["final"].values()]
            for b in rows
            for r in b["rows"]
        }
        assert not labels & reserved and max(lengths) <= 8
        (p / "stream.json").write_text(json.dumps(ds, separators=(",", ":")))
        return
    counts = [collections.Counter(), collections.Counter()]
    for study in ["213_specialists", "214_binding"]:
        old = json.loads((p.parent / study / "stream.json").read_bytes())
        for i, b in enumerate(old["train"]):
            for part in b["parts"]:
                for a, v in re.findall(r"words for (\S+) is: (\S+?)\.", t.decode(part)):
                    seen.update((a, v))
            for row in b["rows"][: 1 if i % 5 == 4 else 2]:
                for counter, w in zip(counts, t.decode(row["y"][:-1]).strip().split("-")):
                    assert w not in held
                    counter[w] += 1
        for group in [*old["gate"].values(), old["probe"], *old["final"].values()]:
            for b in group:
                for a, v in re.findall(r"words for (\S+) is: (\S+?)\.", t.decode(b["ctx"])):
                    seen.update((a, v))
    # Split adjective and noun familiarity
    if stage == 215:
        rng.seed(215)
        pools = [
            [sorted(w for w, c in counter.items() if c >= 2), reserved]
            for counter, reserved in zip(counts, [ad[:220], no[:360]])
        ]
        ds = {"probe": [], "final": {k: [] for k in ("FF", "FH", "HF", "HH")}}
        used = set()
        for i in range(64):
            b = passage(4, 1024 * (1 + i % 2), "final")
            row = b["rows"][0]
            orig = row["y"][:-1]
            (pos,) = [j for j in range(len(b["ctx"])) if b["ctx"][j : j + len(orig)] == orig]
            base = t.decode(b["ctx"])
            for tries in range(50000):
                a, h, n, m = [rng.choice(pool) for pool in list(itertools.chain.from_iterable(pools))]
                if len({a, h, n, m}) != 4 or any(w in used or w in base.split() for w in (a, h, n, m)):
                    continue
                if len(enc(" " + a)) != len(enc(" " + h)):
                    continue
                words = [label(x, y) for x, y in itertools.product([a, h], [n, m])]
                if seen.intersection(words):
                    continue
                vals = [enc(" " + v) for v in words]
                cut = len(enc(" " + a))
                if len(set(map(len, vals))) > 1 or len(vals[0]) > 8:
                    continue
                if any(v[:cut] != enc(" " + w.split("-")[0]) for v, w in zip(vals, words)):
                    continue
                if vals[0][cut:] != vals[2][cut:] or vals[1][cut:] != vals[3][cut:]:
                    continue
                if vals[0][cut:] == vals[1][cut:]:
                    continue
                break
            else:
                raise ValueError(i)
            used.update([a, h, n, m])
            seen.update(words)
            for key, v, word in zip(ds["final"], vals, words):
                # Restore a clean common suffix even when original and new token lengths differ.
                ctx = b["ctx"][:pos] + v + enc(". ") + b["ctx"][pos + len(orig) + len(enc(". ")) :]
                ctx = (ctx + essay[-20:])[: len(b["ctx"])]
                q = t.decode(row["q"]).split(" for ")[1].split(" mentioned")[0]
                assert "words for " + q + " is: " + word + "." in t.decode(ctx)
                assert len(re.findall(r"words for \S+ is:", t.decode(ctx))) == 4
                w, z = word.split("-")
                ds["final"][key].append(
                    {
                        "ctx": ctx,
                        "rows": [{"q": row["q"], "y": v + [151645], "cut": cut}],
                        "count": 4,
                        "idx": i,
                        "pos": pos,
                        "word": word,
                        "freq": [counts[0][w], counts[1][z]],
                    }
                )
        for group in zip(*ds["final"].values()):
            assert (
                len(
                    {
                        (
                            tuple(b["ctx"][: b["pos"]]),
                            tuple(b["ctx"][b["pos"] + len(b["rows"][0]["y"]) - 1 :]),
                            tuple(b["rows"][0]["q"]),
                        )
                        for b in group
                    }
                )
                == 1
            )
        (p / "stream.json").write_text(json.dumps(ds))
        return
    # Expand vocabulary with WordNet
    if stage == 216:
        rng.seed(216)
        prior = json.loads((p.parent / "215_familiarity/stream.json").read_bytes())
        excluded = set()
        for group in prior["final"].values():
            for b in group:
                excluded.update(b["word"].split("-"))
                for a, v in re.findall(r"words for (\S+) is: (\S+?)\.", t.decode(b["ctx"])):
                    seen.update((a, v))
        lexicon = zipfile.ZipFile(replay.wordnet)

        def index(w, j):
            return len(enc((" " if j == 0 else "-") + w))

        def buckets(pool, j):
            out = collections.defaultdict(list)
            for w in pool:
                out[index(w, j)].append(w)
            return out

        extended = []
        blocked = set(ad + no)
        for j, name in enumerate(["adj", "noun"]):
            words = [
                line.split()[0]
                for line in lexicon.read("wordnet/index." + name).decode().splitlines()
                if line and line[0] != " "
            ]
            words = [
                w for w in words if w.isascii() and w.isalpha() and 3 <= len(w) <= 12 and w not in blocked
            ]
            rng.shuffle(words)
            blocked.update(words)
            sets = buckets(words, j)
            extended.append(
                {
                    l: pool[: (6000 if j else {1: 480, 2: 800, 3: 450, 4: 100}.get(l, 50))]
                    for l, pool in sets.items()
                }
            )
        ds = {"train": [], "probe": [], "final": {}}
        # Reserve new combinations and fresh held-out components first.
        fam = [sorted(w for w, c in counter.items() if c >= 2) for counter in counts]
        nov = [sorted(set(x) - excluded) for x in (ad[:220], no[:360])]
        for key, source in [
            ("FF", fam),
            ("FH", [fam[0], nov[1]]),
            ("HF", [nov[0], fam[1]]),
            ("HH", nov),
            ("single", fam),
            ("two", fam),
        ]:
            n = {"single": 1, "two": 2}.get(key, 4)
            ds["final"][key] = [
                enrich(passage(n, 1024 * (1 + i % 2), "final", False, source))
                for i in range(16 if n < 4 else 48)
            ]
        ds["probe"] = [passage(4, 1024 * (1 + i % 2), "dev", False, nov) for i in range(12)]
        before = set(seen)
        uses = [collections.Counter(), collections.Counter()]
        pending = collections.defaultdict(list)

        def alt(val, flags, balanced):
            parts = val.split("-")
            for attempt in range(200):
                result = []
                for j, w in enumerate(parts):
                    if not flags[j]:
                        result.append(w)
                        continue
                    pool = extended[j][index(w, j)]
                    if balanced:
                        queue = pending[j, index(w, j)]
                        if attempt == 0 and z < 2 and len(queue) > 24 and (i + z + 3 * j) % 10 == 0:
                            result.append(queue.pop(0))
                            continue
                        sample = rng.choices(pool, k=24)
                        result.append(min(sample, key=lambda x: uses[j][x]))
                    else:
                        result.append(rng.choice(pool))
                v = label(*result)
                if v not in seen:
                    seen.add(v)
                    if balanced and z < 2:
                        for j, w in enumerate(result):
                            uses[j][w] += 1
                            if flags[j] and uses[j][w] == 1:
                                pending[j, index(w, j)].append(w)
                    return v
            raise ValueError(val)

        for i in range(1728):
            n = 1024 * (1 + i % 2)
            count = (4, 4, 4, 2, 1)[i % 5]
            keys = [draw()]
            while len(keys) < count:
                k = draw()
                if len(keys) == 1 and len(query(keys[0])) != len(query(k)):
                    continue
                keys.append(k)
            start = rng.randrange(len(essay) * 65 // 100 - n)
            ctx = intro + essay[start : start + n - len(intro)]
            while True:
                pos = sorted(rng.sample(range(len(intro), n - 40), count))
                if all(y - x >= 40 for x, y in itertools.pairwise(pos)):
                    break
            rng.shuffle(pos)
            options = {k: {"rows": [], "parts": []} for k in "ABC"}
            for z, k in enumerate(keys):
                v = draw()
                while len(enc(" " + v)) > 8:
                    v = draw()
                flags = [
                    rng.random() < 0.65 and bool(extended[j].get(index(w, j)))
                    for j, w in enumerate(v.split("-"))
                ]
                vs = [v, alt(v, flags, False), alt(v, flags, True)] if any(flags) else [v] * 3
                assert len({len(enc(" " + w)) for w in vs}) == 1
                for arm, w in zip("ABC", vs):
                    y = enc(" " + w)
                    assert len(y) <= 8 and w not in before
                    part = enc(" One of the special magic words for " + k + " is:") + y + enc(". ")
                    assert len(part) <= 40
                    options[arm]["parts"].append(part)
                    if z < 2:
                        assert all(x not in held for x in w.split("-"))
                        options[arm]["rows"].append({"q": query(k), "y": y + [151645]})
            ds["train"].append({"ctx": ctx, "pos": pos, "options": options})
        (p / "stream.json").write_text(json.dumps(ds, separators=(",", ":")))
        return


def words(replay: Replay) -> None:
    for stage in WORD_STAGES:
        compound_values(replay, stage)


def word_control(replay: Replay) -> dict:
    """Recover the word-only diagnostic subset used by study 217 (study 216)."""
    p = replay.study("216_diversity")
    t = replay.tokenizer

    def read(path):
        return json.loads(path.read_bytes())

    controls = {}
    known = set()
    for study in [
        "211_words/words",
        "212_replay/replay",
        "213_specialists/stream",
        "214_binding/stream",
        "216_diversity/stream",
    ]:

        def scan(b):
            if isinstance(b, list):
                if b and isinstance(b[0], int):
                    return
                for x in b:
                    scan(x)
            elif isinstance(b, dict):
                if "y" in b:
                    known.add(t.decode(b["y"][:-1]).strip())
                for v in b.values():
                    scan(v)

        scan(read(p.parent / (study + ".json")))
    for k, rows in read(p / "worddev.json").items():
        group = []
        for b in rows:
            y = t.encode(" " + b["gold"], add_special_tokens=False).ids
            if len(b["ctx"]) < 600 * int(k[-2]) or b["gold"] in known or len(y) > 8:
                continue
            assert b["gold"] in t.decode(b["ctx"])
            group.append({"ctx": b["ctx"], "rows": [{"q": b["q"], "y": y + [151645]}], "ix": b["ix"]})
            known.add(b["gold"])
        assert len(group) >= 16
        controls["word-" + k] = group[:16]
    return controls


def nouns(replay: Replay) -> None:
    """Distinguish familiar and novel nouns, including previous model errors (study 217)."""
    p = replay.study("217_nouns")
    z = p.parent / "216_diversity"
    t = replay.tokenizer

    def enc(v):
        return t.encode(v, add_special_tokens=False).ids

    def dec(x):
        return t.decode(x)

    def Q(k):
        return enc(
            "What is the special magic word for "
            + k
            + " mentioned in the provided text? The special magic word for "
            + k
            + " mentioned in the provided text is"
        )

    def row(k, v):
        y = enc(" " + v)
        assert len(y) <= 8
        return {"q": Q(k), "y": y + [151645]}

    def read(path):
        return json.loads(path.read_bytes())

    def identity(x):
        return hashlib.sha256(str(x).encode()).hexdigest()

    rng = random.Random(217)
    pat = re.compile(r"words for (\S+) is: (\S+?)\.")

    def facts(ctx):
        return pat.findall(dec(ctx))

    seen = set()

    def prior(b):
        if isinstance(b, list):
            if b and isinstance(b[0], int):
                return
            for x in b:
                prior(x)
        if isinstance(b, dict):
            if "y" in b:
                seen.add(dec(b["y"][:-1]).strip())
            if "parts" in b:
                for part in b["parts"]:
                    for k, v in facts(part):
                        seen.update([k, v])
            if "ctx" in b and "rows" in b:
                for k, v in facts(b["ctx"]):
                    seen.update([k, v])
            for x in b.values():
                prior(x)

    for name in [
        "211_words/words",
        "212_replay/replay",
        "213_specialists/stream",
        "214_binding/stream",
        "215_familiarity/stream",
        "216_diversity/stream",
    ]:
        prior(read(p.parent / (name + ".json")))
    base = read(z / "stream.json")
    parent_words = [dec(r["y"][:-1]).strip() for b in base["train"] for r in b["options"]["B"]["rows"]]
    known = {w.split("-")[1] for w in parent_words}
    assert len(known) == 2792
    final = {}
    for k, group in word_control(replay).items():
        if k.startswith("word-") and "multikey_2" not in k:
            final["dev-" + k[10:]] = group
            prior(group)
    assert len(final) == 6
    for k, batches in read(p / "worddev.json").items():
        group = []
        for b in batches:
            ctx = b["ctx"]
            if len(ctx) < 600 * int(k[-2]):
                continue
            pairs = facts(ctx)
            flat = [w for pair in pairs for w in pair]
            if len(flat) != len(set(flat)) or set(flat) & seen or len(enc(" " + b["gold"])) > 8:
                continue
            if len(pairs) != (4 if "multi" in k else 1):
                continue
            key = dec(b["q"]).split(" for ")[1].split(" mentioned")[0]
            if dict(pairs).get(key) != b["gold"]:
                continue
            assert Q(key) == b["q"]
            group.append({"ctx": ctx, "rows": [row(key, b["gold"])], "seed": b["seed"], "ix": b["ix"]})
            seen.update(flat)
            if len(group) == 16:
                break
        assert len(group) == 16
        final["fresh-" + k[5:]] = group
    rng2 = random.Random(211)

    def words(tag):
        items = sorted(
            {
                w.strip()
                for w in (replay.assets / (tag + "list.txt")).read_text().splitlines()
                if w.strip().isalpha()
            }
        )
        rng2.shuffle(items)
        return items

    ad, no = words("adjective"), words("noun")
    held = set(ad[:220] + no[:360])
    ads = [a for a in ad if a not in held]
    nos = [n for n in no if n not in held]

    def draw():
        while True:
            v = rng.choice(ads) + "-" + rng.choice(nos)
            if v not in seen:
                seen.add(v)
                return v

    def bucket(ws):
        d = collections.defaultdict(list)
        for w in sorted(ws):
            d[len(enc("-" + w))].append(w)
        return d

    lexicon = zipfile.ZipFile(replay.wordnet)

    def extra(tag):
        vals = {
            s.split()[0]
            for s in lexicon.read("wordnet/index." + tag).decode().splitlines()
            if s and s[0] != " "
        }
        return {w for w in vals if w.isascii() and w.isalpha() and 3 <= len(w) <= 12} - set(ad + no)

    others = extra("noun")
    history = {s.partition("-")[2] for s in seen}
    familiar = bucket(known & others)
    novel = bucket(others - history)
    # Contrast one original assignment with three interventions and an intact record permutation.
    diag = collections.defaultdict(list)
    priorhits = manifest("noun_choices.json")

    def group(ctx, pairs, ixs, meta):
        assert facts(ctx) == pairs
        return {"ctx": ctx, "rows": [row(*pairs[j]) for j in ixs], "meta": meta}

    for k, batches in list(final.items()):
        if not k.startswith("dev-multikey_1"):
            continue
        for ix, b in enumerate(batches):
            ctx = b["ctx"]
            s = dec(ctx)
            assert enc(s) == ctx
            pairs = facts(ctx)
            target = dec(b["rows"][0]["q"]).split(" for ")[1].split(" mentioned")[0]
            i = [z[0] for z in pairs].index(target)
            order = [i] + [j for j in range(4) if j != i]
            y = dec(priorhits["word-niah_" + k[4:]][ix]).strip()
            mix = [j for j in order[1:] if pairs[j][1].partition("-")[2] == y.partition("-")[2]]
            j = mix[0] if mix else order[1 + (ix % 3)]
            order = [i, j] + [q for q in order if q not in (i, j)]
            meta = {"key": k, "ix": ix, "pos": i, "other": j, "mixed": bool(mix)}
            orig = group(ctx, pairs, order, meta)
            assert orig["rows"][0] == b["rows"][0]
            diag["all"].append(orig)
            spans = list(pat.finditer(s))

            def edit(ids, only, pairs, s, spans, meta):
                copy = pairs.copy()
                text = s
                for slot, noun in sorted(ids.items(), reverse=True):
                    oldkey, oldval = pairs[slot]
                    newval = oldval.split("-")[0] + "-" + noun
                    assert newval != oldval
                    copy[slot] = oldkey, newval
                    start, end = spans[slot].span(2)
                    text = text[:start] + newval + text[end:]
                    seen.add(newval)
                return group(enc(text), copy, only, meta)

            for which, slot in [("target", i), ("distractor", j)]:
                a, v = pairs[slot]
                pre, noun = v.split("-", 1)
                alt = [
                    w
                    for w in nos
                    if len(enc("-" + w)) == len(enc("-" + noun))
                    and pre + "-" + w not in seen
                    and w not in s
                ]
                rng.shuffle(alt)
                for w in alt:
                    changed = edit({slot: w}, [i], pairs, s, spans, meta)
                    if len(changed["ctx"]) == len(ctx):
                        break
                else:
                    raise ValueError((a, noun))
                diag[which].append(changed)
            sw = edit(
                {i: pairs[j][1].partition("-")[2], j: pairs[i][1].partition("-")[2]},
                [i, j],
                pairs,
                s,
                spans,
                meta,
            )
            assert len(sw["ctx"]) == len(ctx)
            diag["swap"].append(sw)
            starts = [m.start() for m in spans]
            ends = [m.end() for m in spans]
            u, v = sorted([i, j])
            swapped = (
                s[: starts[u]]
                + s[starts[v] : ends[v]]
                + s[ends[u] : starts[v]]
                + s[starts[u] : ends[u]]
                + s[ends[v] :]
            )
            copied = pairs.copy()
            copied[i], copied[j] = copied[j], copied[i]
            diag["reorder"].append(group(enc(swapped), copied, [j], meta))
    assert len(diag["all"]) == 32
    # Same set of replay and novel adjectives in both arms.
    recent = sorted({w.split("-")[0] for w in parent_words})
    intro = enc(
        "A special magic word is hidden within the following text. Make sure to memorize it. I will quiz you about the word afterwards.\n"
    )
    raw = replay.essay
    essay = enc(raw[:650000])

    def blank(n, count, split="train"):
        lo, hi = (0, 65) if split == "train" else (75, 88)
        start = rng.randrange(len(essay) * lo // 100, len(essay) * hi // 100 - n)
        ctx = intro + essay[start : start + n - len(intro)]
        while True:
            pos = sorted(rng.sample(range(len(intro), n - 40), count))
            if all(y - x >= 40 for x, y in itertools.pairwise(pos)):
                break
        rng.shuffle(pos)
        return ctx, pos

    def part(k, w):
        ids = enc(" One of the special magic words for " + k + " is:") + enc(" " + w) + enc(". ")
        assert len(ids) <= 40
        return ids

    probes = []
    for i in range(16):
        ctx, pos = blank(1024 * (1 + i % 2), 4, "probe")
        for j, loc in enumerate(pos):
            key = draw()
            w = draw()
            if not j:
                while True:
                    w = rng.choice(recent) + "-" + rng.choice(no[:360])
                    if w not in seen and len(enc(" " + w)) <= 8:
                        break
                seen.add(w)
                r = row(key, w)
            a = part(key, w)
            ctx[loc : loc + len(a)] = a
        probes.append({"ctx": ctx, "rows": [r]})
    before = set(seen)
    avoid = {v.partition("-")[2] for v in before if "-" in v and v.partition("-")[2] not in known}
    novel = bucket(others - history - avoid)
    avail = {l: lst.copy() for l, lst in novel.items()}
    for lst in avail.values():
        rng.shuffle(lst)

    def variants(adj, noun, change):
        length = len(enc("-" + noun))
        if change and familiar[length] and avail.get(length):
            for _ in range(30):
                a = adj + "-" + rng.choice(familiar[length])
                b = adj + "-" + avail[length][-1]
                if b in seen:
                    break
                if a in seen:
                    continue
                if len(enc(" " + a)) <= 8 and len(enc(" " + a)) == len(enc(" " + b)):
                    seen.update([a, b])
                    avail[length].pop()
                    return a, b
        for _ in range(100):
            v = adj + "-" + noun
            if v not in seen and len(enc(" " + v)) <= 8:
                seen.add(v)
                return v, v
            noun = rng.choice(nos)
        raise ValueError(adj)

    train = []
    arms = "RN"
    num = 0
    for i in range(1728):
        n = 1024 * (1 + i % 2)
        count = (4, 4, 4, 2, 1)[i % 5]
        ctx, pos = blank(n, count)
        keys = [draw()]
        while len(keys) < count:
            k = draw()
            if len(keys) == 1 and len(Q(keys[0])) != len(Q(k)):
                continue
            keys.append(k)
        options = {a: {"rows": [], "parts": []} for a in arms}
        for j, key in enumerate(keys):
            adj = rng.choice(recent) if rng.random() < 0.65 else rng.choice(ads)
            vals = variants(adj, rng.choice(nos), j < 2 and rng.random() < 0.70)
            num += int(vals[0] != vals[1])
            for a, v in zip(arms, vals, strict=True):
                assert v not in before
                options[a]["parts"].append(part(key, v))
                if j < 2:
                    options[a]["rows"].append(row(key, v))
        train.append({"ctx": ctx, "pos": pos, "options": options})
    assert num > 1550
    (p / "stream.json").write_text(
        json.dumps({"train": train, "probe": probes, "final": final, "diag": diag}, separators=(",", ":"))
    )
