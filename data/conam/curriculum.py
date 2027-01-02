"""Small-scale association, selection, order, length and RULER adaptation stages."""

import collections
import copy
import itertools
import json
import random
import re

from data.conam.sources import Replay, manifest


def micro(replay: Replay) -> None:
    """Vary the number, assignment and order of facts (study 187)."""
    T = replay.study("187_micro")
    tok = replay.tokenizer

    def ids(t):
        return tok.encode(t, add_special_tokens=False).ids

    keys = ["Alice", "Bob", "Charlie"]
    values = ["apple", "blue", "green", "red"]
    filler = replay.filler

    def make(n, m):
        data = []
        for order in itertools.permutations(keys[:m], n):
            for vs in itertools.permutations(values, n):
                x = filler[:]
                rows = []
                for p, k, v in zip({1: [48], 2: [48, 304], 3: [48, 176, 304]}[n], order, vs):
                    prefix = "\nThe passkey for " + k + " is"
                    text = ids(prefix + " " + v + ".\n")
                    i = p + len(ids(prefix))
                    x[p : p + len(text)] = text
                    target = ids(" " + v)
                    assert len(target) == 1 and x[i] == target[0]
                    rows.append(
                        {
                            "q": ids("What is the passkey for " + k + "?\nThe passkey for " + k + " is"),
                            "y": target + [151645],
                            "key": k,
                            "gold": v,
                            "pos": i,
                            "others": [w for w in vs if w != v],
                        }
                    )
                data.append({"ctx": x, "rows": rows})
        assert len({tuple(t["ctx"]) for t in data}) == len(data)
        assert len({len(r["q"]) for t in data for r in t["rows"]}) == 1
        random.Random(17201).shuffle(data)
        return data

    ds = {k: make(n, m) for k, n, m in [("A", 1, 3), ("B", 2, 2), ("C", 2, 3), ("D", 3, 3)]}
    (T / "panels.json").write_text(json.dumps(ds))


def selection(replay: Replay) -> None:
    """Perturb the same micro passages one factor at a time (study 188)."""
    T = replay.study("188_selection")
    P = T.parent / "187_micro"
    pan = json.loads((P / "panels.json").read_bytes())
    train = pan["C"]
    tokenizer = replay.tokenizer

    def ids(t):
        return tokenizer.encode(t, add_special_tokens=False).ids

    def change(d, kind):
        b = copy.deepcopy(d)
        if kind == "shift":
            b["ctx"] = b["ctx"][-32:] + b["ctx"][:-32]
        for t in b["rows"]:
            key = t["key"]
            pos = t["pos"]
            if kind == "shift":
                t["pos"] += 32
            if kind == "paraphrase":
                t["q"] = ids("Which word belongs to " + key + "?\nThe passkey for " + key + " is")
            if kind == "names":
                name = {"Alice": "John", "Bob": "Mary", "Charlie": "David"}[key]
                assert len(ids(" " + name)) == 1
                assert b["ctx"][pos - 2] == ids(" " + key)[0]
                b["ctx"][pos - 2] = ids(" " + name)[0]
                t.update(
                    q=ids("What is the passkey for " + name + "?\nThe passkey for " + name + " is"),
                    key=name,
                )
            if kind == "values":
                word = {"apple": "yellow", "blue": "black", "green": "white", "red": "orange"}[t["gold"]]
                assert len(ids(" " + word)) == 1
                t["gold"] = word
                b["ctx"][pos] = t["y"][0] = ids(" " + word)[0]
            assert b["ctx"][t["pos"]] == t["y"][0]
        return b

    tests = {kind: [change(b, kind) for b in train] for kind in ["shift", "paraphrase", "names", "values"]}
    tests["one"] = pan["A"]
    tests["three"] = pan["D"][:24]

    def signature(b):
        return tuple(b["ctx"]), tuple(sorted(tuple(t["q"]) for t in b["rows"]))

    for k, rows in tests.items():
        assert not set(map(signature, rows)) & set(map(signature, train))
        assert len({len(t["q"]) for b in rows for t in b["rows"]}) == 1, k
    (T / "tests.json").write_text(json.dumps(tests))


def decode(replay: Replay) -> None:
    """Introduce held-out one-token words (study 191)."""
    T = replay.study("191_decode")
    root = T.parent
    tok = replay.tokenizer
    orig = json.loads((root / "187_micro/panels.json").read_bytes())["C"]
    old = json.loads((root / "188_selection/tests.json").read_bytes())
    templates = {tuple(t["key"] for t in b["rows"]): b for b in orig}
    known = sorted({t["y"][0] for b in orig for t in b["rows"]})
    exclude = (
        {t["y"][0] for b in old["values"] for t in b["rows"]}
        | {i for b in orig for i in b["ctx"]}
        | {i for b in orig for t in b["rows"] for i in t["q"]}
    )
    pool = []
    for word in [
        "moon",
        "river",
        "chair",
        "ocean",
        "glass",
        "mountain",
        "train",
        "sun",
        "music",
        "train",
        "tree",
        "sky",
        "forest",
        "winter",
        "beach",
        "paper",
        "stone",
        "cloud",
        "house",
        "book",
        "mouse",
        "water",
        "garden",
        "star",
        "flower",
        "snow",
        "horse",
        "lake",
        "summer",
        "bread",
        "light",
        "window",
        "fire",
        "tree",
        "room",
        "floor",
        "ship",
        "grass",
        "sea",
        "car",
        "road",
        "gold",
        "camera",
        "bridge",
        "wood",
        "table",
        "door",
        "city",
        "computer",
        "fish",
        "dog",
        "cat",
        "milk",
        "world",
        "ball",
        "bird",
        "box",
        "piano",
        "wind",
        "night",
        "rain",
        "garden",
        "earth",
        "salt",
        "tiger",
        "spring",
        "village",
        "shoe",
        "hat",
        "boat",
        "heart",
        "coffee",
        "island",
    ]:
        ids = tok.encode(" " + word, add_special_tokens=False).ids
        if len(ids) == 1 and ids[0] not in exclude and ids[0] not in pool:
            pool.append(ids[0])
    random.Random(191).shuffle(pool)
    held = pool[:12]
    train = known + pool[12:44]
    assert len(set(train + held)) == 48 and len(known) == 4

    def pair(keys, x, y):
        b = copy.deepcopy(templates[keys])
        for t, v in zip(b["rows"], (x, y)):
            assert b["ctx"][t["pos"]] == t["y"][0]
            b["ctx"][t["pos"]] = t["y"][0] = v
            t["gold"] = tok.decode([v]).strip()
            t.pop("others", None)
        return b

    def grid(values):
        return [
            pair(k, x, y)
            for i in range(0, len(values), 4)
            for k in templates
            for x, y in itertools.permutations(values[i : i + 4], 2)
        ]

    # Exclude within-group matches from fitting. Balance roles, partners, names, and order.
    rng = random.Random(17201)
    groups = [train[i : i + 4] for i in range(0, 36, 4)]
    fit = []
    for keys in sorted(templates):
        for i, g in enumerate(groups):
            for offset in (1, 3):
                donor = groups[(i + offset) % 9].copy()
                rng.shuffle(donor)
                fit.extend(pair(keys, x, y) for x, y in zip(g, donor))
    rng.shuffle(fit)
    tests = dict(
        familiar=orig,
        recombined=grid(train[4:16]),
        held=grid(held),
        mixed=[],
        **{k: old[k] for k in ["one", "three", "names", "paraphrase", "shift"]},
    )
    for j, k in enumerate(sorted(templates)):
        for i, v in enumerate(held):
            f = known[(i + j) % 4]
            tests["mixed"].extend([pair(k, v, f), pair(k, f, v)])
    assert not set(held) & {i for b in fit for i in b["ctx"]}
    assert len(fit) == 432 and len({tuple(b["ctx"]) for b in fit}) == 432
    assert all(sum(t["y"][0] == v for b in fit for t in b["rows"]) == 24 for v in train)
    assert not {tuple(b["ctx"]) for b in fit} & {tuple(b["ctx"]) for rows in tests.values() for b in rows}
    data = {
        "fit": fit,
        "tests": tests,
        "train": train,
        "held": held,
        "known": known,
        "words": {str(i): tok.decode([i]).strip() for i in train + held},
    }
    (T / "data.json").write_text(json.dumps(data))


def scale(replay: Replay) -> None:
    """Expand the vocabulary with disjoint held-out values (study 193)."""
    T = replay.study("193_scale")
    root = T.parent
    tok = replay.tokenizer
    orig = json.loads((root / "187_micro/panels.json").read_bytes())["C"]
    old = json.loads((root / "188_selection/tests.json").read_bytes())
    prior = json.loads((root / "191_decode/data.json").read_bytes())
    templates = {tuple(t["key"] for t in b["rows"]): b for b in orig}
    known = prior["known"]
    exclude = (
        set(prior["train"] + prior["held"])
        | {t["y"][0] for b in old["values"] for t in b["rows"]}
        | {i for b in orig for i in b["ctx"]}
        | {i for b in orig for t in b["rows"] for i in t["q"]}
    )

    pool = []
    # Frozen Qwen token IDs meeting the original dictionary and round-trip tests.
    for i in manifest("eligible_tokens.json"):
        if i not in exclude:
            pool.append(i)
    pool = pool[:5000]
    random.Random(193).shuffle(pool)
    held = pool[:16]
    train = prior["train"] + pool[16 : 16 + 2012]
    assert len(set(train + held)) == 2064

    def pair(keys, x, y):
        b = copy.deepcopy(templates[keys])
        for t, v in zip(b["rows"], (x, y)):
            assert b["ctx"][t["pos"]] == t["y"][0]
            b["ctx"][t["pos"]] = t["y"][0] = v
            t["gold"] = tok.decode([v]).strip()
            t.pop("others", None)
        return b

    def grid(values):
        return [
            pair(k, x, y)
            for i in range(0, len(values), 4)
            for k in templates
            for x, y in itertools.permutations(values[i : i + 4], 2)
        ]

    fit = {}
    keys = sorted(templates)
    for size in (128, 512, 2048):
        rng = random.Random(17201)
        tokens = train[:size]
        groups = [tokens[i : i + 4] for i in range(0, size, 4)]
        samples = []
        for j in range(2048 // size):
            cycle = []
            for i, g in enumerate(groups):
                donor = groups[(i + j + 1) % len(groups)].copy()
                rng.shuffle(donor)
                for x, y in zip(g, donor):
                    cycle.append((x, y))
            rng.shuffle(cycle)
            samples.extend([pair(keys[(i + j * size) % 6], x, y) for i, (x, y) in enumerate(cycle)])
        assert len({tuple(b["ctx"]) for b in samples}) == 2048
        assert set(collections.Counter(t["y"][0] for b in samples for t in b["rows"]).values()) == {
            4096 // size
        }
        fit[str(size)] = samples
    tests = dict(
        familiar=orig,
        recombined=grid(train[36:48]),
        held=grid(held),
        mixed=[],
        **{k: old[k] for k in ["one", "three", "names", "paraphrase", "shift"]},
    )
    for j, k in enumerate(keys):
        for i, v in enumerate(held):
            f = known[(i + j) % 4]
            tests["mixed"].extend([pair(k, v, f), pair(k, f, v)])
    for rows in fit.values():
        assert not set(held) & {i for b in rows for i in b["ctx"]}
        assert not {tuple(b["ctx"]) for b in rows} & {
            tuple(b["ctx"]) for data in tests.values() for b in data
        }
    data = {
        "fit": fit,
        "tests": tests,
        "train": train,
        "held": held,
        "known": known,
        "words": {str(i): tok.decode([i]).strip() for i in train + held},
    }
    (T / "data.json").write_text(json.dumps(data, separators=(",", ":")))


def partners(replay: Replay) -> None:
    """Pair each answer with different distractors (study 194)."""
    T = replay.study("194_partners")
    load = lambda p: json.loads(p.read_bytes())
    d = load(T.parent / "193_scale/data.json")
    tok = replay.tokenizer
    f = replay.filler
    single = {}
    for b in d["tests"]["held"]:
        for i, r in enumerate(b["rows"]):
            a = 48 + i * 256
            ctx = f.copy()
            ctx[a : a + 128] = b["ctx"][a : a + 128]
            assert ctx[r["pos"]] == r["y"][0] and len(set(ctx) & set(d["held"])) == 1
            single[tuple(ctx)] = {"ctx": ctx, "rows": [r]}
    assert len(single) == 96
    d["tests"]["solo"] = list(single.values())
    old = d["fit"]["2048"]
    new = copy.deepcopy(old)
    keys = collections.defaultdict(list)
    for i, b in enumerate(old):
        keys[tuple(t["key"] for t in b["rows"])].append(i)
    v = lambda b, j: b["rows"][j]["y"][0]
    groups = {x: i // 4 for i, x in enumerate(d["train"])}
    seen = {frozenset([v(b, 0), v(b, 1)]) for b in old}
    rng = random.Random(194)
    for ids in keys.values():
        donors = ids.copy()
        while True:
            rng.shuffle(donors)
            pairs = [(v(old[i], 0), v(old[j], 1)) for i, j in zip(ids, donors)]
            ps = {frozenset(p) for p in pairs}
            if len(ps) == len(ids) and not ps & seen and all(groups[x] != groups[y] for x, y in pairs):
                break
        seen.update(ps)
        for i, j in zip(ids, donors):
            r = new[i]["rows"][1] = copy.deepcopy(old[j]["rows"][1])
            new[i]["ctx"][r["pos"]] = r["y"][0]
    assert len(seen) == 4096
    exposure = lambda rows: sorted((r["y"][0], r["key"], r["pos"]) for b in rows for r in b["rows"])
    assert exposure(old) == exposure(new)
    evalctx = {tuple(b["ctx"]) for rows in d["tests"].values() for b in rows}
    held = {d["words"][str(t)] for t in d["held"]}
    for b in old + new:
        assert tuple(b["ctx"]) not in evalctx
        ids = b["ctx"] + list(itertools.chain.from_iterable([t["q"] for t in b["rows"]]))
        assert (
            not set(ids) & set(d["held"]) and not set(re.findall("[a-z]+", tok.decode(ids).lower())) & held
        )
    d["fit"] = {"replay": old, "fresh": new}
    (T / "data.json").write_text(json.dumps(d, separators=(",", ":")))


def identity_inputs(replay: Replay):
    T = replay.root / "196_identity"
    load = lambda p: json.loads(p.read_bytes())
    d = load(T.parent / "194_partners/data.json")
    tok = replay.tokenizer
    ids = lambda t: tok.encode(t, add_special_tokens=False).ids
    f = replay.filler
    test = {tuple(b["ctx"]) for rows in d["tests"].values() for b in rows}
    names = ["Alice", "Bob", "Charlie"]
    extras = ["David", "Emma", "John", "Mary", "Tom", "Sarah", "Jack", "James"]

    def make(ks, values):
        x = f[:]
        rows = []
        for p, k, v in zip({1: [48], 2: [48, 304], 3: [48, 176, 304]}[len(ks)], ks, values):
            prefix = ids("\nThe passkey for " + k + " is")
            answer = prefix + [v] + ids(".\n")
            x[p : p + len(answer)] = answer
            q = ids("What is the passkey for " + k + "?\nThe passkey for " + k + " is")
            rows.append(
                {"key": k, "y": [v, 151645], "pos": p + len(prefix), "gold": d["words"][str(v)], "q": q}
            )
        assert tuple(x) not in test and len(x) == 512
        assert not set(d["held"]) & set(x + list(itertools.chain.from_iterable([r["q"] for r in rows])))
        return {"ctx": x, "rows": rows}

    return make, names, extras, d, tok, load, f


def identity(replay: Replay) -> None:
    """Replay identical examples for each address comparison (study 196)."""
    T = replay.study("196_identity")
    make, names, extras, d, _tok, _load, _f = identity_inputs(replay)

    def create(kind, seed):
        rng = random.Random(seed)
        pool = d["train"][48:]
        rng.shuffle(pool)
        stream = []
        for i in range(128):
            variable = kind in ("counts", "combined")
            n = [1, 2, 3, 2][i % 4] if variable else 2
            batch = []
            for j in range(2):
                keys = random.Random(seed + 3 * i + j).sample(names + extras if variable else names, n)
                values = pool[8 * i + 4 * j : 8 * i + 4 * j + n]
                if kind in ("mixed", "combined") and n > 1 and j == 0:
                    values[i // 4 % n] = d["known"][i % 4] if not variable else d["known"][(i // 4 + i) % 4]
                if kind in ("swap", "combined") and n > 1:
                    if j == 0:
                        pair = [make(keys, values), make(keys, values[::-1])]
                        k0, v0 = keys, values
                    else:
                        pair = [make(k0[::-1], v0), make(k0[::-1], v0[::-1])]
                else:
                    other = values[:]
                    changed = (i + j) % n
                    if values[changed] in d["known"]:
                        changed = (changed + 1) % n
                    other[changed] = pool[8 * i + 4 * j + n]
                    pair = [make(keys, values), make(keys, other)]
                batch.extend(pair)
            assert len({len(t["q"]) for b in batch for t in b["rows"]}) == 1
            stream.append(batch)
        return stream

    x = create("base", 196)
    (T / "stream.json").write_text(
        json.dumps({k: x for k in ("context", "token", "blend", "address", "both")}, separators=(",", ":"))
    )


def competition(replay: Replay) -> None:
    """Vary competition and reverse assignments (study 197)."""
    U = replay.study("197_curriculum")
    make, names, extras, d, tok, load, _f = identity_inputs(replay)
    seen = {
        tuple(b["ctx"])
        for batches in load(U.parent / "196_identity/stream.json")["context"]
        for b in batches
    }
    seen.update(tuple(b["ctx"]) for rows in d["fit"].values() for b in rows)
    reserved = {t["key"] for b in d["tests"]["names"] for t in b["rows"]}
    more = sorted(set(extras) - reserved)
    held = {d["words"][str(i)] for i in d["held"]}

    def generate(arm):
        pool = d["train"][48:]
        random.Random(197).shuffle(pool)
        stream = []
        mix_count = 0
        for i in range(128):
            stage = i // 32
            variable = arm == "variable" or (arm == "staged" and stage == 3)
            n = [1, 2, 3, 2][i % 4] if variable else 2
            swaps = arm == "swaps" or (arm == "staged" and stage >= 2 and n == 2)
            mix = arm == "mixed" or (arm == "staged" and stage >= 1)
            batch = []
            for j in range(1 if swaps else 2):
                keys = random.Random(197 + 3 * i + j).sample(names + more if variable else names, n)
                values = pool[8 * i + 4 * j : 8 * i + 4 * j + n]
                if mix and n > 1 and ((swaps and i % 2 == 1) or (not swaps and j == 0)):
                    values[(mix_count // 4) % n] = d["known"][mix_count % 4]
                    mix_count += 1
                if swaps:
                    for ks in (keys, keys[::-1]):
                        batch.extend([make(ks, values), make(ks, values[::-1])])
                else:
                    other = values[:]
                    changed = (i + j) % n
                    if other[changed] in d["known"]:
                        changed = (changed + 1) % n
                    other[changed] = pool[8 * i + 4 * j + n]
                    batch.extend([make(keys, values), make(keys, other)])
            assert len(batch) == 4 and len({len(t["q"]) for b in batch for t in b["rows"]}) == 1
            for b in batch:
                assert tuple(b["ctx"]) not in seen
                assert not held & set(re.findall("[a-z]+", tok.decode(b["ctx"]).lower()))
            stream.append(batch)
        targets = [t["y"][0] for batch in stream for b in batch for t in b["rows"]]
        assert len(targets) == 1024
        return stream

    data = {arm: generate(arm) for arm in ("diverse", "mixed", "swaps", "variable", "staged")}
    (U / "stream.json").write_text(json.dumps(data, separators=(",", ":")))


def held_inputs(replay: Replay):
    T = replay.root / "198_confirm"
    make, names, _, d, tok, load, f = identity_inputs(replay)
    exclude = set(d["train"] + d["held"] + load(T.parent / "191_decode/data.json")["held"])

    pool = []
    used = set()
    for data in [d["tests"], d["fit"]]:
        for rows in data.values():
            for b in rows:
                used.update(b["ctx"])
                for t in b["rows"]:
                    used.update(t["q"])
    for path in ["196_identity", "197_curriculum"]:
        for batches in load(T.parent / path / "stream.json").values():
            for batch in batches:
                for b in batch:
                    used.update(b["ctx"])
                    for t in b["rows"]:
                        used.update(t["q"])
    words = {tok.decode([i]).lower().strip() for i in used}
    # Frozen Qwen token IDs meeting the original dictionary and round-trip tests.
    for i in manifest("eligible_tokens.json"):
        if i not in exclude | used and tok.decode([i]).strip() not in words:
            pool.append(i)
    random.Random(198).shuffle(pool)
    assert len(pool) > 1100

    def panels(values):
        d["words"].update({str(v): tok.decode([v]).strip() for v in values})

        def place(keys, vs, ps):
            b = make(keys, vs)
            x = f.copy()
            for r, p, old in zip(b["rows"], ps, [48, 304]):
                length = len(
                    tok.encode(
                        "\nThe passkey for " + r["key"] + " is " + r["gold"] + ".\n",
                        add_special_tokens=False,
                    ).ids
                )
                x[p : p + length] = b["ctx"][old : old + length]
                r["pos"] += p - old
                assert x[r["pos"]] == r["y"][0]
            b["ctx"] = x
            return b

        ks = list(itertools.permutations(names, 2))
        pairs = [
            (k, v)
            for i in range(0, len(values), 4)
            for k in ks
            for v in itertools.permutations(values[i : i + 4], 2)
        ]
        mixed = []
        for i, v in enumerate(values):
            for j, k in enumerate(ks):
                other = d["known"][(i + j) % 4]
                for pair in [(v, other), (other, v)]:
                    mixed.append(make(k, pair))
        return {
            "held": [make(k, v) for k, v in pairs],
            "early": [place(k, v, [48, 176]) for k, v in pairs],
            "late": [place(k, v, [176, 304]) for k, v in pairs],
            "solo": [place([k], [v], [p]) for k in names for v in values for p in (48, 176, 304)],
            "mixed": mixed,
        }

    return make, names, d, tok, load, f, panels, pool


def held(replay: Replay) -> None:
    """Reserve evaluation vocabulary and test insertion positions (study 198)."""
    T = replay.study("198_confirm")
    _make, _names, d, _tok, _load, _f, panels, pool = held_inputs(replay)
    fresh, reserve = pool[:32], pool[32:64]

    out = panels(fresh)
    out.update(dev=d["tests"]["held"], original=d["tests"]["familiar"])
    for bs in out.values():
        assert len({tuple(b["ctx"]) for b in bs}) == len(bs)
    (T / "data.json").write_text(
        json.dumps(
            {"tests": out, "held": fresh, "reserved": reserve, "pool": pool[64:], "words": d["words"]},
            separators=(",", ":"),
        )
    )


def positions(replay: Replay) -> None:
    """Counterbalance fact positions (study 199)."""
    T = replay.study("199_scale")
    make, names, d, tok, load, f, panels, _ = held_inputs(replay)
    D = T.parent / "198_confirm"
    ds = load(D / "data.json")
    pool = ds["pool"][:2304]
    reserve = ds["reserved"]
    tests = panels(reserve)
    tests["original"] = d["tests"]["familiar"]
    tests["dev"] = d["tests"]["held"]
    d["words"].update({str(i): tok.decode([i]).strip() for i in pool})
    avoid = set(reserve + ds["held"] + d["held"])
    assert len(set(pool)) == 2304 and not set(pool) & avoid

    def move(b, pos):
        ctx = f[:]
        for t, p, start in zip(b["rows"], pos, [48, 304]):
            n = len(
                tok.encode(
                    "\nThe passkey for " + t["key"] + " is " + t["gold"] + ".\n", add_special_tokens=False
                ).ids
            )
            ctx[p : p + n] = b["ctx"][start : start + n]
            t["pos"] += p - start
            assert ctx[t["pos"]] == t["y"][0]
        assert not set(ctx) & avoid and len(ctx) == 512
        return {"rows": b["rows"], "ctx": ctx}

    def stream(jitter):
        rng = random.Random(199)
        pr = random.Random(201)
        out = []
        for i in range(384):
            batch = []
            for j in range(2):
                x, y, z = pool[6 * i + 3 * j : 6 * i + 3 * j + 3]
                if j == 0:
                    x = d["known"][i % 4]
                keys = rng.sample(names, 2)
                flip = (i // 4 + j) % 2
                pos = (pr.randrange(24, 220), pr.randrange(256, 460)) if jitter else (48, 304)
                for v in ([x, y], [x, z]):
                    batch.append(move(make(keys, v[::-1] if flip else v), pos))
            out.append(batch)
        return out

    streams = {k: stream(k == "varied") for k in ["fixed", "varied"]}
    for st in streams.values():
        targets = [r["y"][0] for batch in st for b in batch for r in b["rows"]]
        assert len(targets) == 3072 and len(set(targets)) == 1924
        assert len({tuple(b["ctx"]) for batch in st for b in batch}) == 1536
    (T / "data.json").write_text(
        json.dumps(
            {"tests": tests, "streams": streams, "held": reserve, "words": d["words"]},
            separators=(",", ":"),
        )
    )


def order(replay: Replay) -> None:
    """Train on paired presentation orders (study 201)."""
    T = replay.study("201_invariance")
    make, names, d, tok, load, _f, panels, _ = held_inputs(replay)
    old = load(T.parent / "199_scale/data.json")
    prev = load(T.parent / "198_confirm/data.json")
    pool = prev["pool"][2304:]
    fresh = pool[:32]
    train = pool[32 : 32 + 3 * 192]
    avoid = set(fresh + old["held"] + prev["held"] + d["held"])
    assert not set(train) & avoid
    out = panels(fresh)
    out.update(
        original=old["tests"]["original"],
        dev=old["tests"]["held"],
        three=d["tests"]["three"],
        names=d["tests"]["names"],
    )
    d["words"].update({str(t): tok.decode([t]).strip() for t in train})
    rng = random.Random(201)
    stream = []
    for i in range(192):
        ks = rng.sample(names, 2)
        x, y, z = train[i * 3 : i * 3 + 3]
        if i % 2 == 0:
            x = d["known"][(i // 2) % 4]
        batch = []
        for reverse in (False, True):
            for v in ([x, y], [x, z]):
                batch.append(make(ks[::-1], v[::-1]) if reverse else make(ks, v))
        for a, b in zip(batch[:2], batch[2:]):
            assert [(r["key"], r["y"]) for r in a["rows"]] == [(r["key"], r["y"]) for r in b["rows"][::-1]]
        stream.append(batch)
    for b in [b for batch in stream for b in batch]:
        assert not set(b["ctx"]) & avoid
    words = {tok.decode([i]).strip().lower() for i in fresh}
    seen = set()

    def check(b):
        text = tok.decode(
            b["ctx"] + list(itertools.chain.from_iterable([t["q"] + t["y"][:1] for t in b["rows"]]))
        ).lower()
        seen.update(re.findall("[a-z]+", text))

    for k in ("196_identity", "197_curriculum"):
        for arm in load(T.parent / k / "stream.json").values():
            for batch in arm:
                for b in batch:
                    check(b)
    for arm in old["streams"].values():
        for batch in arm:
            for b in batch:
                check(b)
    for rows in [*d["fit"].values(), d["tests"]["familiar"], *stream]:
        for b in rows:
            check(b)
    assert not seen & words
    (T / "data.json").write_text(
        json.dumps(
            {"stream": stream, "tests": out, "held": fresh, "words": d["words"]}, separators=(",", ":")
        )
    )


def joint(replay: Replay) -> None:
    """Combine variable-length answers and competition (study 206)."""
    p = replay.study("206_joint")
    tok = replay.tokenizer
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    f = json.loads((p.parent / "201_invariance/data.json").read_text())["tests"]["original"][0]["ctx"]
    f[48:57] = f[80:89]
    f[304:313] = f[120:129]
    names = [
        v
        for v in [
            "Alice",
            "Bob",
            "Charlie",
            "David",
            "Emma",
            "Frank",
            "George",
            "Henry",
            "John",
            "Mark",
            "Mary",
            "Jane",
            "Paul",
            "James",
        ]
        if len(enc(" " + v)) == 1
    ][:8]
    colors = ["red", "blue", "green", "apple", "gold", "white", "black", "yellow"]
    assert len(names) == 8 and all(len(enc(" " + v)) == 1 for v in colors)

    def vals(k):
        if k == "position":
            return colors
        return [
            a + b
            for a in ("red", "blue")
            for b in {
                "suffix": [" apple", " car", " ring", " cat"],
                "stop": ["", " apple", " apple tree", " car"],
                "joint": ["", " apple", " car", " apple tree"],
            }[k]
        ]

    def passage(k, ids, keys):
        n = len(ids)
        chunks = [f.copy() for _ in range(2 if k in ["B2", "B3", "B4"] else 1)]
        rows = []
        for j, (key, i) in enumerate(zip(keys, ids)):
            val = vals(k)[i]
            v = enc((" " if k != "A5" else "") + val)
            if k == "A5":
                assert len(v) == 7
            if k in ("A1", "A2", "A3"):
                assert len(v) == 2
            prompt = "The passkey for " + key + " is"
            pre = enc("\n" + prompt)
            pos = 48 + (256 if n <= 2 else 56) * j
            piece = pre + v + enc(".\n")
            z = chunks[j if k in ("B2", "B4") else 0]
            z[pos : pos + len(piece)] = piece
            rows.append(
                {
                    "key": key,
                    "q": enc("What is the passkey for " + key + "?\n" + prompt),
                    "y": v + [151645],
                    "pos": pos + len(pre),
                }
            )
        if k == "B4":
            chunks.append(f)
        return {"ctx": list(itertools.chain.from_iterable(chunks)), "rows": rows}

    data = {"filler": f}

    # Four keys. Independent Latin rotations cover every key at every slot.
    def paired_panel(k):
        rng = random.Random(206)

        def row(v, order):
            return passage(k, [v[j] for j in order], [names[j] for j in order])

        pool = []
        for i, j in itertools.combinations(range(4), 2):
            for l, m in itertools.combinations(range(4, 8), 2):
                pool.extend(itertools.permutations([i, j, l, m]))
        rng.shuffle(pool)

        def make(count, excluded):
            out = []
            while len(out) < count:
                v = pool.pop()
                # Binding held out as a group, including its swapped partner
                i, j = [t for t in range(4) if v[t] < 4]
                u = list(v)
                u[i], u[j] = u[j], u[i]
                if tuple(u) in excluded or v in excluded:
                    continue
                excluded.update((tuple(u), v))
                out.append((v, u))
            return out

        seen = set()
        train = make(16, seen)
        test = make(8, seen)
        perm = list(itertools.permutations(range(4)))
        rng.shuffle(perm)

        def panels(fixed):
            tr = []
            te = []
            for i, pair in enumerate(train):
                shift = i % 4
                order = list(range(4)) if fixed else [(j + shift) % 4 for j in perm[i // 4]]
                tr.extend(row(v, order) for v in pair)
            for i, pair in enumerate(test):
                for order in [list(range(4)), [j for j in perm if all(a != b for a, b in enumerate(j))][i]]:
                    te.extend(row(v, order) for v in pair)
            return {"train": tr, "test": te}

        data[k] = panels(k in ["suffix", "stop"])
        if k == "position":
            data["fixed"] = panels(True)
        for rows in data[k].values():
            assert len({tuple(b["ctx"]) for b in rows}) == 32
            assert {tuple(t["y"]) for b in rows for t in b["rows"]} == {
                tuple(enc(" " + w) + [151645]) for w in vals(k)
            }
            assert all(len(b["ctx"]) == 512 for b in rows)

    for task in ("position", "suffix", "stop", "joint"):
        paired_panel(task)
    (p / "data.json").write_text(json.dumps(data))


def numeric(replay: Replay) -> None:
    """Add numeric values and essay backgrounds (study 209)."""
    p = replay.study("209_ruler")
    tok = replay.tokenizer
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    raw = replay.essay
    essay = enc(raw[:380000])
    noise = (
        enc("The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again.\n")
        * 100
    )
    names = [
        k
        for k in [
            "Alice",
            "Bob",
            "Charlie",
            "David",
            "Emma",
            "Frank",
            "George",
            "Henry",
            "John",
            "Mark",
            "Mary",
            "Jane",
            "Paul",
            "James",
            "Peter",
            "Susan",
            "Tom",
            "Max",
            "Jack",
            "Tim",
            "Leo",
            "Rose",
            "Ben",
            "Sara",
            "Mike",
            "Eric",
            "Chris",
            "Alex",
            "Sam",
            "Linda",
            "Wendy",
            "June",
            "Grace",
            "Anna",
            "May",
            "Lucy",
            "Scott",
            "Bill",
            "Tony",
        ]
        if len(enc(" " + k)) == 1
    ]
    assert len(names) >= 16 and enc("0123456789") == list(range(15, 25))
    rng = random.Random(209)
    pool = set()
    ds = {
        "essay": essay,
        "noise": noise,
        "train": [],
        "compound": json.loads((p.parent / "206_joint/data.json").read_text())["joint"]["test"][:8],
    }

    def row(i, split):
        n = 1024 * (1 + i % 2)
        key = rng.choice(names)
        stem = "The special magic number for " + key + " is"
        q = enc("What is the special magic number for " + key + "?\n" + stem)
        pre = enc("\n" + stem + " ")
        pos = rng.randrange(n // 512) * 512 + rng.randrange(8, 480)
        typ = "noise" if (i // 2) % 2 else "essay"
        lo, hi = {"train": (0, 70), "dev": (70, 85), "confirm": (85, 100)}[split]
        start = (
            rng.randrange(len(essay) * lo // 100, len(essay) * hi // 100 - n)
            if typ == "essay"
            else rng.randrange(24)
        )
        while True:
            v = str(rng.randrange(1000000, 10000000))
            if v[-1] != "0" and v != v[::-1] and {v, v[::-1]}.isdisjoint(pool):
                break
        pool.update([v, v[::-1]])
        return {
            "q": q,
            "pre": pre,
            "end": enc(".\n"),
            "pos": pos,
            "n": n,
            "typ": typ,
            "start": start,
            "v": enc(v),
            "key": key,
        }

    for i in range(1296):
        b = row(i, "train")
        b["A"] = 7
        b["B"] = (
            2
            if i < 216
            else (2 if rng.random() < 0.125 else 4)
            if i < 504
            else (rng.choice([2, 4]) if rng.random() < 0.125 else 7)
        )
        b["C"] = 7 if rng.random() < 0.5 else rng.randrange(2, 7)
        ds["train"].append(b)
    for split in ["dev", "confirm"]:
        ds[split] = []
        for i in range(32):
            b = row(i, split)
            ds[split].extend([b, dict(b, v=b["v"][::-1])])
    assert len({len(b["q"]) for b in ds["train"]}) == 1
    (p / "data.json").write_text(json.dumps(ds))
