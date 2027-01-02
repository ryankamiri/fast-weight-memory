"""RULER binding, length curriculum and evaluation panels (studies 218–224)."""

import collections
import itertools
import json
import random
import re
import zipfile

from data.conam.sources import Replay


class Panels:
    def __init__(self, replay: Replay):
        self.replay = replay
        self.root = replay.root

    def enc(self, s):
        return self.replay.tokenizer.encode(s, add_special_tokens=False).ids

    def text(self, tokens):
        return self.replay.tokenizer.decode(tokens).strip()

    def load(self, file):
        return json.loads(file.read_bytes())

    def question(self, k):
        return self.enc(
            "What is the special magic word for "
            + k
            + " mentioned in the provided text? The special magic word for "
            + k
            + " mentioned in the provided text is"
        )

    def split(self, w):
        return w.split("-", 1)

    def label(self, k, v):
        return {"q": self.question(k), "y": self.enc(" " + v) + [151645]}

    def facts(self, ids):
        return re.findall(r"words for (\S+) is: (\S+?)\.", self.text(ids))

    def prior_objects(self, through=220):
        seen = set()

        def scan(b):
            if isinstance(b, list):
                if b and isinstance(b[0], int):
                    return
                for x in b:
                    scan(x)
            if isinstance(b, dict):
                if "y" in b:
                    seen.add(self.text(b["y"][:-1]))
                if "parts" in b:
                    for part in b["parts"]:
                        for k, v in self.facts(part):
                            seen.update([k, v])
                if "ctx" in b and "rows" in b:
                    for k, v in self.facts(b["ctx"]):
                        seen.update([k, v])
                for x in b.values():
                    scan(x)

        for name in [
            "211_words/words",
            "212_replay/replay",
            "213_specialists/stream",
            "214_binding/stream",
            "215_familiarity/stream",
            "216_diversity/stream",
            "217_nouns/stream",
        ]:
            scan(self.load(self.root / (name + ".json")))
        if through >= 218:
            scan(self.load(self.root / "218_binding/stream.json"))
        if through >= 220:
            scan(self.load(self.root / "220_stress/stream.json"))
        return seen

    def buckets(self, ws, prefix):
        tab = collections.defaultdict(list)
        for w in sorted(ws):
            tab[len(self.enc(prefix + w))].append(w)
        return tab

    def contrast(self, words):
        result = []
        for i, w in enumerate(words):
            a, _noun = self.split(w)
            y = self.enc(" " + w)
            peers = []
            for j, v in enumerate(words):
                if i == j:
                    continue
                alt = self.enc(" " + a + "-" + self.split(v)[1])
                pos = next((l for l, (x, z) in enumerate(zip(y, alt)) if x != z), None)
                if pos is not None:
                    assert pos >= len(self.enc(" " + a)) and y[pos] != alt[pos]
                    peers.append([pos, alt[pos]])
            result.append(peers)
        return result

    def layout_inputs(self, stage):
        seen = self.prior_objects(217 if stage == 218 else 218 if stage == 220 else 220)
        if stage == 222:
            seen.update(self.load(self.root / "223_confirmation/reserved-edits.json"))
        last = self.load(self.root / "217_nouns" / "stream.json")
        ds = {
            "train": [],
            "probe": last["probe"],
            "final": last["final"],
            "diag": {"all": last["diag"]["all"]},
        }
        a216 = self.load(self.root / "216_diversity/stream.json")
        pool = [self.text(r["y"][:-1]) for b in a216["train"] for r in b["options"]["B"]["rows"]]
        ww = random.Random(211)

        def lex(tag):
            vals = sorted(
                {
                    w.strip()
                    for w in (self.replay.assets / (tag + "list.txt")).read_text().splitlines()
                    if w.strip().isalpha()
                }
            )
            ww.shuffle(vals)
            return vals

        aa, nn = lex("adjective"), lex("noun")
        held = set(aa[:220] + nn[:360])
        ad = [w for w in aa if w not in held]
        nouns = [w for w in nn if w not in held]
        known = sorted({self.split(w)[0] for w in pool})
        prefixes = self.buckets(set(known + ad), " ")
        alllex = zipfile.ZipFile(self.replay.wordnet)
        words = {
            r.split()[0]
            for r in alllex.read("wordnet/index.noun").decode().splitlines()
            if r and r[0] != " "
        }
        extra = self.buckets(
            {w for w in words if w.isalpha() and w.isascii() and 3 <= len(w) <= 12} - set(nn + aa), "-"
        )
        intro = self.enc(
            "A special magic word is hidden within the following text. Make sure to memorize it. I will quiz you about the word afterwards.\n"
        )
        essay = self.enc(self.replay.essay[:650000])
        return seen, ds, aa, nn, ad, nouns, pool, known, prefixes, extra, intro, essay

    def binding(self, stage: int):
        """Introduce confusable compounds, then vary the background in study 220."""

        if stage not in (218, 220):
            raise ValueError(stage)
        p = self.replay.study("218_binding" if stage == 218 else "220_stress")
        seen, ds, aa, nn, ad, nouns, pool, known, prefixes, extra, intro, essay = self.layout_inputs(stage)
        rng = random.Random(stage)
        if stage == 220:
            # No prompt overlap with earlier supervision and evaluation.
            repeated = self.enc(
                (
                    " The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."
                )
                * 160
            )
            ds["cross"] = {name: [] for name in ["essay-one", "essay-four", "noise-one", "noise-four"]}
            used = set()

            def keyval(lex1, lex2):
                while True:
                    val = rng.choice(lex1) + "-" + rng.choice(lex2)
                    if val not in seen and len(self.enc(" " + val)) <= 8:
                        seen.add(val)
                        used.add(val)
                        return val

            for i in range(48):
                n = 1024 * (1 + (i // 4) % 2)
                # 4 slots are intact within a 512-token write, and the last is followed by a full write.
                pos = [56, 182, 316, 455] if n == 1024 else [60, 560, 915, 1420]
                slot = i % 4
                keys = [keyval(ad, nouns) for _ in pos]
                # Half reserve both requested components from the 211–218 generators.
                vals = [
                    keyval(aa[:220], nn[:360]) if j == slot and (i // 8) % 2 else keyval(ad, nouns)
                    for j in range(4)
                ]
                z = rng.randrange(len(essay) * 88 // 100, len(essay) - n)
                off = rng.randrange(40)
                for bg, buf in [("essay", essay[z : z + n]), ("noise", repeated[off : off + n])]:
                    assert len(buf) == n
                    for kind in ("one", "four"):
                        ctx = intro + buf[len(intro) :]
                        for j in range(4):
                            if kind == "one" and j != slot:
                                continue
                            textids = (
                                self.enc(" One of the special magic words for " + keys[j] + " is:")
                                + self.enc(" " + vals[j])
                                + self.enc(". ")
                            )
                            loc = pos[j]
                            assert len(textids) <= 40 and loc // 512 == (loc + len(textids) - 1) // 512
                            ctx[loc : loc + len(textids)] = textids
                        assert len(ctx) == n and len(self.facts(ctx)) == (1 if kind == "one" else 4)
                        assert dict(self.facts(ctx))[keys[slot]] == vals[slot]
                        ds["cross"][bg + "-" + kind].append(
                            {
                                "ctx": ctx,
                                "rows": [self.label(keys[slot], vals[slot])],
                                "slot": slot,
                                "held": bool((i // 8) % 2),
                                "ix": i,
                            }
                        )
        for i in range(864 if stage == 218 else 648):
            n = 1024 * (1 + (i // 4 + i % 4) % 2)
            k = 1 if i % 4 == 3 else 4
            off = rng.randrange(len(essay) * 65 // 100 - n)
            ctx = intro + essay[off : off + n - len(intro)]
            while True:
                pos = sorted(rng.sample(range(len(intro), n - 40), k))
                if all(y - x >= 40 for x, y in itertools.pairwise(pos)):
                    break
            rng.shuffle(pos)
            keys = []
            while len(keys) < k:
                v = rng.choice(ad) + "-" + rng.choice(nouns)
                if v in seen:
                    continue
                if not keys:
                    L = len(self.question(v))
                    if L > 39:
                        continue
                elif len(self.question(v)) != L:
                    continue
                seen.add(v)
                keys.append(v)
            vals = []
            edit = []
            share = k == 4 and rng.random() < 0.5
            for j in range(k):
                while True:
                    noun = rng.choice(nouns)
                    pool = extra[len(self.enc("-" + noun))]
                    if pool and rng.random() < 0.65:
                        noun = rng.choice(pool)
                    adj = rng.choice(known if rng.random() < 0.65 else ad)
                    if share and j % 2:
                        orig = self.split(vals[-1])[0]
                        adj = rng.choice(prefixes[len(self.enc(" " + orig))])
                    else:
                        orig = adj
                    normal = adj + "-" + noun
                    hard = orig + "-" + noun
                    if normal in seen or hard in seen:
                        continue
                    if (
                        len(self.enc(" " + normal)) != len(self.enc(" " + hard))
                        or len(self.enc(" " + normal)) > 8
                    ):
                        continue
                    if any(a == adj or b == noun for a, b in map(self.split, vals)):
                        continue
                    break
                vals.append(normal)
                edit.append(hard)
                seen.update((normal, hard))

            def options(keys, values):
                parts = [
                    self.enc(" One of the special magic words for " + key + " is:")
                    + self.enc(" " + v)
                    + self.enc(". ")
                    for key, v in zip(keys, values, strict=True)
                ]
                assert all(len(part) <= 40 for part in parts)
                rows = [self.label(key, v) for key, v in zip(keys, values, strict=True)]
                return {"parts": parts, "rows": rows}

            b = {
                "ctx": ctx,
                "pos": pos,
                "options": {"all": options(keys, vals), "shared": options(keys, edit)},
                "negative": self.contrast(vals),
            }
            if stage == 220:
                b["noise"] = bool((i // 8 + i % 3) % 2 == 0)
                b["background"] = intro + repeated[i % 19 : i % 19 + n - len(intro)]
                assert len(b["background"]) == len(ctx)
                assert not used.intersection([*keys, *vals, *edit])
            ds["train"].append(b)
        (p / "stream.json").write_text(json.dumps(ds, separators=(",", ":")))

    def confirmation(self):
        """Select fresh compounds disjoint from earlier stages and hold out extra 4K cases."""
        p = self.replay.study("223_confirmation")
        seen = self.prior_objects()
        stop = 151645
        result = {"final": {}, "all": {}, "dev4": {}}
        protected = set()
        for name, bs in self.load(p / "sealed.json").items():
            n = int(name[-2])
            key = name.removeprefix("niah_")
            multi = "multikey" in name
            want = 48 if multi else 24
            limit = want + (want // 2 if n == 4 else 0)
            rows = []
            for b in bs:
                ct = b["ctx"]
                if len(ct) < 600 * n:
                    continue
                pairs = self.facts(ct)
                flat = [w for pair in pairs for w in pair]
                k = self.text(b["q"]).split(" for ")[1].split(" mentioned")[0]
                if len(pairs) != (4 if multi else 1) or dict(pairs).get(k) != b["gold"]:
                    continue
                if len(flat) != len(set(flat)) or set(flat) & seen:
                    continue
                if any(len(self.label(a, v)["y"]) > 9 for a, v in pairs):
                    continue
                assert self.question(k) == b["q"] and k in dict(pairs)
                assert all(self.label(a, v)["y"][-1] == stop for a, v in pairs)
                entry = {
                    "ctx": ct,
                    "rows": [self.label(k, b["gold"])],
                    "seed": b["seed"],
                    "ix": b["ix"],
                    "gap": b["gap"] - len(b["q"]),
                }
                assert entry["gap"] >= 0
                rows.append(entry)
                seen.update(flat)
                protected.update(flat)
                if len(rows) == limit:
                    break
            assert len(rows) == limit
            result["final"][key] = rows[:want]
            if n == 4:
                result["dev4"][key] = rows[want:]
            if multi:
                groups = []
                for b in rows[:want]:
                    k = self.text(b["rows"][0]["q"]).split(" for ")[1].split(" mentioned")[0]
                    pairs = self.facts(b["ctx"])
                    rows2 = b["rows"] + [self.label(a, v) for a, v in pairs if a != k]
                    assert len(rows2) == 4
                    groups.append(dict(b, rows=rows2))
                result["all"][key] = groups
        for k, v in result.items():
            path = p / (k + ".json")
            path.write_text(json.dumps(v, separators=(",", ":")))
        (p / "reserved.json").write_text(json.dumps(sorted(protected)))

    def edits(self):
        """Reserve the replacement values before sampling longer training layouts."""
        p = self.replay.study("223_confirmation")
        seen = self.prior_objects()
        reserve = set(self.load(p / "reserved.json"))
        seen.update(reserve)
        pool = sorted(
            {
                w.strip()
                for w in (self.replay.assets / "nounlist.txt").read_text().splitlines()
                if w.strip().isalpha()
            }
        )
        rng = random.Random(223)
        ds = {
            "final": self.load(p / "final.json"),
            "all": self.load(p / "all.json"),
            "dev4": self.load(p / "dev4.json"),
            "diag": {"all": [], "target": [], "distractor": []},
        }

        def edited(b, key):
            old = self.replay.tokenizer.decode(b["ctx"])
            assert self.enc(old) == b["ctx"]
            rec = next(m for m in re.finditer(r"words for (\S+) is: (\S+?)\.", old) if m[1] == key)
            adj, noun = self.split(rec[2])
            lo, hi = rec.span(2)
            prior = len(self.enc(old[:lo]))
            for w in rng.sample(pool, len(pool)):
                val = adj + "-" + w
                if (
                    w.lower() in old.lower()
                    or val in seen
                    or len(self.enc("-" + w)) != len(self.enc("-" + noun))
                ):
                    continue
                ctx = self.enc(old[:lo] + val + old[hi:])
                n = len(b["ctx"])
                if len(ctx) != n or (prior // 512) != (prior + len(self.enc(" " + val)) - 1) // 512:
                    continue
                assert dict(self.facts(ctx)) == dict(dict(self.facts(b["ctx"])), **{key: val})
                seen.add(val)
                reserve.add(val)
                asked = self.text(b["rows"][0]["q"]).split(" for ")[1].split(" mentioned")[0]
                return dict(
                    b, ctx=ctx, rows=[self.label(asked, dict(self.facts(ctx))[asked])], changed=key, new=val
                )

        for group in ds["all"].values():
            count = 0
            for b in group:
                asked = self.text(b["rows"][0]["q"]).split(" for ")[1].split(" mentioned")[0]
                peer = [k for k, v in self.facts(b["ctx"]) if k != asked][count % 3]
                a = edited(b, asked)
                d = edited(b, peer)
                if not (a and d):
                    continue
                for key, item in [("all", dict(b, rows=b["rows"][:1])), ("target", a), ("distractor", d)]:
                    ds["diag"][key].append(item)
                count += 1
                if count == 16:
                    break
            assert count == 16
        f = p / "stream.json"
        f.write_text(json.dumps(ds, separators=(",", ":")))
        (p / "reserved-edits.json").write_text(json.dumps(sorted(reserve)))

    def layouts(self):
        """Vary passage length and answer endpoints."""
        p = self.replay.study("222_length")
        seen, ds, _aa, _nn, ad, nouns, pool, known, _prefixes, extra, intro, essay = self.layout_inputs(222)
        rng = random.Random(222)
        ds["final"].update(
            {"long-" + k: v for k, v in self.load(self.root / "223_confirmation/dev4.json").items()}
        )
        repeated = self.enc(
            (" The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again.")
            * 250
        )
        code = {tuple(self.enc("-" + w)): w for w in nouns}
        by_length = collections.defaultdict(list)
        for u, longer in code.items():
            for i in range(1, len(u)):
                if u[:i] in code and len(u) <= 5:
                    by_length[i, len(u)].append((code[u[:i]], longer))
        pool = [k for k, v in by_length.items() for _ in range(len(v)) if len(v) >= 12]

        def background(n, noise):
            if noise:
                i = rng.randrange(24)
                return repeated[i : i + n]
            i = rng.randrange(len(essay) * 65 // 100 - n)
            return essay[i : i + n]

        def bundle(key, v):
            part = (
                self.enc(" One of the special magic words for " + key + " is:")
                + self.enc(" " + v)
                + self.enc(". ")
            )
            assert len(part) <= 40
            return {"part": part, "row": self.label(key, v)}

        def keygen(L):
            while True:
                key = rng.choice(ad) + "-" + rng.choice(nouns)
                size = len(self.question(key))
                if size > 37 or (L and L != size) or key in seen:
                    continue
                seen.add(key)
                return key

        def valuepair(noun):
            while True:
                adj = rng.choice(known if rng.random() < 0.65 else ad)
                v = adj + "-" + noun
                if v in seen or len(self.enc(" " + v)) > 8:
                    continue
                a = extra[len(self.enc("-" + noun))]
                w = adj + "-" + rng.choice(a) if a and rng.random() < 0.65 else v
                if w in seen or len(self.enc(" " + v)) != len(self.enc(" " + w)):
                    continue
                seen.update([v, w])
                return v, w

        blocks = []
        for i in range(432):
            facts_n = 1 if i % 4 == 3 else 4
            n = 1024 * (1 + (i + i // 4) % 2)
            long = i % 3 == 0
            noise = (i // 8 + i % 4) % 4 == 0
            pad = rng.randrange(0, (4096 - n) // 512 + 1) * 512 if long else 0
            while True:
                pos = sorted(rng.sample(range(len(intro), n - 40), facts_n))
                if all(y - x >= 40 for x, y in itertools.pairwise(pos)):
                    break
            rng.shuffle(pos)

            group = []
            for _ in range(2):
                short = background(n - len(intro), noise)
                ctx = intro + short
                ext = (
                    intro + background(pad, noise) + short + background(4096 - n - pad, noise)
                    if long
                    else []
                )
                assert len(ctx) == n and (not long or len(ext) == 4096)
                group.append(
                    {
                        "ctx": ctx,
                        "ext": ext,
                        "pos": pos,
                        "pad": pad,
                        "noise": noise,
                        "idx": i,
                        "options": {},
                    }
                )
            if facts_n == 4:
                typ = rng.choice(pool)
                while True:
                    pairs = rng.sample(by_length[typ], 2)
                    if len(set(pairs[0] + pairs[1])) == 4:
                        break
                if rng.random() < 0.5:
                    pairs = [pair[::-1] for pair in pairs]
            else:
                pairs = [(), ()]
            L = None
            for g, pair in zip(group, pairs):
                normal = []
                broad = []
                for j in range(facts_n):
                    key = keygen(L)
                    L = len(self.question(key))
                    noun = pair[j] if j < len(pair) else rng.choice(nouns)
                    v, w = valuepair(noun)
                    normal.append(bundle(key, v))
                    broad.append(bundle(key, w))
                g["options"] = {"contrast": normal, "task": normal.copy(), "broad": broad}
            if facts_n == 4:
                for opt in ["task", "broad"]:
                    x, y = [g["options"][opt] for g in group]
                    x[1], y[1] = y[1], x[1]
            blocks.append(group)
        # Separate related passages in time, with exactly the same permutation in all conditions.
        ds["train"] = [g for side in [0, 1] for pair in blocks for g in [pair[side]]]
        (p / "layouts.json").write_text(json.dumps(ds, separators=(",", ":")))

    def extrapolation(self):
        """Construct length controls before reserving the remaining shared-adjective examples."""
        p = self.replay.study("221_extrapolation")
        seen = self.prior_objects() | set(self.load(self.root / "223_confirmation/reserved-edits.json"))
        for b in self.load(self.root / "222_length/layouts.json")["train"]:
            for items in b["options"].values():
                for r in items:
                    key = self.text(r["row"]["q"]).split(" for ")[1].split(" mentioned")[0]
                    seen.update([key, self.text(r["row"]["y"][:-1])])
        rng = random.Random(221)
        src = self.load(self.root / "223_confirmation/sealed.json")
        out = self.load(self.root / "223_confirmation/dev4.json")
        extra = set()
        for n in [1, 2, 4]:
            control = []
            treated = []
            for b in src[f"niah_multikey_1-{n}k"]:
                ctx = b["ctx"]
                original = self.replay.tokenizer.decode(ctx)
                if len(ctx) < n * 600 or self.enc(original) != ctx:
                    continue
                pairs = self.facts(ctx)
                words = [x for pair in pairs for x in pair]
                if len(set(words)) != 8 or seen.intersection(words) or len(pairs) != 4:
                    continue
                values = [v for k, v in pairs]
                if any(v.count("-") != 1 for v in values):
                    continue
                if any(len({v.split("-")[i] for v in values}) < 4 for i in [0, 1]):
                    continue
                target = self.text(b["q"]).split(" for ")[1].split(" mentioned")[0]
                v = b["gold"]
                if dict(pairs).get(target) != v or len(self.label(target, v)["y"]) > 9:
                    continue
                adj = v.split("-")[0]
                peers = [key for key, value in pairs if key != target]
                rng.shuffle(peers)
                for peer in peers:
                    old = dict(pairs)[peer]
                    new = adj + "-" + old.split("-")[1]
                    if (
                        new in seen
                        or len(self.label(peer, old)["y"]) > 9
                        or len(self.label(peer, new)["y"]) > 9
                    ):
                        continue
                    if original.count(old) != 1:
                        continue
                    changed = self.enc(original.replace(old, new))
                    if len(changed) != len(ctx):
                        continue
                    if dict(self.facts(changed)) != {**dict(pairs), peer: new}:
                        continue
                    diff = [i for i, (a, c) in enumerate(zip(ctx, changed)) if a != c]
                    pos = original.index(old)
                    if (
                        not diff
                        or min(diff) < len(self.enc(original[:pos])) - 1
                        or max(diff) >= len(self.enc(original[:pos] + old.split("-")[0]))
                    ):
                        continue
                    assert self.question(target) == b["q"]
                    for group, cval, tokens in [(control, old, ctx), (treated, new, changed)]:
                        group.append(
                            {
                                "ctx": tokens,
                                "rows": [self.label(target, v), self.label(peer, cval)],
                                "seed": b["seed"],
                                "ix": b["ix"],
                                "peer": peer,
                            }
                        )
                    seen.update(words + [new])
                    extra.update(words + [new])
                    break
                if len(control) == 24:
                    break
            assert len(control) >= 12 and len(control) == len(treated)
            out[f"distinct-{n}k"] = control
            out[f"shared-{n}k"] = treated
        f = p / "stream.json"
        f.write_text(json.dumps(out, separators=(",", ":")))
        (p / "reserved.json").write_text(json.dumps(sorted(extra)))

    def shared_adjectives(self):
        """Complete the RULER training stream with shared-adjective alternatives."""
        p = self.replay.study("222_length")
        ds = self.load(p / "layouts.json")
        rng = random.Random(22299)
        seen = (
            self.prior_objects()
            | set(self.load(self.root / "223_confirmation/reserved-edits.json"))
            | set(self.load(self.root / "221_extrapolation/reserved.json"))
        )

        def value(r):
            return self.text(r["row"]["y"][:-1])

        def key(r):
            return self.text(r["row"]["q"]).split(" for ")[1].split(" mentioned")[0]

        for b in ds["train"]:
            for records in b["options"].values():
                for r in records:
                    seen.update([value(r), key(r)])
        adj = sorted(
            {
                self.split(self.text(r["y"][:-1]))[0]
                for b in self.load(self.root / "216_diversity/stream.json")["train"]
                for r in b["options"]["B"]["rows"]
            }
        )

        def swap(r, vals):
            v = vals[value(r)]
            k = key(r)
            return {
                "part": self.enc(" One of the special magic words for " + k + " is:")
                + self.enc(" " + v)
                + self.enc(". "),
                "row": self.label(k, v),
            }

        indices = [i for i, b in enumerate(ds["train"][:432]) if len(b["pos"]) == 4]
        for i in rng.sample(indices, len(indices) // 2):
            layouts = [ds["train"][i], ds["train"][432 + i]]
            for idxs in [(0, 1), (2, 3)]:
                items = [recs[ix] for b in layouts for recs in b["options"].values() for ix in idxs]
                words = set(map(value, items))
                if len({self.split(v)[1] for v in words}) != len(words):
                    continue
                for a in rng.sample(adj, len(adj)):
                    vals = {v: a + "-" + self.split(v)[1] for v in words}
                    if set(vals.values()).intersection(seen):
                        continue
                    if any(len(self.enc(" " + w)) > 8 for w in vals.values()):
                        continue
                    if any(len(swap(r, vals)["part"]) > 40 for r in items):
                        continue
                    seen.update(vals.values())
                    for b in layouts:
                        for recs in b["options"].values():
                            for ix in idxs:
                                recs[ix] = swap(recs[ix], vals)
                    break
                else:
                    raise RuntimeError("no adjective")
        (p / "stream.json").write_text(json.dumps(ds, separators=(",", ":")))

    def long_panel(self):
        """Filter 4K–16K cases against both training and earlier evaluation vocabulary."""
        p = self.replay.study("224_frozen")
        d = p
        p = self.root / "223_confirmation"
        seen = (
            self.prior_objects()
            | set(self.load(p / "reserved-edits.json"))
            | set(self.load(self.root / "221_extrapolation/reserved.json"))
        )
        for b in self.load(self.root / "222_length/stream.json")["train"]:
            for opt in b["options"].values():
                for rec in opt:
                    for a, v in self.facts(rec["part"]):
                        seen.update([a, v])
        orig = set(seen)
        ds = {}
        for name, bs in self.load(d / "sealed.json").items():
            n = int(name.split("-")[-1][:-1])
            multi = "multikey" in name
            records = []
            for b in bs:
                ctx = b["ctx"]
                pairs = self.facts(ctx)
                k = self.text(b["q"]).split(" for ")[1].split(" mentioned")[0]
                ids = [w for pair in pairs for w in pair]
                if (
                    len(ctx) < 600 * n
                    or len(pairs) != (4 if multi else 1)
                    or dict(pairs).get(k) != b["gold"]
                ):
                    continue
                if len(set(ids)) != len(ids) or seen.intersection(ids):
                    continue
                rows = [self.label(k, b["gold"])] + [self.label(a, v) for a, v in pairs if a != k]
                if max(len(r["y"]) for r in rows) > 9:
                    continue
                assert rows[0]["q"] == b["q"]
                records.append(
                    {
                        "ctx": ctx,
                        "rows": rows,
                        "ix": b["ix"],
                        "seed": b["seed"],
                        "gap": b["gap"] - len(b["q"]),
                    }
                )
                seen.update(ids)
                if len(records) == (48 if multi else 24):
                    break
            assert len(records) == (48 if multi else 24)
            ds[name] = records
        pairs = []
        pool = sorted(
            w.strip()
            for w in (self.replay.assets / "nounlist.txt").read_text().splitlines()
            if w.strip().isalpha()
        )
        rng = random.Random(224)
        for b in ds["niah_multikey_1-4k"]:
            txt = self.replay.tokenizer.decode(b["ctx"])
            key = self.text(b["rows"][0]["q"]).split(" for ")[1].split(" mentioned")[0]
            old = self.text(b["rows"][0]["y"][:-1])
            adj, noun = self.split(old)
            if txt.count(old) != 1:
                continue
            for word in rng.sample(pool, len(pool)):
                new = adj + "-" + word
                if (
                    new in seen
                    or word.lower() in txt.lower()
                    or len(self.enc("-" + word)) != len(self.enc("-" + noun))
                ):
                    continue
                ctx = self.enc(txt.replace(old, new))
                if len(ctx) != len(b["ctx"]):
                    continue
                assert dict(self.facts(ctx)) == dict(dict(self.facts(b["ctx"])), **{key: new})
                rows = [self.label(key, new)] + b["rows"][1:]
                if len(rows[0]["y"]) != len(b["rows"][0]["y"]):
                    continue
                pairs.append([b, dict(b, ctx=ctx, rows=rows)])
                seen.add(new)
                break
            if len(pairs) == 32:
                break
        assert len(pairs) == 32
        (d / "reserved.json").write_text(json.dumps(sorted(seen - orig)))
        (d / "stream.json").write_text(json.dumps({"length": ds, "swap": pairs}, separators=(",", ":")))


def addresses(replay: Replay) -> None:
    # Reservations cross studies. Stage number alone does not give the build order.
    panels = Panels(replay)
    panels.binding(218)
    panels.binding(220)
    panels.confirmation()
    panels.edits()
    panels.layouts()
    panels.extrapolation()
    panels.shared_adjectives()
    panels.long_panel()
