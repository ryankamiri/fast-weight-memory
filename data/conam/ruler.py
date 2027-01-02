# Adapted from NVIDIA RULER's synthetic NIAH recipe and prompts.
# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
# Apache-2.0. See evaluation/shared/vendor/ruler/LICENSE.
"""Seeded word-valued RULER candidate generation for CoNAM's four original pools."""

import json
import random
import re
from bisect import bisect_right

from data.conam.sources import Replay, manifest

INTRO = "A special magic word is hidden within the following text. Make sure to memorize it. I will quiz you about the word afterwards.\n"
QUESTION = "\nWhat is the special magic word for {0} mentioned in the provided text? The special magic word for {0} mentioned in the provided text is"
NOISE = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."
DEPTHS = [round(i * 100 / 39) for i in range(40)]


def phrases(assets):
    # Same lexicographic order as sorting the entire Cartesian product.
    # Hyphenated adjectives like "blue-eyed" interleave with "blue".
    def load(tag):
        return sorted({w.rstrip() for w in (assets / f"{tag}list.txt").read_text().splitlines()})

    adjs, nouns = load("adjective"), load("noun")
    groups = {}
    for adj in adjs:
        groups.setdefault(adj.split("-")[0], []).append(adj)
    boundaries = [0]
    blocks = []
    for group in sorted(groups):
        prefixes = groups[group]
        block = (
            prefixes[0] if len(prefixes) == 1 else sorted({a + "-" + n for a in prefixes for n in nouns})
        )
        blocks.append(block)
        boundaries.append(boundaries[-1] + (len(nouns) if isinstance(block, str) else len(block)))

    def sample(rng):
        index = rng.randrange(boundaries[-1])
        group = bisect_right(boundaries, index) - 1
        block = blocks[group]
        offset = index - boundaries[group]
        return block + "-" + nouns[offset] if isinstance(block, str) else block[offset]

    return sample


class Needles:
    def __init__(self, replay):
        self.sample = phrases(replay.assets)
        self.words = re.sub(r"\s+", " ", replay.essay).split(" ")
        self.tokenizer = replay.tokenizer
        self.spans = manifest("ruler_sentences.json")
        self.segments = {}

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def sentences(self, size):
        # Punkt boundaries for the longest prefix visited by the seeded length
        # probes. All shorter prefixes share these offsets, including partial
        # final sentences. No essays or generated passages are embedded.
        if size not in self.segments:
            text = " ".join(self.words[:size]).strip()
            if len(text) > self.spans[-1][1]:
                raise ValueError("Essay prefix exceeds the frozen NIAH sentence offsets")
            self.segments[size] = [text[a:b] for a, b in self.spans if a < len(text)]
        return self.segments[size]

    def generate(self, task, seed, maximum, count):
        rng = random.Random(seed)
        essay = task in ("single_2", "multikey_1")
        step = 500 if essay else (5 if maximum < 4096 else 25)

        def fact(key, value):
            return f"One of the special magic words for {key} is: {value}."

        def draw(size):
            pairs = [(self.sample(rng), self.sample(rng)) for _ in range(4 if task == "multikey_1" else 1)]
            facts = [fact(*pair) for pair in pairs]
            random.Random(seed).shuffle(facts)
            if essay:
                sentences = self.sentences(size)
                cuts = sorted(int(len(sentences) * (p / 100)) for p in rng.sample(DEPTHS, len(facts)))
                parts = []
                start = 0
                for stop, needle in zip(cuts, facts, strict=True):
                    parts.extend((" ".join(sentences[start:stop]), needle))
                    start = stop
                parts.append(" ".join(sentences[start:]))
                context = " ".join(parts)
            else:
                lines = (
                    [NOISE] * size
                    if task == "single_1"
                    else [fact(self.sample(rng), self.sample(rng)) for _ in range(size)]
                )
                lines.insert(rng.randrange(size), facts[0])
                context = "\n".join(lines)
            key, value = rng.choice(pairs)
            prompt = INTRO + context + QUESTION.format(key)
            return prompt, value, len(self.encode(prompt))

        # Probes and overlength retries consume draws from the same RNG as
        # accepted examples. Even a fixed final length would change the split.
        tokens_per_unit = draw(step)[2] / step
        low, high = step, max(int(maximum / tokens_per_unit * 3), step * 2)
        best = step
        while low <= high:
            mid = (low + high) // 2
            if draw(mid)[2] + 128 <= maximum:
                best = mid
                low = mid + 1
            else:
                high = mid - 1
        for index in range(count):
            for size in range(best, 0, -step):
                prompt, gold, length = draw(size)
                if length + 128 <= maximum:
                    yield {"input": prompt, "outputs": [gold]}
                    break
            else:
                raise ValueError(f"No fitting candidate for {task} seed {seed} index {index}")


# Directory, split, nominal lengths (Ki tokens), seed prefix, rows per task, task count.
POOLS = (
    ("216_diversity", "worddev", (1, 2), 2165500, 32, 4),
    ("217_nouns", "worddev", (1, 2), 2175500, 96, 3),
    ("223_confirmation", "sealed", (1, 2, 4), 2235500, 160, 3),
    ("224_frozen", "sealed", (4, 8, 16), 2246600, 100, 3),
)
TASKS = ("single_1", "single_2", "multikey_1", "multikey_2")


def candidates(row, index, seed, encode):
    text = row["input"] + row.get("answer_prefix", "")
    split = text.rindex("What is the special magic word")
    ctx, q = encode(text[:split]), encode(text[split:])
    value = row["outputs"][0]
    if ctx + q != encode(text) or value not in text:
        raise ValueError(f"Invalid RULER example at seed {seed}, index {index}")
    end = text.index(value) + len(value)
    gap = len(ctx) + len(q) - len(encode(text[:end]))
    return {"ix": index, "ctx": ctx, "q": q, "gold": value, "gap": gap, "seed": seed}


def inputs(replay: Replay) -> None:
    generator = Needles(replay)
    for study, split, lengths, base, count, tasks in POOLS:
        panels = {}
        for length in lengths:
            for n, task in enumerate(TASKS[:tasks]):
                name = f"niah_{task}-{length}k"
                seed = base + length * 100 + n
                rows = generator.generate(task, seed, length * 1024, count)
                panels[name] = [candidates(row, i, seed, generator.encode) for i, row in enumerate(rows)]
        (replay.study(study) / f"{split}.json").write_text(json.dumps(panels))
