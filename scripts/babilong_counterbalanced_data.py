"""Fresh counterbalanced person-location histories; not official benchmark examples."""

import copy
import hashlib
import itertools
import json
import random
import re
from pathlib import Path

from evaluation.storage import atomic_json, file_sha256
from scripts.babilong_adaptation_dataset import render_row
from scripts.babilong_short_curriculum_data import (
    MOTION,
    latest_locations,
    shorten_context,
)
from scripts.external_retrieval_panel_data import MODEL_REVISION

LOCATIONS = ("bathroom", "bedroom", "garden", "hallway", "kitchen", "office")
PEOPLE = ("Mary", "John", "Sandra", "Daniel", "Julie", "Bill")
VERBS = ("went", "journeyed", "travelled", "moved")
COUNTS = {"train": 72, "val": 32, "test": 128, "expansion": 288}


def location_pairs(count, rng):
    # Five rounds of three disjoint pairs cover all fifteen pairs. Every complete
    # round adds one exposure of each location, including truncated datasets.
    rotation = list(LOCATIONS)
    rounds = []
    for _ in range(5):
        rounds.append([(rotation[i], rotation[5 - i]) for i in range(3)])
        rotation = [rotation[0], rotation[-1], *rotation[1:-1]]
    pairs = []
    while len(pairs) < count:
        order = rng.sample(rounds, len(rounds))
        for group in order:
            pairs.extend(rng.sample(group, len(group)))
    pairs = pairs[:count]
    rng.shuffle(pairs)
    return pairs


def build(tokenizer, filler_pools, output, seed=20261202, counts=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Refusing to overwrite frozen counterbalanced data")
    counts = dict(COUNTS if counts is None else counts)
    if not {"train", "val", "test"} <= set(counts) or set(counts) - set(COUNTS):
        raise ValueError("Train/val/test and optional expansion counts required")
    if any(n <= 0 or n % 4 for n in counts.values()):
        raise ValueError(
            "Counts must be positive multiples of four for complete families"
        )
    if set(filler_pools) != set(counts):
        raise ValueError("Explicit split-specific filler pools required")
    filler_sets = {}
    forbidden = set(x.lower() for x in PEOPLE + LOCATIONS)
    for split, texts in filler_pools.items():
        if len(texts) < 2 or len(set(texts)) != len(texts):
            raise ValueError("Each split needs at least two distinct filler sources")
        for text in texts:
            if len(text.split()) < 100 or forbidden & set(
                re.findall(r"\b\w+\b", text.lower())
            ):
                raise ValueError(
                    "Filler must be long neutral text without task entities"
                )
        filler_sets[split] = {hashlib.sha256(t.encode()).hexdigest() for t in texts}
    if any(
        filler_sets[a] & filler_sets[b] for a, b in itertools.combinations(counts, 2)
    ):
        raise ValueError("Filler sources overlap splits")
    splits, coverage, seen_histories = {}, {}, set()
    for split_index, (split, count) in enumerate(counts.items()):
        rng = random.Random(seed + split_index)
        records = []
        for family, pair in enumerate(location_pairs(count // 4, rng)):
            names = rng.sample(PEOPLE, 3)
            queried = names[:2]
            event_rounds = rng.choice((2, 3, 4)) if split == "expansion" else 2
            moves = []
            for turn in range(event_rounds):
                order = rng.sample(names, 3)
                for person in order:
                    slot = queried.index(person) if person in queried else None
                    location = (
                        ("{target" + str(slot) + "}")
                        if turn == event_rounds - 1 and slot is not None
                        else rng.choice(LOCATIONS)
                    )
                    moves.append((person, location, rng.choice(VERBS)))
            history = " ".join(f"{n} {verb} to the {loc}." for n, loc, verb in moves)
            filler_index = family % len(filler_pools[split])
            filler = filler_pools[split][filler_index]
            question = f"Where is {queried[0]}?"
            first_context, check = shorten_context(
                history.format(target0=pair[0], target1=pair[1]) + "\n" + filler,
                question,
                tokenizer,
                minimum=384,
                maximum=470,
                minimum_gap=144,
            )
            facts = " ".join(m[0] for m in MOTION.finditer(first_context))
            neutral_tail = first_context[len(facts) :]
            prefix = (
                (" ".join(filler.split()[: rng.choice((0, 8, 16))]) + "\n")
                if split == "expansion"
                else ""
            )
            signature = hashlib.sha256(history.encode()).hexdigest()
            if signature in seen_histories:
                raise ValueError("A history family repeats across generated splits")
            seen_histories.add(signature)
            group = f"qa1-generated-{split}-family{family:03d}"
            family_rows = []
            for assignment in range(2):
                locations = pair if assignment == 0 else pair[::-1]
                context = (
                    prefix
                    + history.format(target0=locations[0], target1=locations[1])
                    + neutral_tail
                )
                for query_index, person in enumerate(queried):
                    answer = locations[query_index]
                    raw = {
                        "input": context,
                        "question": f"Where is {person}?",
                        "target": answer,
                    }
                    row = render_row(
                        raw,
                        split_index * 10000 + family * 4 + assignment * 2 + query_index,
                        split,
                        tokenizer,
                    )
                    row.update(
                        example_id=f"{group}-assignment{assignment}-query{query_index}",
                        group_id=group,
                    )
                    key = f"{group}:{person}"
                    row["metadata"].update(
                        family_id=group,
                        query_key=key,
                        bindings={
                            f"{group}:{name}": value
                            for name, value in zip(queried, locations)
                        },
                        history_sha256=signature,
                        counterbalanced_pair=list(pair),
                        assignment=assignment,
                        query_index=query_index,
                        all_motion_sentences=3 * event_rounds,
                        filler_source_sha256=hashlib.sha256(
                            filler.encode()
                        ).hexdigest(),
                        filler_index=filler_index,
                        source_kind="fresh generated qa1-style history; not official BABILong example",
                    )
                    encoded = tokenizer(
                        row["prompt"],
                        add_special_tokens=False,
                        return_offsets_mapping=True,
                    )
                    context_start = row["prompt"].index(context.strip())
                    last_event = list(MOTION.finditer(context))[-1]
                    event_end = (
                        context_start
                        + last_event.end()
                        - (len(context) - len(context.lstrip()))
                    )
                    end_token = max(
                        i + 1
                        for i, (a, b) in enumerate(encoded["offset_mapping"])
                        if b > 0 and a < event_end
                    )
                    row["metadata"]["last_fact_to_prompt_tokens"] = (
                        len(row["prompt_input_ids"]) - end_token
                    )
                    if (
                        latest_locations(context)[person] != answer
                        or len(list(MOTION.finditer(context))) != 3 * event_rounds
                    ):
                        raise ValueError("History oracle or motion count invalid")
                    if (
                        not 384 <= len(row["prompt_input_ids"]) <= 510
                        or len(row["input_ids"]) > 512
                    ):
                        raise ValueError("Generated prompt/input outside budget")
                    if (
                        row["metadata"]["verified_gap_tokens"] <= 128
                        or row["metadata"]["last_fact_to_prompt_tokens"] <= 128
                    ):
                        raise ValueError("A motion fact remains attention-visible")
                    family_rows.append(row)
            for query_index in range(2):
                left, right = family_rows[query_index], family_rows[query_index + 2]
                if (
                    left["question"] != right["question"]
                    or left["answer"] == right["answer"]
                ):
                    raise ValueError("Assignment contrast does not change gold")
            for assignment in range(2):
                left, right = family_rows[2 * assignment : 2 * assignment + 2]
                if left["input"] != right["input"] or left["answer"] == right["answer"]:
                    raise ValueError(
                        "Query contrast must hold history fixed and change gold"
                    )
            records.extend(family_rows)
        splits[split] = records
        label_counts = {
            loc: sum(r["answer"] == loc for r in records) for loc in LOCATIONS
        }
        if max(label_counts.values()) - min(label_counts.values()) > 2:
            raise ValueError("Location answers not near-balanced")
        coverage[split] = {
            "rows": len(records),
            "families": len(records) // 4,
            "label_counts": label_counts,
            "prompt_min": min(len(r["prompt_input_ids"]) for r in records),
            "prompt_max": max(len(r["prompt_input_ids"]) for r in records),
            "minimum_support_gap": min(
                r["metadata"]["verified_gap_tokens"] for r in records
            ),
        }
    output.mkdir(parents=True)
    manifest = {
        "generator_version": "binding-learnability-v1",
        "design_version": "babilong-counterbalanced-v1",
        "generator_sha256": file_sha256(Path(__file__)),
        "tokenizer_revision": MODEL_REVISION,
        "tokenizer_backend": json.loads(tokenizer.backend_tokenizer.to_str()),
        "special_tokens": tokenizer.special_tokens_map,
        "config": {"kv_window": 128},
        "files": {},
        "design": {
            "seed": seed,
            "updates": 128,
            "batch_size": 4,
            "presentations": 512,
            "epochs": 512 / counts["train"],
            "batch_policy": "Fixed order; each B4 is two query targets times two swapped assignments",
            "balance": "Exact six-location balance for family counts divisible by three; otherwise counts differ by at most two",
            "test_policy": "Generate and validate construction only; exclude test from cohorts and trainer split_files; no model selection",
            "protocol": "Official qa1 completion template plus Answer: cue; synthetic task-family adaptation, not official benchmark",
            "length": "384-510 prompt tokens, at most512 including answer/EOS; all motion facts outsideKV128",
        },
    }
    for split, rows in splits.items():
        path = output / f"{split}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        manifest["files"][split] = {"rows": len(rows), "sha256": file_sha256(path)}
    for name, content in [
        ("cohorts", {"dev": copy.deepcopy(splits["val"])}),
        ("coverage", coverage),
        ("filler_sources", filler_pools),
    ]:
        path = output / f"{name}.json"
        atomic_json(path, content)
        manifest["files"][name] = {"sha256": file_sha256(path)}
    atomic_json(output / "manifest.json", manifest)
    return manifest
