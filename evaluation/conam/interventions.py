"""Designated-query ablations and quantitative data behind the three intervention figures."""

import numpy as np
from tokenizers import Tokenizer

from evaluation.conam.archive import Archive
from evaluation.conam.metrics import (
    EOS,
    decode,
    interval,
    layout_groups,
    percent,
    require,
    story_hit,
    stratified,
    tenth,
)

ABLATIONS = (
    "CoNAM (full model)",
    "No reference subtraction",
    "No RMSNorm on reads",
    "No memory KV slots",
    "No direct decoder scores",
    "Add LM logits at token 1",
    "No LM logits after token 1",
)
CHECKPOINTS = {"R": "Ruler", "B": "Babilong"}


def ablations(archive: Archive, tok: Tokenizer) -> dict:
    panels = archive.load("256_conam/panels.json")
    previous = archive.load("235_ablation/panels.json")
    table = {label: [] for label in ABLATIONS}
    for bench, name in CHECKPOINTS.items():
        raw = archive.load(f"235_ablation/{name}Component.json")["out"]
        reads = archive.load(f"256_conam/{name}ReadoutAddress.json")["out"]
        starts = archive.load(f"259_first_token/{name}FirstToken.json")["out"]
        scores = {label: [] for label in ABLATIONS}
        first = {label: 0 for label in ABLATIONS}
        for case, old, base, read, start in zip(
            panels[bench], previous[bench + "component"], raw, reads, starts, strict=True
        ):
            # Studies 256 and 259 also ask for other keys. Table 2 asks only question zero.
            row = case["rows"][0]
            require(case["ctx"] == old["ctx"] and row == old["rows"][0], "Ablation passage mismatch")
            require(base["native"] == read["delta-0.15"][0]["ids"] == start[0]["native"], "Control mismatch")
            variants = (
                base["native"],
                read["updated-0.15"][0]["ids"],
                read["raw-0.15"][0]["ids"],
                base["no_slots"],
                base["qwen_scores"],
                start[0]["combined"],
                base["vocab_scores"],
            )
            gold = decode(tok, row["y"])
            for label, pred in zip(ABLATIONS, variants, strict=True):
                first[label] += int(pred[0] == row["y"][0])
                response = decode(tok, pred)
                hit = (
                    response == gold
                    if bench == "R"
                    else story_hit(case["tag"][:3], decode(tok, row["q"]), gold, response)
                )
                scores[label].append(hit)
        for label, hits in scores.items():
            if bench == "R":
                table[label].append(f"{first[label]}/{len(hits)}")
            table[label].append(f"{sum(hits)}/{len(hits)}")
    return table


def switched(left: dict, right: dict, group: str) -> bool:
    """A bidirectional match is to the donor's native output, even if the donor erred."""
    return left[group] == right["native"] and right[group] == left["native"]


def transplant(archive: Archive, tok: Tokenizer) -> dict:
    cases = archive.load("236_reliance/cases.json")
    result = {}
    for bench, name in CHECKPOINTS.items():
        pairs = archive.load(f"236_reliance/{name}Layers.json")["out"]
        eligible = []
        for cases_pair, (a, b) in zip(cases[bench + "pair"], pairs, strict=True):
            q1, q2 = [c["rows"][0]["q"] for c in cases_pair]
            require(q1 == q2, "Different questions in a transplant pair")
            if a["native"] != b["native"]:
                eligible.append((a, b))
        result[name] = [
            f"{sum(switched(a, b, 'swap' + str(i)) for a, b in eligible)}/{len(eligible)}"
            for i in range(1, 5)
        ]
        if bench == "B":
            i = next(i for i, p in enumerate(cases["Bpair"]) if p[0]["tag"].startswith("qa1-2k"))
            result["Sandra"] = [decode(tok, x[k]) for k in ("native", "swap4") for x in pairs[i]]
    return result


def addressing(archive: Archive) -> dict:
    """Score the whole sequence including its terminal token, keeping layouts paired."""

    def study(file):
        return archive.load(f"255_address/{file}.json")

    stream = study("stream")
    matrices = {}
    for width, name in zip(
        ("12", "32", "64", "12+64"), ("B1-native12", "B2-wide32", "B3-wide64", "B4-dual12-64"), strict=True
    ):
        arm = study(name)
        require(len(arm["logs"]) == 864, "Mismatched continuation lengths")
        for gap in ("8", "16", "22", "34", "52"):
            gold = [row["y"] for case in stream["final"][gap] for row in case["rows"]]
            pairs = arm["out"][gap]
            require([p[0] for p in pairs] == gold, f"Gap {gap} targets changed")
            matrices["a", width, gap] = np.array([g == p for g, p, *_ in pairs], dtype=int).reshape(24, 4)

    restricted = study("C1-reverse-expansion")["out"]
    for gap in ("16", "34"):
        for side in ("wide", "write12", "read12", "both12"):
            matrices["b", side, gap] = np.array(
                [
                    [r["y"] == p for r, p in zip(case[gap]["rows"], out[gap][side], strict=True)]
                    for case, out in zip(stream["C"], restricted, strict=True)
                ],
                dtype=int,
            )

    cases, outputs = study("crowd"), study("C2-competing-facts")["out"]
    for count in ("1", "4", "8"):
        for case in cases:
            require(case[count]["rows"][0] == case["1"]["rows"][0], "Crowd target changed")
        for arm, width in (("control", "12"), ("wide", "12+64")):
            matrices["c", width, count] = np.array(
                [
                    [case[count]["rows"][0]["y"] == out[count][arm][0]]
                    for case, out in zip(cases, outputs, strict=True)
                ],
                dtype=int,
            )

    def ci(matrix):
        means = matrix.mean(axis=1)
        samples = np.random.default_rng(255).choice(means, (20000, len(means)))
        return [round(x, 4) for x in interval(samples.mean(axis=1))]

    points = {}
    for key, matrix in matrices.items():
        require(
            matrix.shape == {"a": (24, 4), "b": (12, 4), "c": (12, 1)}[key[0]], f"Unexpected shape for {key}"
        )
        points["/".join(key)] = [
            int(matrix.sum()),
            matrix.size,
            round(float(100 * matrix.mean()), 4),
            *ci(matrix),
        ]
    delta = matrices["c", "12+64", "8"] - matrices["c", "12", "8"]
    return {
        "points": points,
        "eight_fact_gain_pp": [percent(int(delta.sum()), delta.size), *[tenth(x) for x in ci(delta)]],
    }


def strengths(archive: Archive, tok: Tokenizer) -> dict:
    """Recount the paired wording intervention and recover the exact first-token heatmaps."""
    cases = archive.load("253_write_controls/cases.json")["B0"]
    record = archive.load("253_write_controls/B0-0.json")
    trace = archive.load("trace.json")
    source = "252_write_profile/profile.json"
    calibration = archive.load(source)
    case = cases[trace["layout"]]
    for variant in case["variants"]:
        require(variant["sp"][trace["query_index"]] == trace["span"], "Trace span changed")
    require(
        trace["profile_hash"] == record["c"]["profile"] == archive.digests[source],
        "Calibration source mismatch",
    )
    eta = trace["eta"]
    profile = np.array(calibration["strength"])[:, 0, :, : trace["span"][1], 0]
    require(np.allclose(eta["profile"], profile), "Trace does not match the calibration strengths")
    predicted = np.array(eta["native"])
    rescaled = predicted * (profile.sum() / predicted.sum())
    require(np.allclose(eta["mass"], rescaled), "Total-only intervention changed the allocation")
    require(
        trace["checkpoint_hashes"] == record["hashes"]
        and trace["panel_hash"] == record["c"]["cases"] == archive.digests["253_write_controls/cases.json"],
        "Trace provenance mismatch",
    )

    def answers(i, arm):
        item = record["items"][str(i)]
        return item["original"] if arm == "original" else item["1"]["answers"][arm]

    hits = {}
    for arm in ("original", "native", "mass", "layer", "head", "first", "down", "profile"):
        hits[arm] = np.array(
            [
                [
                    p[-1] in EOS and p[:-1] == row["y"][:-1]
                    for p, row in zip(answers(i, arm), case["rows"], strict=True)
                ]
                for i, case in enumerate(cases)
            ],
            dtype=int,
        )
        require(hits[arm].shape == (32, 4), "Expected four questions per rewrite")
    delta = hits["profile"] - hits["mass"]
    bounds = stratified(delta.mean(axis=1), layout_groups(cases), 253, 20000)

    heatmaps, predictions, totals = {}, {}, {}
    for arm, values in eta.items():
        tokens = answers(trace["layout"], arm)[trace["query_index"]]
        require(tokens == trace["predictions"][arm], f"Heatmap prediction mismatch for {arm}")
        predictions[arm] = decode(tok, tokens)
        weights = np.array(values)
        require(weights.shape == (28, 4, 3), "Expected layers by heads by value tokens")
        heatmaps[arm] = weights[14:21, :, 0].tolist()
        totals[arm] = tenth(weights.sum())
    return {
        "eta": heatmaps,
        "totals_eta": totals,
        "predictions": predictions,
        "correct": {k: int(v.sum()) for k, v in hits.items()},
        "percent": {k: percent(int(v.sum()), v.size) for k, v in hits.items()},
        "effect": {
            "pp": percent(int(delta.sum()), delta.size),
            "CI_95": [tenth(x) for x in bounds],
            "gained": int((delta > 0).sum()),
            "lost": int((delta < 0).sum()),
        },
    }
