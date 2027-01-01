"""Read saved TaaL predictions only. Run from any directory with Python 3.11+."""

import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


project = Path(__file__).resolve().parents[2]
evidence = project / "experiment_results/taal"


def read_rows(report, filename):
    source, = evidence.glob(f"{report}_*/{filename}")
    print(source.parent.name, filename, hashlib.sha256(source.read_bytes()).hexdigest())
    if source.suffix == ".json":
        return json.loads(source.read_text())
    return [json.loads(line) for line in source.read_text().splitlines()]


def first_word(text):
    match = re.search("[a-z]+", text.lower())
    return match.group() if match else ""


def audit_single():
    rows = read_rows(72, "prediction-ledger.jsonl")
    pairs = defaultdict(dict)
    families = defaultdict(set)
    for row in rows:
        assert row["condition"] not in pairs[row["example_id"]]
        pairs[row["example_id"]][row["condition"]] = row
        families[row["group_id"]].add(row["expected"])
        assert row["exact"] == (row["hypothesis"].strip() == row["expected"])
        assert row["donor_exact"] == (row["hypothesis"].strip() == row["donor_answer"])
    assert len(pairs) == 512 and len(families) == 128
    assert all(len(labels) == 4 for labels in families.values())
    by_family = defaultdict(Counter)
    cell = {}
    by_recipient = defaultdict(list)
    for group in pairs.values():
        assert set(group) == {"normal", "swapped", "query_off", "whole_off"}
        assert len({(r["expected"], r["donor_answer"], r["group_id"], r["stratum"]) for r in group.values()}) == 1
        own, swap = group["normal"], group["swapped"]
        family = own["group_id"]
        cell[family] = own["stratum"]
        donor = own["donor_answer"]
        assert donor in families[family] and own["expected"] != donor
        alternatives = families[family] - {donor, own["expected"]}
        if own["exact"]:
            by_recipient[(cell[family], own["expected"])].append((donor, swap["hypothesis"].strip()))
        by_family[family].update(
            total=1, correct=own["exact"], swapped_correct=swap["exact"],
            initial_donor=own["donor_exact"], donor=swap["donor_exact"],
            changed=own["generated_token_ids"] != swap["generated_token_ids"],
            new_donor=swap["donor_exact"] and not own["donor_exact"],
            correct_to_donor=own["exact"] and swap["donor_exact"],
            correct_to_non_donor_alt=own["exact"] and swap["hypothesis"].strip() in alternatives,
            correct_to_other=own["exact"] and not swap["exact"] and not swap["donor_exact"],
            query_off=group["query_off"]["exact"], whole_off=group["whole_off"]["exact"])
    for suffix in ["early160", "late160", "early512", "late512", "160", "512"]:
        fs = [counts for family, counts in by_family.items() if cell[family].endswith(suffix)]
        counts = Counter()
        for summary in fs:
            counts.update(summary)
        print(suffix, dict(counts), "family histogram by number of correct-to-donor flips", dict(sorted(Counter(s["correct_to_donor"] for s in fs).items())))
        expected = 0.0
        hits = Counter()
        for (stratum, recipient), values in by_recipient.items():
            if not stratum.endswith(suffix):
                continue
            labels = Counter(label for label, _ in values)
            # Hold outputs fixed and average over random label reassignments in this cell.
            expected += sum(labels[output] for _, output in values) / len(values)
            hits.update(label for label, output in values if label == output)
        assert hits.total() == counts["correct_to_donor"]
        print("Reassigned-label expectation", round(expected, 3), "observed donor hits by word", hits)

    example = pairs["confirmation-20261203-test-1-000-family-assignment1"]
    viewer = project / "throwaways/taal-memory-viewer/data"
    for cond, name in [("normal", "normal"), ("swapped", "swapped-memory")]:
        row = example[cond]
        path = viewer / f"B16-{name}-512-Dec04" / row["trace_path"].split("/", 1)[1]
        with gzip.open(path) as handle:
            trace = json.load(handle)
        assert trace["metadata"]["source_trace_sha256"] == row["trace_sha256"]
        assert trace["metadata"]["recipient_KV_preserved"]
        assert trace["outcome"]["generated_token_ids"] == row["generated_token_ids"]
        print(path.name, cond, trace["metadata"]["query_start_token"],
              [(t["position"], t["text"]) for t in trace["tokens"] if t["text"].strip() in {"coral", "star"}])


def audit_probes():
    rows = read_rows(80, "prediction-ledger.json")
    for kind in ["same-key", "new-key"]:
        grouped = defaultdict(dict)
        for row in rows:
            if row["key_condition"] == kind:
                assert row["id"] not in grouped[row["system"]]
                grouped[row["system"]][row["id"]] = row
        assert len(grouped["native"]) == 64
        for system, entries in grouped.items():
            assert entries.keys() == grouped["native"].keys()
            assert all(e["truth"] == grouped["native"][i]["truth"] for i,e in entries.items())
            correct = sum(sum(e["correct"]) for e in entries.values())
            both = sum(all(e["correct"]) for e in entries.values())
            print(kind, system, correct, "/128 answers", both, "/64 paired")


def audit_vocabulary():
    baseline = None
    for report in [110, 111]:
        rows = read_rows(report, "answers.jsonl")
        for step in [0, 480]:
            data = [r for r in rows if r["step"] == step]
            assert len(data) == len({r["id"] for r in data}) == 512
            prompt_map = {r["id"]: (r["answer"], r["other"], r["group"]) for r in data}
            if baseline is None:
                baseline = prompt_map
            assert baseline == prompt_map
            correct = novel = supplied = 0
            histories = defaultdict(dict)
            for r in data:
                word = first_word(r["text"])
                correct += word == r["answer"]
                novel += r["group"] == "novel" and word == r["answer"]
                supplied += word in {r["answer"], r["other"]}
                history, query = r["id"].rsplit("-", 1)
                histories[history][query] = (word,r["answer"],r["other"])
            assert len(histories) == 256
            same = both = 0
            for pair in histories.values():
                a,b = pair["0"],pair["1"]
                assert a[1] == b[2] and b[1] == a[2] and a[1] != b[1]
                same += a[0] == b[0]
                both += a[0] == a[1] and b[0] == b[1]
            print(report, step, "correct", correct, "novel", novel, "either", supplied, "both", both, "same", same)


def audit_margins():
    ledger = read_rows(112, "ledger.json")
    ids = None
    for name, rows in ledger.items():
        keys = {r["id"]:r["targets"] for r in rows}
        assert len(rows) == len(keys) == 256
        if ids is None:
            ids = keys
        assert ids == keys
        signal = [(r["ma"] + r["mb"]) / 2 for r in rows]
        bias = [abs(r["ma"] - r["mb"]) / 2 for r in rows]
        wins = sum(s > b for s,b in zip(signal,bias))
        assert wins == sum(min(r["ma"],r["mb"]) > 0 for r in rows)
        print(name, "positive direction", sum(s > 0 for s in signal), "wins both vs partner", wins,
              "both top one", sum(r["both"] for r in rows), "median signal and absolute preference",
              round(median(signal),3), round(median(bias),3))


if __name__ == "__main__":
    audit_single()
    audit_probes()
    audit_vocabulary()
    audit_margins()
