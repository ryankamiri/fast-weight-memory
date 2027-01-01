"""Open-value answer scoring, formatting diagnostics and matched interventions."""

from collections import Counter, defaultdict
import math
import re

from evaluation.shared.benchmarks import ControlledBenchmark, exact_match
from scripts.single_fact_scoring import wilson


def leading_value_correct(hypothesis, reference):
    if reference.isdecimal():
        match = re.match(r"^\s*(\d+)(?=$|\s|[,;:!?]|\.(?:$|\s))", hypothesis)
        return bool(match and match[1] == reference)

    return re.match(r"^\s*" + re.escape(reference) + r"(?=$|\s|[.,;:!?])", hypothesis, re.IGNORECASE) is not None


class VariedRetrievalBenchmark(ControlledBenchmark):
    name = "varied-single-fact"
    scorer_version = "exact-with-leading-complete-value-diagnostic-v1"

    def score(self, example, hypothesis):
        scores = super().score(example, hypothesis)
        scores["leading_value_correct"] = float(any(leading_value_correct(hypothesis, answer) for answer in example.references))
        return scores


def accuracy_summary(rows, predictions):
    if {r["example_id"] for r in rows} != set(predictions):
        raise ValueError("Scoring requires every planned prediction")

    strata = defaultdict(list)
    strata["all"] = rows
    for field in ("answer_kind", "value_exposure", "template_exposure", "requested_gap_tokens", "requested_prefix_tokens", "filler_source", "variant", "answerable"):
        for row in rows:
            strata[f"{field}={row['metadata'][field]}"].append(row)
    results = {}
    for name, selected in strata.items():
        exact, leading, empty, immediate_eos, abstained = 0, 0, 0, 0, 0
        hypotheses = []
        for row in selected:
            prediction = predictions[row["example_id"]]
            hypothesis = prediction["hypothesis"]
            hypotheses.append(hypothesis)
            exact += int(exact_match(hypothesis, row["answer"]))
            leading += int(leading_value_correct(hypothesis, row["answer"]))
            empty += int(not hypothesis.strip())
            immediate_eos += int(prediction["stop_reason"] == "eos" and prediction["generated_tokens"] == 1)
            abstained += int(exact_match(hypothesis, row["metadata"]["abstention_response"]))
        results[name] = {
            "exact_correct": exact, "total": len(selected), "exact_accuracy": exact / len(selected),
            "leading_value_correct": leading, "empty_answers": empty, "immediate_eos": immediate_eos,
            "explicit_abstentions": abstained, "most_common_predictions": Counter(hypotheses).most_common(10),
        }
        if len({r["group_id"] for r in selected}) == len(selected):
            results[name]["exact_wilson_95"] = wilson(exact, len(selected))
    return {"primary_metric": "exact whole-answer match; leading-value match is a formatting diagnostic",
            "strata": results}


def gap_summary(rows, predictions):
    if {row["example_id"] for row in rows} != set(predictions):
        raise ValueError("Gap analysis requires exactly the planned predictions")

    counts = Counter()
    records = []
    seconds = []
    peak_bytes = []
    for row in rows:
        prediction = predictions[row["example_id"]]
        hypothesis = prediction["hypothesis"]
        expected = row["answer"]
        metadata = row["metadata"]
        if exact_match(hypothesis, expected):
            category = "correct"
        elif prediction["stop_reason"] == "eos" and prediction["generated_tokens"] == 1:
            category = "immediate_eos"
        elif not hypothesis.strip():
            category = "empty_output"
        elif exact_match(hypothesis, metadata["abstention_response"]):
            category = "false_abstention"
        elif leading_value_correct(hypothesis, expected):
            category = "correct_value_extra_text"
        elif not metadata["answerable"]:
            category = "unsupported_answer"
        elif prediction["stop_reason"] == "eos" and expected.casefold().startswith(hypothesis.strip().casefold()):
            category = "answer_prefix_then_eos"
        else:
            category = "wrong_value_or_other_text"
        counts[category] += 1
        records.append({
            "example_id": row["example_id"], "group_id": row["group_id"],
            "expected": expected, "hypothesis": hypothesis, "category": category,
            "stop_reason": prediction["stop_reason"], "generated_tokens": prediction["generated_tokens"],
            "metadata": metadata, "artifacts": prediction.get("artifacts", []),
        })
        elapsed = prediction.get("seconds")
        if elapsed is not None:
            seconds.append(elapsed)
        peak = prediction.get("peak_allocated_bytes")
        if peak is not None:
            peak_bytes.append(peak)
    seconds.sort()
    performance = {
        "measured_questions": len(seconds),
        "generation_seconds_total": sum(seconds),
        "generation_seconds_p50": seconds[(len(seconds) - 1) // 2] if seconds else None,
        "generation_seconds_p95": seconds[math.ceil(0.95 * len(seconds)) - 1] if seconds else None,
        "peak_allocated_bytes": max(peak_bytes) if peak_bytes else None,
        "scope": "synchronized traced generation; serialization and resume validation are separate wall-time logs",
    }
    return {
        "questions": len(rows), "counts": dict(counts), "records": records, "performance": performance,
        "interpretation": "Mutually exclusive observable output categories; not inferred mechanistic causes",
    }


def intervention_summary(rows, predictions):
    if {r["example_id"] for r in rows} != set(predictions):
        raise ValueError("Intervention analysis needs complete matched predictions")

    groups = defaultdict(dict)
    for row in rows:
        groups[row["group_id"]][row["metadata"]["variant"]] = row
    records = []
    for family, variants in groups.items():
        if set(variants) != {"original", "remapped", "changed_filler", "missing"}:
            raise ValueError("Intervention analysis requires four matched variants")

        hypotheses = {name: predictions[row["example_id"]]["hypothesis"] for name, row in variants.items()}
        correct = {name: bool(exact_match(hypotheses[name], row["answer"])) for name, row in variants.items()}
        records.append({
            "family": family, "hypotheses": hypotheses, "correct": correct,
            "remapping_both_correct": correct["original"] and correct["remapped"],
            "filler_both_correct": correct["original"] and correct["changed_filler"],
            "missing_correct_abstention": correct["missing"],
            "missing_repeats_removed_value": bool(exact_match(hypotheses["missing"], variants["original"]["answer"])),
        })
    return {"families": len(records), "records": records,
            **{field: sum(record[field] for record in records) for field in (
                "remapping_both_correct", "filler_both_correct", "missing_correct_abstention", "missing_repeats_removed_value")}}


def paired_comparison(rows, intervention, baseline):
    ids = {row["example_id"] for row in rows}
    if set(intervention) != ids or set(baseline) != ids:
        raise ValueError("Comparisons require identical complete questions")

    gains, losses, same_correct = 0, 0, 0
    for row in rows:
        current = bool(exact_match(intervention[row["example_id"]]["hypothesis"], row["answer"]))
        previous = bool(exact_match(baseline[row["example_id"]]["hypothesis"], row["answer"]))
        gains += int(current and not previous)
        losses += int(previous and not current)
        same_correct += int(current and previous)
    return {"questions": len(rows), "gains": gains, "losses": losses, "both_correct": same_correct,
            "accuracy_difference": (gains - losses) / len(rows)}
