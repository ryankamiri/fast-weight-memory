"""Freeze prompt identities and saved normal generations for prefact reset parity."""

import json
from pathlib import Path

from evaluation.storage import atomic_json, file_sha256

DESIGN = "word-recovery-prefact-reset-dev-v1"


def build(late_dataset, late_predictions, early_predictions, destination):
    late_dataset, late_predictions, early_predictions, destination = map(
        Path, (late_dataset, late_predictions, early_predictions, destination)
    )
    if destination.exists():
        raise FileExistsError("Never replace frozen diagnostic")
    manifest = json.loads((late_dataset / "manifest.json").read_text())
    for name, key in (
        ("cohorts.json", "cohorts_sha256"),
        ("early-controls.json", "early_controls_sha256"),
    ):
        if file_sha256(late_dataset / name) != manifest[key]:
            raise ValueError("Source panel changed")
    cohorts = {
        "late": json.loads((late_dataset / "cohorts.json").read_text())["late_fact_0"],
        "early": json.loads((late_dataset / "early-controls.json").read_text())["160"][
            :8
        ],
    }
    expected = {}
    for name, path in (("late", late_predictions), ("early", early_predictions)):
        saved = {
            r["example_id"]: r for r in map(json.loads, path.read_text().splitlines())
        }
        expected[name] = {}
        for row in cohorts[name]:
            prediction = saved[row["example_id"]]
            token = next(
                a for a in prediction["artifacts"] if a["kind"] == "token_trace"
            )
            trace_path = path.parent / token["path"]
            if file_sha256(trace_path) != token["sha256"]:
                raise ValueError("Saved trace hash changed")
            trace = json.loads(trace_path.read_text())
            if (
                trace["prompt_token_ids"] != row["prompt_input_ids"]
                or trace["generated_token_ids"] != prediction["generated_token_ids"]
            ):
                raise ValueError("Saved normal prompt/generation differs")
            expected[name][row["example_id"]] = {
                "generated_token_ids": prediction["generated_token_ids"],
                "stop_reason": prediction["stop_reason"],
                "reference": row["answer"],
                "token_trace_sha256": token["sha256"],
            }
    if {r["answer"] for r in cohorts["early"]} != {
        r["answer"] for r in cohorts["late"]
    }:
        raise ValueError("Early control does not cover all eight values")
    destination.mkdir(parents=True)
    atomic_json(destination / "cohorts.json", cohorts)
    atomic_json(destination / "expected.json", expected)
    result = {
        "design_version": DESIGN,
        "source_manifest_sha256": manifest["source_manifest_sha256"],
        "parent_metadata_sha256": manifest["parent_metadata_sha256"],
        "tokenizer_backend": manifest["tokenizer_backend"],
        "cohorts_sha256": file_sha256(destination / "cohorts.json"),
        "expected_sha256": file_sha256(destination / "expected.json"),
        "late_predictions_sha256": file_sha256(late_predictions),
        "early_predictions_sha256": file_sha256(early_predictions),
        "generator_sha256": file_sha256(Path(__file__)),
        "counts": {k: len(v) for k, v in cohorts.items()},
        "boundaries": {"late": 408, "early": 24},
        "sealed_test_read": False,
        "hypothesis": "Complete episodic reset before the fact may rescue lateprefix retrieval at unchanged QwenKV and absolutepositions.",
        "limits": "Raw initial reset removes persistent/instruction-derived memory too; earlyreset checks this. Prior memory influence remains inQwenKV. Normal split output parity is mandatory. No training.",
    }
    atomic_json(destination / "manifest.json", result)
    return result
