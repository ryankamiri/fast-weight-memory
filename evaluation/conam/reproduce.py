"""Offline, CPU-only replay of CoNAM paper exhibits from saved generations and traces."""

import argparse
import csv
import json
from pathlib import Path

from tokenizers import Tokenizer

from evaluation.conam.archive import HERE, ROOT, Archive
from evaluation.conam.benchmarks import LENGTHS, benchmarks
from evaluation.conam.interventions import ablations, addressing, strengths, transplant
from evaluation.conam.metrics import require
from evaluation.conam.training import configuration, curriculum

ARCHIVE = ROOT / "experiment_results/taal"
TRACE = ROOT / "output/pdf/conam/write-strength/trace.json"

COLUMNS = {
    "ruler": [f"{task}_{n}k_pct" for task in ("single", "individual", "complete") for n in LENGTHS],
    "babilong": [f"{task}_{n}_pct" for task in ("qa1", "qa2") for n in ("1k", "2k", "pooled")]
    + ["qa3_2k_pct"],
    "readout-ablations": ["ruler_first", "ruler_answer", "babilong_answer"],
    "retained-memory": [f"{n}k_MB" for n in LENGTHS],
    "conam-configuration": ["values"],
    "curriculum-stages": ["updates", "decoder_rate"],
    "swa-windows": [
        f"{task}_{window}" for task in ("single", "individual", "complete") for window in (512, 1024)
    ],
    "recurrent-subset": ["single", "individual", "complete", "qa1", "qa2", "qa3"],
    "ruler-complete-sets": ["full", "conam", "change_pp", "low_pp", "high_pp"],
}


def verify(actual, expected, key: str = "paper") -> None:
    """Fail on drift with the exact exhibit, row and cell, including missing/extra records."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict), f"{key}: expected a mapping")
        require(actual.keys() == expected.keys(), f"{key}: differing keys {actual.keys() ^ expected.keys()}")
        for k, v in expected.items():
            verify(actual[k], v, f"{key}/{k}")
    elif isinstance(expected, list):
        require(
            isinstance(actual, list) and len(actual) == len(expected),
            f"{key}: expected {len(expected)} cells",
        )
        for i, (x, y) in enumerate(zip(actual, expected, strict=True), 1):
            verify(x, y, f"{key}/{i}")
    else:
        require(actual == expected, f"{key}: expected {expected}, got {actual}")


def compute(archive: Archive, checkpoints: Path | None = None) -> dict:
    frozen = {entry["name"]: entry for entry in archive.load("234_frozen/manifest.json")}
    tok = Tokenizer.from_str(archive.read("146_qwen3/tokenizer.json").decode())
    config, fast_elements = configuration(archive, frozen, checkpoints)
    tables = benchmarks(archive, tok, fast_elements)
    tables["conam-configuration"] = config
    tables["curriculum-stages"] = curriculum(archive, frozen)
    tables["readout-ablations"] = ablations(archive, tok)
    figures = {
        "transplant": transplant(archive, tok),
        "addressing": addressing(archive),
        "strengths": strengths(archive, tok),
    }
    return {"tables": {k: tables[k] for k in COLUMNS}, "figures": figures}


def reproduce(archive: Archive, output: Path, checkpoints: Path | None = None, plots: bool = False) -> dict:
    results = compute(archive, checkpoints)
    verify(results, json.loads((HERE / "reference.json").read_text()))
    verify(archive.digests, json.loads((HERE / "inputs.json").read_text()), "archive")
    output.mkdir(parents=True, exist_ok=True)
    for key, rows in results["tables"].items():
        with (output / f"{key}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["row", *COLUMNS[key]])
            for label, values in rows.items():
                if key == "conam-configuration":
                    values = [" / ".join(map(str, values))]
                writer.writerow([label, *values])
    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    if plots:
        from evaluation.conam.plots import render

        render(results["figures"], output)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--trace", type=Path, default=TRACE, help="Saved per-token write-strength trace")
    parser.add_argument(
        "--checkpoints", type=Path, help="Also check both local .pt hashes and tensor dimensions"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "output/conam-replay")
    parser.add_argument("--plots", action="store_true", help="Render the quantitative panels with Matplotlib")
    args = parser.parse_args()
    archive = Archive(args.archive, args.trace)
    results = reproduce(archive, args.output, args.checkpoints, args.plots)
    for key, rows in results["tables"].items():
        print(f"Verified {key} ({len(rows)} rows)")
    for key in results["figures"]:
        print(f"Verified {key}")
    print(f"Matched {len(archive.digests)} frozen inputs. Wrote results to {args.output}")


if __name__ == "__main__":
    main()
