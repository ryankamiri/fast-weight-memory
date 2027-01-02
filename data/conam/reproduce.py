"""Offline replay of the datasets used by the two frozen CoNAM checkpoints."""

import argparse
import tempfile
from pathlib import Path

from data.conam import addresses, babilong, curriculum, evaluation, ruler, words
from data.conam.sources import MANIFESTS, STORIES, Replay, manifest
from utils.hashing import digest

STAGES = (
    (
        "association curriculum",
        (
            curriculum.micro,
            curriculum.selection,
            curriculum.decode,
            curriculum.scale,
            curriculum.partners,
            curriculum.identity,
            curriculum.competition,
            curriculum.held,
            curriculum.positions,
            curriculum.order,
            curriculum.joint,
            curriculum.numeric,
        ),
    ),
    ("word curriculum", (words.words,)),
    ("seeded RULER candidates", (ruler.inputs,)),
    ("binding and length curriculum, RULER evaluation", (words.nouns, addresses.addresses)),
    ("BABILong curriculum and held-out evaluation", (babilong.mastery, babilong.stories, babilong.multi)),
)


def verify(root: Path, pins: dict[str, str]) -> None:
    for relative, expected in pins.items():
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"Missing dataset input or output: {path}")
        actual = digest(path)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, got {actual}")


def check_outputs(root: Path, comparators: bool = False) -> dict[str, int]:
    pins = manifest("frozen.json")
    counts = {}
    groups = ("training", "evaluation", "intermediate")
    if comparators:
        groups += ("comparators",)
    for group in groups:
        verify(root, pins[group])
        counts[group] = len(pins[group])
    return counts


def reproduce(
    sources: Path, stories: Path, output: Path | None = None, comparators: bool = False
) -> dict[str, int]:
    """Publish only a fully verified tree, and never overwrite an existing dataset."""
    if output is not None and (output.exists() or output.is_symlink()):
        raise FileExistsError(f"Output must be a new directory: {output}")
    pins = manifest("frozen.json")
    verify(MANIFESTS, pins["metadata"])
    verify(sources, pins["sources"])
    verify(stories, pins["stories"])
    if comparators:
        verify(sources, pins["tokenizers"])
    parent = output.parent if output is not None else None
    if parent is not None:
        parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent, prefix="conam-") as scratch:
        root = Path(scratch) / "datasets"
        root.mkdir()
        replay = Replay(root, sources, stories)
        for label, builders in STAGES:
            print(f"Building {label}", flush=True)
            for build in builders:
                build(replay)
        print("Building locked evaluation inputs", flush=True)
        records = evaluation.locked(replay)
        if comparators:
            evaluation.comparators(replay, records)
        counts = check_outputs(root, comparators)
        if output is not None:
            if output.exists() or output.is_symlink():
                raise FileExistsError(output)
            root.rename(output)
        return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    targets = parser.add_mutually_exclusive_group()
    targets.add_argument(
        "--output",
        type=Path,
        help="Keep verified outputs in a new directory. Default is a temporary rebuild.",
    )
    targets.add_argument(
        "--verify-only", type=Path, help="Hash an existing dataset tree without rebuilding it."
    )
    parser.add_argument(
        "--sources",
        type=Path,
        default=Path("experiment_results/taal"),
        help="Root of source assets listed in frozen.json.",
    )
    parser.add_argument(
        "--stories",
        type=Path,
        default=Path.home() / ".cache/huggingface/hub" / STORIES,
        help="BABILong training-release data directory.",
    )
    parser.add_argument(
        "--comparators",
        action="store_true",
        help="Include SWA, hybrid and pure recurrent evaluation files.",
    )
    args = parser.parse_args()
    if args.verify_only is not None:
        counts = check_outputs(args.verify_only, args.comparators)
    else:
        counts = reproduce(args.sources, args.stories, args.output, args.comparators)
    print("SHA-256 verified " + ", ".join(f"{n} {group}" for group, n in counts.items()))


if __name__ == "__main__":
    main()
