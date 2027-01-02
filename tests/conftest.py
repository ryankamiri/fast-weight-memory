"""The archived worker tests need optional, untracked scripts and fixtures."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = ("scripts", "data/legacy", "evaluation/legacy", "training/legacy")
if not all(any((ROOT / path).glob("*.py")) for path in ARCHIVES):
    collect_ignore = ["experiments"]
