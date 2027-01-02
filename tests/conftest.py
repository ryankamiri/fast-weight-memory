"""Experiment tests exercise the optional, untracked scripts directory."""

from pathlib import Path

if not (Path(__file__).resolve().parents[1] / "scripts").is_dir():
    collect_ignore = ["experiments"]
