"""Skip only checks that consume a missing, locally archived experiment."""

from pathlib import Path
from unittest import SkipTest


def require_archive(*packages: str) -> None:
    for package in packages:
        folder = Path(__file__).resolve().parents[1] / package / "legacy"
        if not any(folder.glob("*.py")):
            raise SkipTest(f"Requires the local {package}/legacy archive")
