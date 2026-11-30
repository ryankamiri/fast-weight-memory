"""Validate complete snapshots and recover an interrupted directory replacement."""

import json
from pathlib import Path
import shutil

from evaluation.storage import file_sha256


def checkpoint_metadata(path):
    path = Path(path)
    metadata = json.loads((path / "training_metadata.json").read_text())
    files = metadata.get("files", {})
    if "trainer_state.pt" not in files:
        raise ValueError(f"Full checkpoint has no integrity manifest: {path}")

    for filename, expected in files.items():
        if filename in (".", "..") or Path(filename).name != filename or "\\" in filename:
            raise ValueError("Invalid checkpoint filename")
        if file_sha256(path / filename) != expected:
            raise ValueError(f"Checkpoint checksum mismatch: {path / filename}")
    return metadata


def recover_replacement(target):
    target = Path(target)
    backup = target.parent / f".{target.name}-previous"
    if not backup.exists():
        return

    # A new complete target wins; otherwise retain the last complete snapshot.
    if target.exists():
        try:
            checkpoint_metadata(target)
        except (OSError, ValueError):
            checkpoint_metadata(backup)
            incomplete = target.parent / f".{target.name}-incomplete"
            if incomplete.exists():
                raise FileExistsError(f"Inspect interrupted checkpoint: {incomplete}")
            target.rename(incomplete)
        else:
            shutil.rmtree(backup)
            return
    checkpoint_metadata(backup)
    backup.rename(target)


def resume_checkpoint(directory):
    directory = Path(directory)
    for name in ("final", "recovery"):
        recover_replacement(directory / name)

    candidates = []
    for name in ("final", "recovery"):
        path = directory / name
        if not path.exists():
            continue
        try:
            metadata = json.loads((path / "training_metadata.json").read_text())
            step = metadata["progress"]["step"]
            if type(step) is not int or step < 0:
                continue
            candidates.append((step, name == "final", path))
        except (OSError, ValueError, KeyError):
            continue

    for step, final, path in sorted(candidates, reverse=True):
        try:
            checkpoint_metadata(path)
        except (OSError, ValueError):
            continue
        return path
    if (directory / "final").exists() or (directory / "recovery").exists():
        raise ValueError(f"No complete resumable checkpoint in {directory}")
    return None
