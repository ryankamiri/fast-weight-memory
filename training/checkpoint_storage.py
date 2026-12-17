"""Validate complete snapshots and recover an interrupted directory replacement."""

import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from evaluation.storage import atomic_json, file_sha256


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


def publish_checkpoint(temporary, target, sync_directory=None, modal_volume=None):
    """Replace a snapshot only after serialization; keep the old copy through sync."""
    backup = target.parent / f".{target.name}-previous"
    if backup.exists():
        raise FileExistsError(f"Recover interrupted checkpoint backup first: {backup}")
    if target.exists():
        target.rename(backup)
    try:
        temporary.rename(target)
        if sync_directory is not None:
            subprocess.run(["sync", str(sync_directory)], check=True)
        if modal_volume is not None:
            # OS sync flushes the mounted filesystem, but the provider's commit
            # is the remote durability boundary. Keep the old snapshot until it succeeds.
            import modal

            modal.Volume.from_name(modal_volume).commit()
    except BaseException:
        if backup.exists() and not target.exists():
            backup.rename(target)
        raise
    if backup.exists():
        shutil.rmtree(backup)


def resume_checkpoint(directory):
    directory = Path(directory)
    names = ("best", "recovery", "current", "final")
    for name in names:
        recover_replacement(directory / name)

    candidates = []
    for priority, name in enumerate(names):
        path = directory / name
        if not path.exists():
            continue
        try:
            metadata = json.loads((path / "training_metadata.json").read_text())
            step = metadata["progress"]["step"]
            if type(step) is not int or step < 0:
                continue
            candidates.append((step, priority, path))
        except (OSError, ValueError, KeyError):
            continue

    for step, priority, path in sorted(candidates, reverse=True):
        try:
            checkpoint_metadata(path)
        except (OSError, ValueError):
            continue
        return path
    if any((directory / name).exists() for name in names):
        raise ValueError(f"No complete resumable checkpoint in {directory}")
    return None


def copy_checkpoint(source, target, metadata_updates=None, sync_directory=None, modal_volume=None):
    """Copy a validated full snapshot and atomically publish its retained role."""
    source, target = Path(source), Path(target)
    metadata = checkpoint_metadata(source)
    if metadata_updates:
        if {"files", "progress", "training_config"} & set(metadata_updates):
            raise ValueError("Checkpoint copies cannot rewrite integrity, progress or training configuration")
        metadata.update(metadata_updates)
    target.parent.mkdir(parents=True, exist_ok=True)
    recover_replacement(target)
    temporary = Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=target.parent))
    try:
        shutil.copytree(source, temporary, dirs_exist_ok=True)
        atomic_json(temporary / "training_metadata.json", metadata)
        checkpoint_metadata(temporary)
        publish_checkpoint(temporary, target, sync_directory, modal_volume)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return metadata


def preserve_durable_final(directory, sync_directory=None, modal_volume=None):
    """Recover from verified files without accessing possibly damaged GPU state."""
    directory = Path(directory)
    source = resume_checkpoint(directory)
    if source is None:
        raise ValueError("No durable checkpoint exists to recover after failure")
    metadata = checkpoint_metadata(source)
    target = directory / "final"
    if source != target:
        copy_checkpoint(source, target, sync_directory=sync_directory, modal_volume=modal_volume)
    elif modal_volume is not None:
        # A previous save may have serialized final but failed its remote commit.
        import modal

        modal.Volume.from_name(modal_volume).commit()
    return {"checkpoint": str(target), "recovered_from": str(source),
            "recovered_step": metadata["progress"]["step"], "saved_latest_in_memory": False}
