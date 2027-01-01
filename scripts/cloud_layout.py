"""Shared image inputs for training and frozen inference. No model or job dependencies."""

from pathlib import Path

SOURCE_DIRECTORIES = ("architectures", "data", "evaluation", "inference", "scripts", "training", "utils")
ARTIFACT_VOLUME = "taal-runs"
CACHE_VOLUME = "taal-model-cache"


def excluded_source(path, root=None):
    path = Path(path)
    if root is not None:
        path = root / path
    if path.is_symlink() or "__pycache__" in path.parts:
        return True
    return path.is_file() and path.suffix not in (".py", ".yaml", ".yml")
