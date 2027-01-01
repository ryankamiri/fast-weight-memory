"""Shared execution image and storage handles, independent of training recipes."""

from functools import partial
from pathlib import Path

import modal

from scripts.cloud_training import (
    ARTIFACT_VOLUME,
    CACHE_VOLUME,
    SOURCE_DIRECTORIES,
    excluded_source,
)

ROOT = Path(__file__).resolve().parents[1]
artifacts = modal.Volume.from_name(ARTIFACT_VOLUME)
cache = modal.Volume.from_name(CACHE_VOLUME)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync(str(ROOT), groups=["cloud"], extra_options="--no-default-groups")
    .env(
        {
            "PYTHONPATH": "/app",
            "HF_HOME": "/cache/huggingface",
            "PYTHONUNBUFFERED": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "OMP_NUM_THREADS": "2",
        }
    )
    .workdir("/app")
)
for directory in SOURCE_DIRECTORIES:
    # Modal passes paths relative to each uploaded directory.
    ignore = partial(excluded_source, root=ROOT / directory)
    image = image.add_local_dir(ROOT / directory, f"/app/{directory}", ignore=ignore)
for filename in ("pyproject.toml", "uv.lock"):
    image = image.add_local_file(ROOT / filename, f"/app/{filename}")
