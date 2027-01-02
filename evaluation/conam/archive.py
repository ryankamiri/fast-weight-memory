"""Read only frozen evidence. Never import an archived study's launch or score script."""

import gzip
import hashlib
import json
from pathlib import Path

from evaluation.conam.metrics import require

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COMPARISON = "263_frozen_comparators"
EXTENSION = "264_gated_delta_extrapolation"


class Archive:
    def __init__(self, root: Path, trace: Path):
        self.root = root
        self.trace = trace
        self.digests = {}

    def read(self, path: str) -> bytes:
        source = self.trace if path == "trace.json" else self.root / path
        raw = source.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        require(self.digests.setdefault(path, digest) == digest, f"{path} changed during replay")
        return raw

    def load(self, path: str):
        raw = self.read(path)
        return json.loads(gzip.decompress(raw) if path.endswith(".gz") else raw)
