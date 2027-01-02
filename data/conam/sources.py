"""Local, read-only source assets and an isolated directory for generated files."""

import hashlib
import json
from functools import cached_property
from pathlib import Path

from tokenizers import Tokenizer

MANIFESTS = Path(__file__).parent / "manifests"
TOKENIZER = "146_qwen3/tokenizer.json"
ESSAYS = "120_workshop_forks/ruler/scripts/data/synthetic/json/PaulGrahamEssays.json"
WORDS = "211_words/vendor/wonderwords/assets"
WORDNET = "216_diversity/wordnet.zip"
STORIES = (
    "datasets--RMT-team--babilong-train-5k-samples/snapshots/b3513ef7c25c54ce706054530d47668c532019d6/data"
)


def manifest(filename: str):
    return json.loads((MANIFESTS / filename).read_bytes())


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


class Replay:
    def __init__(self, root: Path, sources: Path, stories: Path):
        self.root = root
        self.sources = sources
        self.stories = stories
        self.wordnet = sources / WORDNET
        self.assets = sources / WORDS

    def study(self, name: str) -> Path:
        directory = self.root / name
        directory.mkdir(exist_ok=True)
        return directory

    @cached_property
    def tokenizer(self) -> Tokenizer:
        return Tokenizer.from_file(str(self.sources / TOKENIZER))

    @cached_property
    def essay(self) -> str:
        return json.loads((self.sources / ESSAYS).read_bytes())["text"]

    @cached_property
    def filler(self) -> list[int]:
        # The 136-token slice used in studies 187, 194 and 196 came from
        # example 0 of study 182. Recreate it directly from the essay corpus.
        span = self.tokenizer.encode(self.essay[5885:6488], add_special_tokens=False).ids
        return (span * 4)[:512]
