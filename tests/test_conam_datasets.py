"""Offline CoNAM dataset contracts and regressions for the legacy split."""

import gzip
import hashlib
import importlib.util
import json
import random
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from data.conam.evaluation import COMPARISONS, EXTENSION, baseline_inputs, pack, split_recurrent
from data.conam.reproduce import check_outputs, reproduce, verify
from data.conam.ruler import candidates, phrases
from data.conam.sources import MANIFESTS, manifest

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "experiment_results/taal"


class DatasetTests(unittest.TestCase):
    def test_metadata_and_checkpoint_coverage(self):
        pins = manifest("frozen.json")
        verify(MANIFESTS, pins["metadata"])
        word, story = (
            set(pins["checkpoints"][name]["datasets"])
            for name in ("RULER-F-17408", "BABILong-ObjectSlow-2736")
        )
        self.assertEqual(len(word), 18)
        self.assertEqual(story, set(pins["training"]))
        self.assertEqual(
            story - word,
            {"227_mastery/stories.json", "228_original/stream.json", "228_original/multi.json"},
        )
        outputs = [
            path
            for group in ("intermediate", "training", "evaluation", "comparators")
            for path in pins[group]
        ]
        self.assertEqual(len(outputs), len(set(outputs)))
        self.assertTrue(set(outputs).isdisjoint(pins["sources"]))

    def test_story_splits_never_reuse_a_row(self):
        splits = manifest("babilong_indices.json")
        self.assertEqual(
            {name: sum(map(len, groups.values())) for name, groups in splits.items()},
            {"train": 2396, "dev": 320, "final": 320, "reserve": 640},
        )
        for task in splits["train"]:
            rows = [i for groups in splits.values() for i in groups[task]]
            self.assertEqual(len(rows), len(set(rows)), task)

    def test_raw_compound_sampling_matches_sorted_product(self):
        with TemporaryDirectory() as path:
            assets = Path(path)
            adjectives = ["blue", "blue-eyed", "lucky", "blue"]
            nouns = ["writer", "c-clamp", "artist"]
            (assets / "adjectivelist.txt").write_text("\n".join(adjectives))
            (assets / "nounlist.txt").write_text("\n".join(nouns))
            sample = phrases(assets)
            reference = sorted({f"{adj}-{noun}" for adj in adjectives for noun in nouns})
            rng, other = random.Random(123), random.Random(123)
            self.assertEqual(
                [sample(rng) for _ in range(100)], [other.choice(reference) for _ in range(100)]
            )

    def test_query_split_and_gap_include_answer_prefix(self):
        row = {
            "input": "a-b.\nWhat is the special magic word?",
            "answer_prefix": " It is",
            "outputs": ["a-b"],
        }
        item = candidates(row, 0, 41, list)
        self.assertEqual("".join(item["ctx"]), "a-b.\n")
        self.assertEqual("".join(item["q"]), "What is the special magic word? It is")
        self.assertEqual(item["gap"], len(item["q"]) + 2)

    def test_recurrent_limit_includes_trim_generation_cap_and_all_queries(self):
        one = {"n": 2, "ctx": [1] * 2040, "rows": [{"trim": 2, "q": [2], "cap": 9}]}
        two = {**one, "rows": [*one["rows"], {"trim": 1, "q": [2], "cap": 9}]}
        long = {**one, "n": 4}
        self.assertEqual(split_recurrent([one, two, long]), ([one], [two, long]))

    def test_joint_tokenization_replaces_at_most_three_context_tokens(self):
        record = dict(id="boundary", n=1, story=False, text="abc", rows=[dict(text="?", q=[9], cap=9)])
        tokenizer = Mock()
        context = [1, 2, 3, 4]
        for trim in (0, 1, 3, 4):
            joint = context[:4 - trim] + [5, 6]
            tokenizer.encode.side_effect = [Mock(ids=context), Mock(ids=joint)]
            if trim == 4:
                with self.assertRaisesRegex(ValueError, "Unstable tokenizer boundary"):
                    baseline_inputs("pure", tokenizer, [record])
                continue
            result, = baseline_inputs("pure", tokenizer, [record])
            self.assertEqual(result["ctx"], context)
            self.assertEqual(result["rows"], [{"trim": trim, "q": [5, 6], "cap": 9}])

    def test_gzip_roundtrip_is_deterministic(self):
        records = [{"value": "π", "ctx": [17, 19]}]
        payload = pack(records)
        self.assertEqual(payload, pack(records))
        self.assertEqual(json.loads(gzip.decompress(payload)), records)

    def test_missing_and_modified_files_fail_closed(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            pins = {"a.json": hashlib.sha256(b"{}").hexdigest()}
            with self.assertRaisesRegex(FileNotFoundError, "a.json"):
                verify(root, pins)
            (root / "a.json").write_bytes(b"{}")
            verify(root, pins)
            (root / "a.json").write_bytes(b"{}\n")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch.*a.json"):
                verify(root, pins)

    def test_rebuild_preserves_existing_output_and_missing_sources_leave_no_output(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            marker = root / "marker"
            marker.write_text("protected")
            with self.assertRaises(FileExistsError):
                reproduce(root, root, root)
            with self.assertRaises(FileNotFoundError):
                reproduce(root, root, root / "new")
            self.assertEqual(list(root.iterdir()), [marker])
            self.assertEqual(marker.read_text(), "protected")

    @unittest.skipUnless(
        (ROOT / "scripts").is_dir() and importlib.util.find_spec("modal"),
        "requires local scripts and the cloud package for offline imports",
    )
    def test_runtime_imports_without_data_or_evaluation(self):
        # A fresh interpreter prevents module cache hits hiding a transitive dependency.
        program = """
            import importlib
            import sys

            class RejectOfflinePackages:
                def find_spec(self, fullname, path, target=None):
                    if fullname.split('.')[0] in {'data', 'evaluation'} or fullname == 'scripts.cloud_training':
                        raise AssertionError(fullname)

            sys.meta_path.insert(0, RejectOfflinePackages())
            for runner in ('review1217', 'conam256', 'words211', 'confirm233', 'original228',
                           'length222', 'address255', 'baselines257', 'conflict262', 'stop261',
                           'matched254', 'write253'):
                importlib.import_module('scripts.modal_' + runner)
        """
        subprocess.run([sys.executable, "-c", textwrap.dedent(program)], check=True, cwd=ROOT, timeout=120)


@unittest.skipUnless((ARCHIVE / "234_frozen/manifest.json").is_file(), "requires the local frozen archive")
class ArchiveTests(unittest.TestCase):
    def test_pins_match_original_checkpoint_ancestry(self):
        pins = manifest("frozen.json")
        frozen = json.loads((ARCHIVE / "234_frozen/manifest.json").read_bytes())
        self.assertEqual({r["name"] for r in frozen}, set(pins["checkpoints"]))
        for model in frozen:
            entry = pins["checkpoints"][model["name"]]
            self.assertEqual(entry["sha256"], model["sha256"])
            stage = model["contract"]
            hashes = set()
            while isinstance(stage, dict):
                hashes.update(
                    stage[k] for k in ("data", "tests", "stream") if isinstance(stage.get(k), str)
                )
                stage = stage.get("parent") or stage.get("origin") or stage.get("base") or stage.get("ref")
            self.assertEqual(hashes, {pins["training"][path] for path in entry["datasets"]})

    def test_evaluation_pins_match_the_locked_inputs(self):
        pins = manifest("frozen.json")
        frozen = json.loads((ARCHIVE / COMPARISONS / "manifest.json").read_bytes())
        extension = json.loads((ARCHIVE / EXTENSION / "manifest.json").read_bytes())
        inputs = {f"{name}.json": sha for name, sha in frozen["original"].items()}
        self.assertEqual(pins["evaluation"], {**inputs, f"{COMPARISONS}/locked.gz": frozen["locked"]})
        self.assertEqual(frozen["locked"], extension["locked"])
        self.assertEqual(pins["comparators"][f"{EXTENSION}/pure.gz"], extension["pure"]["sha"])
        for label in ("SWA", "hybrid", "pure"):
            self.assertEqual(pins["comparators"][f"{COMPARISONS}/{label}.gz"], frozen[label]["sha"])
        check_outputs(ARCHIVE, comparators=True)
