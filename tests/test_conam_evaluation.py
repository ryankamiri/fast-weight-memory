"""Scoring invariants runnable from a checkout, plus an optional private-archive replay."""

import csv
import importlib.util
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np

from evaluation.conam.archive import HERE, Archive
from evaluation.conam.benchmarks import benchmarks, state_bytes
from evaluation.conam.interventions import switched
from evaluation.conam.metrics import complete, compound, percent, story_hit, stratified
from evaluation.conam.reproduce import ARCHIVE, COLUMNS, TRACE, reproduce, verify


class MetricTests(unittest.TestCase):
    def test_first_standalone_compound(self):
        self.assertEqual(compound("Value: BLUE-Sky. Also dark-red."), "blue-sky")
        self.assertEqual(compound("blue-sky2 x_blue-sky -blue-sky foo-bar-baz."), "foo-bar-baz")
        self.assertEqual(compound("blue sky"), "")

    def test_story_uses_original_question_and_label_set(self):
        response = "She left the kitchen for the garden."
        self.assertTrue(story_hit("qa1", "After the kitchen?", "garden", response))
        self.assertFalse(story_hit("qa1", "Where is she?", "garden", response))

    def test_complete_requires_all_queries(self):
        hits = dict.fromkeys([3, 0, 2, 1], True)
        self.assertTrue(complete(hits))
        hits[1] = False
        self.assertFalse(complete(hits))
        for indices in ([], [0, 1, 2], [0, 1, 2, 4], range(5)):
            with self.subTest(indices=indices), self.assertRaisesRegex(ValueError, "Incomplete"):
                complete(dict.fromkeys(indices, True))

    def test_replay_rejects_inconsistent_prediction_rows(self):
        case = dict(k="single", n=1, story=False, rows=[{"gold": "blue-sky"}])
        locked = [dict(case, id=str(i)) for i in range(1120)]
        header = "model,pid,j,gold,k,generated,native_tokens,state_bytes,hit\n"
        valid = "CoNAM,0,0,blue-sky,single,Blue-Sky,10,32,1\n"
        for error, rows in (
            ("duplicate", valid * 2),
            ("Invalid question index", valid.replace(",0,0,", ",0,-1,")),
            ("Target mismatch", valid.replace("blue-sky", "wrong-gold")),
            ("Retained state mismatch", valid.replace(",32,", ",8,")),
            ("Scoring disagreement", valid.replace("Blue-Sky", "red-car")),
        ):
            archive = Mock()
            archive.load.side_effect = [locked, []]
            archive.read.return_value = (header + rows).encode()
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                benchmarks(archive, None, fast_elements=8)

    def test_percentages_round_half_away_from_zero(self):
        self.assertEqual(percent(27, 48), "56.3")
        self.assertEqual(percent(-9, 144), "-6.3")

    def test_passage_resampling_preserves_strata(self):
        values = np.array([1, 1, -1, -1])
        self.assertEqual(stratified(values, [[0, 1], [2, 3]], 253, 1000), [0.0, 0.0])

    def test_memory_counts_include_both_matrices_and_recurrent_buffers(self):
        elements = 2 * 28 * 4 * 256 * 1024
        self.assertEqual(state_bytes("CoNAM", 16384, elements), 234881024)
        self.assertEqual(state_bytes("SWA1024", 4096, elements), 234881024)
        for window in (512, 1024):
            for length in (window - 1, window, window + 1):
                self.assertEqual(
                    state_bytes(f"SWA{window}", length, elements),
                    state_bytes("Full", min(window, length), elements),
                )
        self.assertEqual(state_bytes("pure", 16384, elements), 50331648 + 2359296)
        self.assertEqual(state_bytes("hybrid", 1024, elements), 1024 * 24576 + 18874368 + 1769472)

    def test_transplant_requires_both_directions(self):
        a = {"native": [1, 2], "swap3": [3, 4]}
        b = {"native": [3, 4], "swap3": [1, 2]}
        self.assertTrue(switched(a, b, "swap3"))
        b["swap3"] = [1, 5]
        self.assertFalse(switched(a, b, "swap3"))

    def test_drift_reports_row_and_cell(self):
        with self.assertRaisesRegex(ValueError, "ruler/CoNAM/2"):
            verify({"CoNAM": [1, 2]}, {"CoNAM": [1, 3]}, "ruler")
        with self.assertRaisesRegex(ValueError, "differing keys"):
            verify({"extra": 0}, {})

    def test_metadata_matches_dataset_pins(self):
        inputs = json.loads((HERE / "inputs.json").read_text())
        pins = json.loads((HERE.parents[1] / "data/conam/manifests/frozen.json").read_text())
        for name, data in json.loads((HERE / "shapes.json").read_text()).items():
            self.assertEqual(data["sha256"], pins["checkpoints"][name]["sha256"])
        for group, path in (
            ("comparators", "263_frozen_comparators/pure.gz"),
            ("evaluation", "263_frozen_comparators/locked.gz"),
            ("sources", "146_qwen3/tokenizer.json"),
        ):
            self.assertEqual(inputs[path], pins[group][path])

    def test_reference_tables_have_column_labels(self):
        tables = json.loads((HERE / "reference.json").read_text())["tables"]
        self.assertEqual(tables.keys(), COLUMNS.keys())
        for name, rows in tables.items():
            if name != "conam-configuration":
                for values in rows.values():
                    self.assertEqual(len(values), len(COLUMNS[name]))

    def test_archive_change_during_read_is_detected(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "trace.json"
            archive = Archive(path.parent, path)
            path.write_text("[1]")
            self.assertEqual(archive.load("trace.json"), [1])
            path.write_text("[2]")
            with self.assertRaisesRegex(ValueError, "changed during replay"):
                archive.load("trace.json")


@unittest.skipUnless(
    (ARCHIVE / "264_gated_delta_extrapolation/predictions.csv").exists(), "requires the private study archive"
)
class ArchiveTests(unittest.TestCase):
    def test_paper_against_saved_outputs(self):
        with TemporaryDirectory() as folder:
            output = Path(folder)
            plots = importlib.util.find_spec("matplotlib") is not None
            directory = os.environ.get("CONAM_CHECKPOINTS")
            result = reproduce(Archive(ARCHIVE, TRACE), output, Path(directory) if directory else None, plots)
            self.assertEqual(json.loads((output / "results.json").read_text()), result)
            self.assertEqual(len(result["tables"]), 9)
            self.assertEqual(len(result["figures"]["addressing"]["points"]), 34)
            for name, rows in result["tables"].items():
                with (output / f"{name}.csv").open(newline="") as stream:
                    values = list(csv.reader(stream))
                self.assertEqual(len(values), len(rows) + 1)
                self.assertTrue(all(len(x) == len(values[0]) for x in values))
            if plots:
                for name in result["figures"]:
                    self.assertTrue((output / f"{name}.pdf").read_bytes().startswith(b"%PDF"))
