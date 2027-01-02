from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import torch

from evaluation.taal.trace_export import TaalTraceRecorder
from scripts.modal_trace_buffer_smoke import capture
from scripts.trace_reference_legacy import TaalTraceRecorder as OriginalRecorder
from tests import test_taal_trace_export as trace_fixtures


class TraceBufferSmokeTests(unittest.TestCase):
    def test_real_capture_exports_identical_original_and_deferred_traces(self):
        class Tokenizer:
            def encode(self, text, add_special_tokens=False):
                return [3, 4, 5]

            def decode(self, ids, **kwargs):
                return str(ids[0])

        torch.manual_seed(451)
        model = trace_fixtures.TaalTraceExportTests.model()
        row = {'example_id': 'fixed-row', 'prompt_input_ids': [1, 2, 3, 4, 5]}
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            original = capture(model, Tokenizer(), row, OriginalRecorder, root / 'original')
            deferred = capture(model, Tokenizer(), row, TaalTraceRecorder, root / 'deferred')
            self.assertEqual(original['trace'], deferred['trace'])
            self.assertEqual(len(original['logits']), 9)
            for left, right in zip(original['logits'], deferred['logits'], strict=True):
                torch.testing.assert_close(left, right, atol=0, rtol=0)
            self.assertGreater(deferred['generation_materialization_export_seconds'],
                               deferred['generation_seconds'])
            self.assertEqual(deferred['buffer']['pending_blocks'], 0)
            self.assertEqual(len(list(root.rglob('*.gz'))), 2)
