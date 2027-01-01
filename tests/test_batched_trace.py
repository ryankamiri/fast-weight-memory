from dataclasses import asdict
import math
import unittest

from jaxtyping import Bool, Float
import torch

from evaluation.taal.batched_trace import BatchedTaalTraceRecorder
from evaluation.taal.trace_export import TaalTraceRecorder
import test_taal_trace_export as fixtures


class BatchedTraceTests(unittest.TestCase):
    def assert_events_close(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for left, right in zip(actual, expected, strict=True):
            left, right = asdict(left), asdict(right)
            self.assertEqual(left.keys(), right.keys())
            for key in left:
                if isinstance(left[key], float) and math.isfinite(left[key]):
                    self.assertAlmostEqual(left[key], right[key], delta=1e-5 + abs(right[key]) * 1e-4)
                else:
                    self.assertEqual(left[key], right[key])

    @torch.inference_mode()
    def test_actual_batched_layer_traces_match_independent_lanes_and_stop_after_eos(self):
        for chunk in (1, 4):
            torch.manual_seed(91)
            model = fixtures.TaalTraceExportTests.model(chunk)
            prefix: Float[torch.Tensor, "2 5 16"] = torch.randn(2, 5, 16)
            continuation: Float[torch.Tensor, "2 2 16"] = torch.randn(2, 2, 16)
            mask: Bool[torch.Tensor, "2 5"] = torch.tensor(
                [[True, False, True, True, False], [False, True, True, False, True]]
            )
            recorder = BatchedTaalTraceRecorder(model, [0, 1], 2, position_offset=9,
                                               max_pending_blocks=1)
            with recorder:
                states = []
                for layer in model.model.layers:
                    _, state = layer.taal(prefix, write_mask=mask)
                    states.append(state)
                for step in range(2):
                    for index, layer in enumerate(model.model.layers):
                        _, states[index] = layer.taal(continuation[:, step:step + 1], state=states[index],
                                                      memory_read_scale=0.0, prepend_memory_tokens=False)
                    if step == 0:
                        recorder.finish_lane(0)
            for lane, count in ((0, 6), (1, 7)):
                expected = TaalTraceRecorder(model, [0, 1], count, position_offset=9)
                with expected:
                    states = []
                    for layer in model.model.layers:
                        _, state = layer.taal(prefix[lane:lane + 1], write_mask=mask[lane:lane + 1])
                        states.append(state)
                    for step in range(count - 5):
                        for index, layer in enumerate(model.model.layers):
                            _, states[index] = layer.taal(continuation[lane:lane + 1, step:step + 1],
                                state=states[index], memory_read_scale=0.0, prepend_memory_tokens=False)
                actual = recorder.lanes[lane]
                self.assertEqual(actual.token_count, count)
                self.assert_events_close(actual.writes, expected.writes)
                self.assert_events_close(actual.reads, expected.reads)
                self.assert_events_close(actual.internal_prefixes, expected.internal_prefixes)
                self.assertEqual(max(event.position for event in actual.reads), 9 + count - 1)
            self.assertEqual(recorder.buffer.scalar_count, 0)
            self.assertTrue(all(layer.taal.trace_observer is None for layer in model.model.layers))

    def test_rejects_mid_call_finish_and_cleans_up_exception(self):
        model = fixtures.TaalTraceExportTests.model()
        recorder = BatchedTaalTraceRecorder(model, [0], 2)
        with self.assertRaisesRegex(RuntimeError, 'during a model call'):
            with recorder:
                recorder.observers[0].begin_call(1, 0)
                recorder.finish_lane(0)
        self.assertIsNone(model.model.layers[0].taal.trace_observer)
        self.assertIsNone(model.model.layers[0].taal.neural_memory.trace_observer)

    def test_attaching_does_not_overwrite_an_existing_observer(self):
        model = fixtures.TaalTraceExportTests.model()
        sentinel = object()
        model.model.layers[1].taal.trace_observer = sentinel
        with self.assertRaisesRegex(RuntimeError, 'already attached'):
            with BatchedTaalTraceRecorder(model, [0, 1], 2):
                pass
        self.assertIsNone(model.model.layers[0].taal.trace_observer)
        self.assertIs(model.model.layers[1].taal.trace_observer, sentinel)
