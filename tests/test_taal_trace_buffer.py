import dataclasses
import math
import unittest

from jaxtyping import Float
import torch

from architectures.titans.state import NeuralMemoryState
from evaluation.taal.trace_export import TaalTraceRecorder, _LayerRecorder, _TraceBuffer
import test_taal_trace_export as trace_fixtures


class TraceBufferTests(unittest.TestCase):
    @staticmethod
    def events(recorder):
        return [[dataclasses.asdict(event) for event in events] for events in
                (recorder.writes, recorder.reads, recorder.internal_prefixes)]

    @torch.inference_mode()
    def capture(self, model, deferred, scalar_budget=262144, block_budget=1024):
        recorder = TaalTraceRecorder(model, [0, 1], 7, position_offset=11,
                                     defer_materialization=deferred,
                                     max_pending_scalars=scalar_budget,
                                     max_pending_blocks=block_budget)
        with recorder:
            output = model.prefill(torch.tensor([[1, 2, 3, 4, 5]]), execution_block_size=3,
                                   write_mask=torch.tensor([[True, False, True, True, False]]))
            for token in (6, 7):
                output = model(torch.tensor([[token]]), state=output.state, use_cache=True,
                               prepend_memory_tokens=False, memory_read_scale=0.0)
        return recorder, output

    def test_real_prefill_decode_events_match_eager_with_bounded_flushes(self):
        for chunk in (1, 4):
            with self.subTest(chunk=chunk):
                torch.manual_seed(931)
                model = trace_fixtures.TaalTraceExportTests.model(chunk)
                eager, expected_output = self.capture(model, False)
                expected = self.events(eager)
                for scalars, blocks in ((262144, 1024), (60, 1024), (262144, 1)):
                    actual, output = self.capture(model, True, scalars, blocks)
                    torch.testing.assert_close(output.logits, expected_output.logits, atol=0, rtol=0)
                    self.assertEqual(self.events(actual), expected)
                    self.assertEqual(self.events(actual), expected)
                    self.assertEqual(actual.buffer_stats['pending_scalars'], 0)
                    self.assertLessEqual(actual.buffer_stats['peak_pending_blocks'], blocks)
                    # Largest call: three text + two internal tokens, seven write
                    # scalars each, six read scalars, gate and prefix summaries.
                    self.assertLessEqual(actual.buffer_stats['peak_pending_scalars'], max(scalars, 43))

    def test_buffer_holds_only_owned_detached_scalar_summaries(self):
        buffer = _TraceBuffer(True, 100, 10)
        recorder = _LayerRecorder(0, 4, 1, buffer)
        weight: Float[torch.Tensor, "1 2 2"] = torch.ones(1, 2, 2, requires_grad=True)
        state = NeuralMemoryState({'w': weight}, {'w': torch.zeros_like(weight)})
        gate: Float[torch.Tensor, ""] = torch.tensor(0.7, requires_grad=True)
        incoming: Float[torch.Tensor, "1 1 2"] = torch.ones(1, 1, 2, requires_grad=True)
        recorder.begin_call(text_length=1, persistent_count=0)
        recorder.record_write(state, {'w': torch.ones(1, 1, 2, 2)}, state,
                              torch.ones(1, 1, dtype=torch.bool), torch.ones(1, 1))
        recorder.record_reads(incoming, incoming * 2, 1.0, gate)
        self.assertEqual(len(buffer.blocks), 1)
        summary = buffer.blocks[0].values
        self.assertEqual(summary.ndim, 1)
        self.assertEqual(summary.numel(), 10)
        self.assertFalse(summary.requires_grad)
        self.assertIsNone(summary.grad_fn)
        self.assertEqual(recorder._pending_writes, [])
        with torch.no_grad():
            incoming.fill_(99)
            gate.fill_(99)
            weight.fill_(99)
        reads = recorder.reads
        self.assertAlmostEqual(reads[0].residual_gate, 0.7, places=6)
        self.assertAlmostEqual(reads[0].incoming_norm, math.sqrt(2), places=6)
        self.assertEqual(reads[0].relative_injection, 2)
        self.assertEqual(buffer.scalar_count, 0)

    @torch.inference_mode()
    def test_materialize_mid_trace_and_on_exception_preserves_completed_calls(self):
        model = trace_fixtures.TaalTraceExportTests.model()
        recorder = TaalTraceRecorder(model, [0, 1], 3)
        with self.assertRaisesRegex(RuntimeError, 'intentional'):
            with recorder:
                output = model.prefill(torch.tensor([[1, 2]]))
                self.assertGreater(recorder.buffer_stats['pending_blocks'], 0)
                self.assertEqual(len(recorder.reads), 4)
                model(torch.tensor([[3]]), state=output.state, use_cache=True,
                      prepend_memory_tokens=False)
                raise RuntimeError('intentional')
        self.assertEqual([event.position for event in recorder.reads], [0, 1, 2, 0, 1, 2])
        self.assertEqual(len(recorder.internal_prefixes), 2)
        self.assertTrue(all(layer.taal.trace_observer is None for layer in model.model.layers))

    def test_nonfinite_observations_are_preserved(self):
        buffer = _TraceBuffer(True, 100, 10)
        recorder = _LayerRecorder(0, 0, 1, buffer)
        state = NeuralMemoryState({'w': torch.ones(1, 2, 2)}, {'w': torch.zeros(1, 2, 2)})
        recorder.begin_call(text_length=1, persistent_count=0)
        recorder.record_write(state, {'w': torch.full((1, 1, 2, 2), float('nan'))}, state,
                              torch.ones(1, 1, dtype=torch.bool), torch.ones(1, 1))
        recorder.record_reads(torch.ones(1, 1, 2), torch.full((1, 1, 2), float('inf')),
                              1.0, torch.tensor(float('nan')))
        self.assertTrue(math.isnan(recorder.writes[0].proposed_write_norm))
        self.assertTrue(math.isnan(recorder.reads[0].residual_gate))
        self.assertTrue(math.isinf(recorder.reads[0].injected_norm))


if __name__ == '__main__':
    unittest.main()
