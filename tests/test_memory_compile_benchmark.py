"""CPU checks for the isolated CUDA compilation/parity diagnostic."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from scripts.modal_memory_benchmark import (
    CASES, benchmark_config, compare_updates, initial_write_norm,
    make_inputs, make_memory, measure_update, optimizer_for, run_benchmark,
)


class MemoryCompileBenchmarkTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_actual_memory_dimensions_and_active_zero_clipping_cases(self):
        config = benchmark_config()
        self.assertEqual(config["memory"]["dim"], 128)
        self.assertEqual(config["memory"]["depth"], 2)
        self.assertEqual(config["memory"]["chunk_size"], 1)
        self.assertEqual(config["memory"]["max_write_grad_norm"], 1.0)
        for case in CASES:
            memory = make_memory(case, torch.device("cpu"))
            first = make_inputs(case, 4, torch.device("cpu"), 100)
            second = make_inputs(case, 4, torch.device("cpu"), 100)
            for name in first:
                torch.testing.assert_close(first[name], second[name], atol=0, rtol=0)
            norm = initial_write_norm(memory, first)
            if case == "learned-controls-active-clip":
                self.assertGreater(norm, 1)
            elif case == "masked-writes":
                self.assertEqual(norm, 0)
            else:
                self.assertLess(norm, 1)

    def test_compares_small_adam_updates_relatively_and_rejects_nonfinite(self):
        expected = {"parameter_update/W": torch.tensor([1e-5])}
        actual = {"parameter_update/W": torch.tensor([1.1e-5])}
        result = compare_updates(expected, actual)
        self.assertFalse(result["passed"])
        self.assertEqual(result["failed_tensors"], ["parameter_update/W"])
        self.assertTrue(compare_updates(expected, expected)["passed"])
        self.assertFalse(compare_updates(expected, {"parameter_update/W": torch.tensor([float("nan")])})["passed"])
        with self.assertRaisesRegex(ValueError, "tensor set"):
            compare_updates(expected, {})

    def test_update_captures_state_input_gradients_and_optimizer_moments(self):
        memory = make_memory("initial-controls", torch.device("cpu"))
        tensors = make_inputs("initial-controls", 4, torch.device("cpu"), 100)
        result = measure_update(memory, memory._process_chunk, tensors, optimizer_for(memory), True)
        captured = result["tensors"]
        self.assertEqual(captured["outputs"].shape, (1, 4, 128))
        self.assertIn("fast_weights/layers.0.weight", captured)
        self.assertIn("momentum/layers.1.weight", captured)
        self.assertIn("input_gradients/inputs", captured)
        self.assertIn("parameter_gradients/forget_projection.weight", captured)
        self.assertIn("optimizer/memory_mlp.layers.0.weight/exp_avg", captured)
        self.assertGreater(result["timing"]["training_seconds"], 0)

    def test_fullgraph_recurrence_records_multiple_adam_updates_and_differences(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            result = run_benchmark(torch.device("cpu"), root, backend="aot_eager",
                                   lengths=(2, 4), updates=2, repeats=1, warmup=1)
            self.assertTrue(result["complete"])
            self.assertEqual(result["all_parity_passed"], all(row["passed"] for row in result["parity"]))
            self.assertTrue(all(row["passed"] for row in result["parity"] if row["case"] == "initial-controls"))
            self.assertEqual(len(result["parity"]), len(CASES) * 2 * 2)
            self.assertEqual({row["sequence_tokens"] for row in result["parity"]}, {2, 4})
            self.assertEqual(len(result["performance"]), 2)
            self.assertTrue(all("compile_counters_after" in row for row in result["parity"]))
            self.assertEqual(json.loads((root / "summary.json").read_text())["configuration"]["compiler"]["backend"], "aot_eager")
            self.assertEqual(len((root / "parity.jsonl").read_text().splitlines()), 12)
            self.assertEqual(len((root / "performance.jsonl").read_text().splitlines()), 2)
            for record in result["parity"]:
                if not record["passed"]:
                    artifact = root / f"failed-{record['case']}-s{record['sequence_tokens']}-update-{record['update']}.pt"
                    self.assertTrue(artifact.is_file())


if __name__ == "__main__":
    unittest.main()
