"""Opt-in runner batching preserves scoring, trace ownership and durable resume."""

import gzip
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from evaluation.shared.backends import QwenBackend
from evaluation.shared.batched_generation import capture_equal_length_generation
from evaluation.shared.benchmarks import ControlledBenchmark
from evaluation.shared.contracts import Example, Prompt
from evaluation.shared.generation import capture_generation
from evaluation.shared.runner import run, plan_generation_batches
from evaluation.storage import read_results
from test_equal_length_generation import forced_answers
from test_shared_evaluation import Tokenizer
import test_taal_qwen_causal_lm


class BatchedEvaluationRunnerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        self.model = TaalQwen3ForCausalLM(
            test_taal_qwen_causal_lm.TaalQwen3CausalLMTests().config(
                num_hidden_layers=2,
                execution_precision="fp32",
                memory_pre_rmsnorm=True,
                memory_max_write_grad_norm=1.0,
                max_persistent_kv_tokens=0,
            )
        ).eval()
        for layer in self.model.model.layers:
            layer.taal.residual_gate.data.fill_(0.1)
        self.examples = [
            Example(
                f"row-{i}", Prompt(tuple([i + 2] + [2] * (6 + (i // 4)))), ("11",), {}
            )
            for i in range(6)
        ]
        self.examples.append(
            Example("singleton", Prompt(tuple([8] + [2] * 9)), ("11",), {})
        )
        self.benchmark = ControlledBenchmark()
        self.settings = {
            "do_sample": False,
            "max_new_tokens": 4,
            "eos_token_id": 39,
            "execution_block_size": 3,
        }

    def backend(self):
        return QwenBackend(
            self.model,
            Tokenizer(),
            {"checkpoint": "tiny", "tokenizer": "tiny"},
            self.settings,
        )

    def traces_close(self, actual, expected):
        if isinstance(actual, dict):
            self.assertEqual(actual.keys(), expected.keys())
            for key in actual:
                if key != "run_id":
                    self.traces_close(actual[key], expected[key])
        elif isinstance(actual, list):
            self.assertEqual(len(actual), len(expected))
            for a, b in zip(actual, expected):
                self.traces_close(a, b)
        elif isinstance(actual, float):
            self.assertAlmostEqual(actual, expected, delta=2e-5 + abs(expected) * 2e-4)
        else:
            self.assertEqual(actual, expected)

    def test_real_runner_batch_resume_singletons_EOS_and_traces(self):
        batches = []

        def serial(model, ids, settings, trace_memory):
            with forced_answers(model, [int(ids[0, 0]) % 5 + 1]):
                return capture_generation(model, ids, settings, trace_memory)

        def batched(model, prompts, **kwargs):
            batches.append(len(prompts))
            with forced_answers(model, [row[0] % 5 + 1 for row in prompts]):
                return capture_equal_length_generation(model, prompts, **kwargs)

        with (
            tempfile.TemporaryDirectory() as directory,
            redirect_stdout(io.StringIO()),
            patch("evaluation.shared.backends.capture_generation", side_effect=serial),
            patch(
                "evaluation.shared.backends.capture_equal_length_generation",
                side_effect=batched,
            ),
        ):
            root = Path(directory)
            serial_dir = root / "serial"
            batch_dir = root / "batch"
            reference = run(
                self.backend(),
                self.benchmark,
                self.examples,
                serial_dir,
                {},
                generation_batch_size=1,
            )

            def stop():
                return (
                    len(read_results(batch_dir / "predictions.jsonl", "example_id"))
                    >= 4
                )

            self.assertIsNone(
                run(
                    self.backend(),
                    self.benchmark,
                    self.examples,
                    batch_dir,
                    {},
                    generation_batch_size=4,
                    should_stop=stop,
                )
            )
            saved = read_results(batch_dir / "predictions.jsonl", "example_id")
            self.assertEqual(len(saved), 4)
            plan_path = batch_dir / "batch-plan.json"
            plan = json.loads(plan_path.read_text())
            self.assertEqual(plan[0], [f"row-{i}" for i in range(4)])
            # Simulate interruption while writing a completed batch's predictions.
            first = next(iter(saved.values()))
            (batch_dir / "predictions.jsonl").write_text(json.dumps(first) + "\n")
            actual = run(
                self.backend(),
                self.benchmark,
                self.examples,
                batch_dir,
                {},
                generation_batch_size=4,
            )
            self.assertEqual(actual, reference)
            self.assertEqual(batches, [4, 3, 2])
            self.assertEqual(json.loads(plan_path.read_text()), plan)
            predictions = read_results(batch_dir / "predictions.jsonl", "example_id")
            original = read_results(serial_dir / "predictions.jsonl", "example_id")
            for key, row in predictions.items():
                for field in (
                    "hypothesis",
                    "generated_token_ids",
                    "stop_reason",
                    "prompt_tokens",
                    "generated_tokens",
                ):
                    self.assertEqual(row[field], original[key][field])
                for artifact in row["artifacts"]:
                    expected = next(
                        a
                        for a in original[key]["artifacts"]
                        if a["kind"] == artifact["kind"]
                    )
                    if artifact["kind"] == "memory_trace":
                        with gzip.open(batch_dir / artifact["path"], "rt") as f:
                            a = json.load(f)
                        with gzip.open(serial_dir / expected["path"], "rt") as f:
                            b = json.load(f)
                        self.traces_close(a, b)
                    else:
                        self.assertEqual(
                            json.loads((batch_dir / artifact["path"]).read_text()),
                            json.loads((serial_dir / expected["path"]).read_text()),
                        )
            self.assertEqual(
                len(list(batch_dir.glob("memory_traces/episodes/*.json.gz"))), 7
            )
            with (
                patch(
                    "evaluation.shared.backends.capture_generation",
                    side_effect=AssertionError("regenerated"),
                ),
                patch(
                    "evaluation.shared.backends.capture_equal_length_generation",
                    side_effect=AssertionError("regenerated"),
                ),
            ):
                self.assertEqual(
                    run(
                        self.backend(),
                        self.benchmark,
                        self.examples,
                        batch_dir,
                        {},
                        generation_batch_size=4,
                    ),
                    reference,
                )
            with self.assertRaises(ValueError):
                run(
                    self.backend(),
                    self.benchmark,
                    self.examples,
                    batch_dir,
                    {},
                    generation_batch_size=1,
                )
            timings = [
                json.loads(line)
                for line in (batch_dir / "batch-timings.jsonl").read_text().splitlines()
            ]
            self.assertEqual([r["batch_size"] for r in timings], [4, 3, 2])
            for timing in timings:
                self.assertGreaterEqual(
                    timing["generation_and_export_seconds"],
                    timing["generation_seconds"],
                )

    def test_global_plan_reaches_beyond_old_pending_window(self):
        rows = [
            Example(str(i), Prompt(tuple([2] * (10 + i))), ("11",), {})
            for i in range(66)
        ]
        rows[65] = Example("65", rows[0].prompt, ("11",), {})
        plan = plan_generation_batches(rows, 4)
        self.assertEqual(plan[0], ["0", "65"])
        self.assertEqual(len(plan), 65)
        self.assertEqual(
            plan_generation_batches(rows, 1), [[str(i)] for i in range(66)]
        )

    def test_sampling_configuration_uses_serial_fallback(self):
        self.settings["do_sample"] = True
        with (
            tempfile.TemporaryDirectory() as directory,
            redirect_stdout(io.StringIO()),
            patch(
                "evaluation.shared.backends.capture_equal_length_generation",
                side_effect=AssertionError("must stay serial"),
            ),
        ):
            result = run(
                self.backend(),
                self.benchmark,
                self.examples[:4],
                Path(directory),
                {},
                generation_batch_size=4,
            )
            self.assertEqual(result["examples"], 4)
