"""Timing scope, bounded sampling, and failure-safe durable instrumentation."""

import copy
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from architectures.taal.qwen.configuration import TaalQwen3Config
from training.checkpoints import ModelCheckpoints
from training.config import TrainingConfig
from training.engine import Progress, train
from training.taal_timing import training_timing
from test_training import TinyLoader, TinyModel, batch


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


class DurableTimingTests(unittest.TestCase):
    def test_checkpoint_breakdown_is_durable_and_keeps_hashes_valid(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = TrainingConfig()
            config.checkpoints.output_dir = directory
            config.checkpoints.save_training_state = True
            model = SimpleNamespace(save_pretrained=lambda path, **kwargs: (path / "weights.bin").write_bytes(b"weights"))
            state = SimpleNamespace(capture=lambda *args: {"optimizer": {"step": 17}})
            saves = ModelCheckpoints(config, "timed", state, sync_directory=root)
            with (
                patch.dict(os.environ, {"TAAL_TIMING_LOG": str(root / "memory.jsonl")}),
                patch("training.checkpoints.subprocess.run") as sync,
                redirect_stdout(io.StringIO()),
            ):
                saves.save(model, Progress(step=17), "recovery")
            sync.assert_called_once_with(["sync", str(root)], check=True)
            row = records(saves.directory / "timings.jsonl")[0]
            self.assertEqual((row["step"], row["status"], row["checkpoint"]), (17, "completed", "recovery"))
            components = [row[name + "_wall_s"] for name in ("serialization", "hashing", "volume_sync")]
            self.assertTrue(all(value >= 0 for value in components))
            self.assertGreaterEqual(row["wall_s"], sum(components))
            from training.checkpoint_storage import checkpoint_metadata
            metadata = checkpoint_metadata(saves.directory / "recovery")
            self.assertEqual(metadata["progress"]["step"], 17)

    def test_failed_save_records_its_stage_without_hiding_original_error(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = TrainingConfig()
            config.checkpoints.output_dir = directory
            saves = ModelCheckpoints(config, "failed")
            failure = OSError("original serialization error")
            model = SimpleNamespace(save_pretrained=lambda *args, **kwargs: None)
            with (
                patch.dict(os.environ, {"TAAL_TIMING_LOG": str(root / "memory.jsonl")}),
                patch.object(model, "save_pretrained", side_effect=failure),
                redirect_stdout(io.StringIO()),
            ):
                with self.assertRaises(OSError) as caught:
                    saves.save(model, Progress(step=3), "recovery")
            self.assertIs(caught.exception, failure)
            row = records(saves.directory / "timings.jsonl")[0]
            self.assertEqual(row["failed_stage"], "serialization")
            self.assertEqual(row["error"], str(failure))
            self.assertEqual(row["status"], "failed")

            with (
                patch("training.taal_timing.append_result", side_effect=OSError("timing disk full")),
                patch("training.taal_timing.print"),
            ):
                with self.assertRaises(OSError) as caught:
                    with training_timing({"kind": "failure"}, root / "unwritable.jsonl"):
                        raise failure
                self.assertIs(caught.exception, failure)
                with training_timing({"kind": "success"}, root / "unwritable.jsonl"):
                    pass

    def test_update_time_excludes_probe_and_checkpoint_but_total_includes_them(self):
        clock = [0.0]
        model = TinyModel()
        original_forward = model.forward

        def forward(*args, **kwargs):
            clock[0] += 2
            return original_forward(*args, **kwargs)

        def evaluate(*args):
            clock[0] += 7
            return {"val/loss": 1.0}

        def checkpoint(*args):
            clock[0] += 5

        config = TrainingConfig()
        config.training.max_steps = 2
        config.training.gradient_accumulation_steps = 1
        config.training.log_every_steps = 1
        config.training.eval_every_steps = 1
        metrics = []
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "timings.jsonl"
            with (
                patch.dict(os.environ, {"TAAL_TIMING_LOG": str(path), "TAAL_TIMING_STEPS": ""}),
                patch("training.engine.time.perf_counter", side_effect=lambda: clock[0]),
                patch.object(model, "forward", side_effect=forward),
                redirect_stdout(io.StringIO()),
            ):
                train(model, TinyLoader([batch(1)]), None, optimizer, scheduler, config,
                      torch.device("cpu"), metrics.append, lambda: False,
                      evaluate=evaluate, on_update=checkpoint)
            updates = [row for row in metrics if "train/tokens_per_second" in row]
            self.assertEqual([row["timing/update_wall_s_excluding_probes_checkpoints"] for row in updates], [2, 2])
            self.assertEqual([row["timing/loop_elapsed_wall_s"] for row in updates], [2, 16])
            probes = [row for row in records(path) if row["kind"] == "training_probe"]
            self.assertEqual([(row["step"], row["wall_s"]) for row in probes], [(1, 7), (2, 7)])
            loop = records(path)[-1]
            self.assertEqual((loop["starting_step"], loop["ending_step"], loop["wall_s"]), (0, 2, 28))

    def test_warm_samples_are_once_per_step_and_preserve_real_taal_training(self):
        torch.manual_seed(12)
        model_config = TaalQwen3Config(
            vocab_size=16, hidden_size=8, intermediate_size=16,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
            head_dim=4, working_memory_size=4, max_persistent_kv_tokens=0,
            memory_dim=4, memory_depth=2, memory_conv_kernel_size=2,
            memory_chunk_size=1, num_persistent_tokens=1,
        )
        model_config._attn_implementation = "sdpa"
        reference = TaalQwen3ForCausalLM(model_config)
        observed = copy.deepcopy(reference)
        config = TrainingConfig()
        config.training.max_steps = 3
        config.training.gradient_accumulation_steps = 2
        config.training.eval_every_steps = 100
        config.training.eval_at_end = False
        config.checkpoints.save_steps = []
        with TemporaryDirectory() as directory:
            path = Path(directory) / "timings.jsonl"
            for model, enabled in ((reference, False), (observed, True)):
                optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
                scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1)
                with (
                    patch.dict(os.environ, {
                        "TAAL_TIMING_FIRST_BATCH": "1" if enabled else "0",
                        "TAAL_TIMING_STEPS": "0,1" if enabled else "",
                        "TAAL_TIMING_LOG": str(path) if enabled else "",
                        "TAAL_KERNEL_SAMPLE": "0",
                    }),
                    redirect_stdout(io.StringIO()),
                ):
                    train(model, TinyLoader([batch(1, length=3), batch(2, length=4)]), None,
                          optimizer, scheduler, config, torch.device("cpu"), lambda _: None, lambda: False)
            for name, expected in reference.state_dict().items():
                torch.testing.assert_close(observed.state_dict()[name], expected, atol=0, rtol=0)
            forwards = [row for row in records(path) if "microbatch_forward" in row["kind"]]
            backwards = [row for row in records(path) if "microbatch_backward" in row["kind"]]
            self.assertEqual([row["optimizer_step_before"] for row in forwards], [0, 1])
            self.assertEqual([row["optimizer_step_before"] for row in backwards], [0, 1])
            for forward, backward in zip(forwards, backwards):
                for key in ("sequence_tokens", "batch_size", "examples_seen_including_current", "sample_reason"):
                    self.assertEqual(forward[key], backward[key])
                self.assertIsNone(backward["peak_reserved_gib"])
            self.assertTrue(all(not layer.taal._forward_hooks for layer in observed.model.layers))

    def test_failed_probe_is_logged_and_original_exception_reaches_caller(self):
        config = TrainingConfig()
        config.training.max_steps = 1
        config.training.gradient_accumulation_steps = 1
        config.training.eval_every_steps = 1
        model = TinyModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1)
        failure = RuntimeError("bad probe")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "timings.jsonl"
            with (
                patch.dict(os.environ, {"TAAL_TIMING_LOG": str(path), "TAAL_TIMING_STEPS": ""}),
                redirect_stdout(io.StringIO()),
            ):
                with self.assertRaises(RuntimeError) as caught:
                    train(model, TinyLoader([batch(1)]), None, optimizer, scheduler, config,
                          torch.device("cpu"), lambda _: None, lambda: False,
                          evaluate=unittest.mock.Mock(side_effect=failure))
            self.assertIs(caught.exception, failure)
            self.assertEqual([(row["kind"], row["status"]) for row in records(path)],
                             [("training_probe", "failed"), ("training_loop", "failed")])

    def test_exit_codes_distinguish_safe_resume_from_failure(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "timings.jsonl"
            with redirect_stdout(io.StringIO()):
                for code in (75, 1):
                    with self.assertRaises(SystemExit) as caught:
                        with training_timing({"kind": "exit", "code": code}, path):
                            raise SystemExit(code)
                    self.assertEqual(caught.exception.code, code)
            self.assertEqual([row["status"] for row in records(path)], ["interrupted", "failed"])


if __name__ == "__main__":
    unittest.main()
