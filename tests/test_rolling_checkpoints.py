"""Rolling retention, atomic recovery and exact restart after interrupted updates."""

from dataclasses import asdict
import json
from pathlib import Path
import signal
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from jaxtyping import UInt8
import torch

from evaluation.storage import file_sha256
from training.checkpoint_storage import checkpoint_metadata, copy_checkpoint, recover_replacement, resume_checkpoint
from training.checkpoints import ModelCheckpoints
from training.config import load_config
from training.engine import Progress, train
from training.resume import TrainingState
from test_acquisition_training import RECIPE, reset_rng, tiny_training


class RollingCheckpointTests(unittest.TestCase):
    def config(self, directory):
        config = load_config(RECIPE)
        config.checkpoints.output_dir = directory
        config.training.max_steps = 4
        config.training.gradient_accumulation_steps = 2
        config.training.eval_every_steps = 100
        config.training.eval_at_end = False
        config.checkpoints.save_steps = []
        return config

    def test_only_three_roles_and_full_validation_best_survives_quick_probe(self):
        with TemporaryDirectory() as directory:
            config = self.config(directory)
            config.checkpoints.save_steps = [2]
            model, loader, optimizer, scheduler = tiny_training(config)
            state = TrainingState(optimizer, scheduler, loader)
            saves = ModelCheckpoints(config, "rolling", state, retention="rolling")
            progress = Progress(step=1)
            saves.save(model, progress, "current", reason="periodic recovery")
            metric = config.checkpoints.selection_metric
            saves.on_validation(model, progress, {metric: 0.25, "val/loss": 2.0})
            progress.step = 2
            saves.on_validation(model, progress, {metric: 0.5, "val/loss": 1.5})
            saves.save_final(model, progress, "epoch_boundary")
            copy_checkpoint(saves.directory / "final", saves.directory / "best",
                            {"selection_scope": "full_epoch_validation", "selection_value": 0.2})
            before = file_sha256(saves.directory / "best/training_metadata.json")
            saves.on_validation(model, Progress(step=3), {metric: 1.0, "val/loss": 0.1})
            self.assertEqual(file_sha256(saves.directory / "best/training_metadata.json"), before)
            self.assertEqual({path.name for path in saves.directory.iterdir()}, {"current", "best", "final"})
            self.assertEqual(checkpoint_metadata(saves.directory / "current")["progress"]["step"], 2)
            self.assertEqual(resume_checkpoint(saves.directory), saves.directory / "final")
            with self.assertRaisesRegex(ValueError, "only permits"):
                saves.save(model, progress, "step-2")

    def test_failed_replacement_preserves_old_current_and_recovers_interrupted_rename(self):
        with TemporaryDirectory() as directory:
            config = self.config(directory)
            model, loader, optimizer, scheduler = tiny_training(config)
            state = TrainingState(optimizer, scheduler, loader)
            saves = ModelCheckpoints(config, "rolling", state, retention="rolling")
            saves.save(model, Progress(step=1), "current")
            current = saves.directory / "current"
            old_hash = file_sha256(current / "weights.pt")
            with patch.object(model, "save_pretrained", side_effect=OSError("disk full")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    saves.save(model, Progress(step=2), "current")
            self.assertEqual(file_sha256(current / "weights.pt"), old_hash)
            self.assertEqual(checkpoint_metadata(current)["progress"]["step"], 1)
            current.rename(saves.directory / ".current-previous")
            recover_replacement(current)
            self.assertEqual(resume_checkpoint(saves.directory), current)
            with patch("training.checkpoint_storage.shutil.copytree", side_effect=OSError("copy failed")):
                with self.assertRaisesRegex(OSError, "copy failed"):
                    copy_checkpoint(current, saves.directory / "final")
            self.assertFalse((saves.directory / "final").exists())
            self.assertEqual(file_sha256(current / "weights.pt"), old_hash)

    def test_copy_integrity_sync_failure_keeps_previous_snapshot_recoverable(self):
        with TemporaryDirectory() as directory:
            config = self.config(directory)
            model, loader, optimizer, scheduler = tiny_training(config)
            state = TrainingState(optimizer, scheduler, loader)
            saves = ModelCheckpoints(config, "rolling", state, retention="rolling")
            saves.save(model, Progress(step=1), "final")
            saves.save(model, Progress(step=2), "current")
            with patch("training.checkpoint_storage.subprocess.run", side_effect=OSError("sync failed")):
                with self.assertRaisesRegex(OSError, "sync failed"):
                    copy_checkpoint(saves.directory / "current", saves.directory / "final", sync_directory="/artifacts")
            backup = saves.directory / ".final-previous"
            self.assertEqual(checkpoint_metadata(backup)["progress"]["step"], 1)
            recover_replacement(saves.directory / "final")
            self.assertEqual(checkpoint_metadata(saves.directory / "final")["progress"]["step"], 2)
            (saves.directory / "current/weights.pt").write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "checksum"):
                copy_checkpoint(saves.directory / "current", saves.directory / "final")
            self.assertEqual(checkpoint_metadata(saves.directory / "final")["progress"]["step"], 2)

    def test_partial_optimizer_failure_never_serializes_damaged_parameters(self):
        with TemporaryDirectory() as directory:
            config = self.config(directory)
            model, loader, optimizer, scheduler = tiny_training(config)
            state = TrainingState(optimizer, scheduler, loader)
            saves = ModelCheckpoints(config, "rolling", state, retention="rolling")
            progress = Progress()
            saves.save(model, progress, "current", reason="initial recovery")
            original = file_sha256(saves.directory / "current/weights.pt")

            def failed_step():
                with torch.no_grad():
                    model.weight.add_(10)
                raise RuntimeError("partial optimizer mutation")

            with patch.object(optimizer, "step", side_effect=failed_step):
                with self.assertRaisesRegex(RuntimeError, "partial optimizer mutation"):
                    train(model, loader, [], optimizer, scheduler, config, torch.device("cpu"),
                          lambda _: None, lambda: False, progress=progress, training_state=state)
            self.assertFalse(state.safe_to_save)
            with patch.object(model, "save_pretrained", side_effect=AssertionError("must not touch GPU state")) as serialize:
                receipt = saves.save_after_failure(model, progress)
            serialize.assert_not_called()
            self.assertFalse(receipt["saved_latest_in_memory"])
            self.assertEqual(receipt["recovered_step"], 0)
            self.assertEqual(file_sha256(saves.directory / "final/weights.pt"), original)

    def test_recoverable_failures_and_sigterm_preserve_exact_optimizer_rng_and_data(self):
        for interruption in ("forward", "backward", "logging", "sigterm"):
            with self.subTest(interruption=interruption), TemporaryDirectory() as directory:
                config = self.config(directory)
                reset_rng()
                reference, full_loader, full_optimizer, full_scheduler = tiny_training(config)
                expected = train(reference, full_loader, [], full_optimizer, full_scheduler, config,
                                 torch.device("cpu"), lambda _: None, lambda: False)
                expected_rng: UInt8[torch.Tensor, "N_rng"] = torch.get_rng_state()
                reset_rng()
                model, loader, optimizer, scheduler = tiny_training(config)
                state = TrainingState(optimizer, scheduler, loader)
                saves = ModelCheckpoints(config, "rolling", state, retention="rolling")
                progress = Progress()
                stopped = Event()
                original_forward = model.forward

                def forward(*args, **kwargs):
                    result = original_forward(*args, **kwargs)
                    if len(model.calls) == 3:
                        if interruption == "forward":
                            raise RuntimeError("recoverable forward failure")
                        if interruption == "backward":
                            def fail_backward(gradient):
                                raise RuntimeError("recoverable backward failure")
                            result.loss.register_hook(fail_backward)
                        if interruption == "sigterm":
                            signal.raise_signal(signal.SIGTERM)
                    return result

                def log(metrics):
                    if interruption == "logging" and metrics.get("train/step") == 1:
                        raise RuntimeError("recoverable logging failure")

                previous_signal = signal.signal(signal.SIGTERM, lambda signum, frame: stopped.set())
                try:
                    with patch.object(model, "forward", side_effect=forward):
                        if interruption == "sigterm":
                            train(model, loader, [], optimizer, scheduler, config, torch.device("cpu"),
                                  log, stopped.is_set, progress=progress, training_state=state)
                        else:
                            with self.assertRaisesRegex(RuntimeError, "recoverable"):
                                train(model, loader, [], optimizer, scheduler, config, torch.device("cpu"),
                                      log, stopped.is_set, progress=progress, training_state=state)
                finally:
                    signal.signal(signal.SIGTERM, previous_signal)
                self.assertTrue(state.safe_to_save)
                self.assertEqual((progress.step, progress.examples_seen, loader.dataset.cursor), (1, 2, 2))
                if interruption == "sigterm":
                    saves.save_final(model, progress, "signal")
                else:
                    receipt = saves.save_after_failure(model, progress)
                    self.assertTrue(receipt["saved_latest_in_memory"])
                    self.assertEqual(receipt["recovered_step"], 1)
                source = resume_checkpoint(saves.directory)
                restored, restored_loader, restored_optimizer, restored_scheduler = tiny_training(config)
                restored.load_state_dict(torch.load(source / "weights.pt", weights_only=True))
                resumed_progress = Progress()
                resumed_state = TrainingState(restored_optimizer, restored_scheduler, restored_loader)
                resumed_state.restore(source, config, restored, resumed_progress,
                                      ModelCheckpoints(config, "resumed", resumed_state, retention="rolling"))
                train(restored, restored_loader, [], restored_optimizer, restored_scheduler, config,
                      torch.device("cpu"), lambda _: None, lambda: False, progress=resumed_progress,
                      training_state=resumed_state)
                torch.testing.assert_close(restored.weight, reference.weight, atol=0, rtol=0)
                torch.testing.assert_close(torch.get_rng_state(), expected_rng, atol=0, rtol=0)
                self.assertEqual(asdict(resumed_progress), asdict(expected))
                self.assertEqual(restored_loader.dataset.state_dict(), full_loader.dataset.state_dict())
                self.assertEqual(restored_scheduler.state_dict(), full_scheduler.state_dict())
                for name, value in full_optimizer.state_dict()["state"][0].items():
                    torch.testing.assert_close(restored_optimizer.state_dict()["state"][0][name], value, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
