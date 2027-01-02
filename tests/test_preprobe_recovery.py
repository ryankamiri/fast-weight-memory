"""Recover completed updates when an expensive validation loses its process."""

from contextlib import contextmanager
from dataclasses import asdict
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from jaxtyping import UInt8
import torch

from training.checkpoint_storage import checkpoint_metadata, preserve_durable_final, resume_checkpoint
from training.checkpoints import ModelCheckpoints
from training.config import load_config
from training.engine import Progress, train
from training.resume import TrainingState
from test_acquisition_training import RECIPE, reset_rng, tiny_training


@contextmanager
def mock_volume():
    """Exercise both durability paths without importing the optional Modal SDK."""
    modal = Mock(spec=["Volume"])
    with patch.dict("sys.modules", {"modal": modal}):
        yield modal.Volume.from_name


class PreprobeRecoveryTests(unittest.TestCase):
    def test_failure_recovery_retries_remote_commit_for_existing_final(self):
        with TemporaryDirectory() as directory:
            config = load_config(RECIPE)
            config.checkpoints.output_dir = directory
            model, loader, optimizer, scheduler = tiny_training(config)
            saves = ModelCheckpoints(config, "final", TrainingState(optimizer, scheduler, loader), retention="rolling")
            saves.save(model, Progress(step=2), "final")
            with mock_volume() as volume:
                receipt = preserve_durable_final(saves.directory, modal_volume="test-checkpoints")
                volume.return_value.commit.assert_called_once_with()
                self.assertEqual(receipt["recovered_step"], 2)

    def test_elapsed_recovery_keeps_step_cadence_and_failed_save_does_not_reset_clock(self):
        with TemporaryDirectory() as directory:
            config = load_config(RECIPE)
            config.checkpoints.output_dir = directory
            model, loader, optimizer, scheduler = tiny_training(config)
            state = TrainingState(optimizer, scheduler, loader)
            with patch("training.checkpoints.time.monotonic", return_value=0) as clock:
                saves = ModelCheckpoints(config, "timed", state, retention="rolling",
                                         recovery_every_steps=50, recovery_every_seconds=300)
                saves.save(model, Progress(), "current", reason="initial recovery")
                clock.return_value = 299
                saves.on_update(model, Progress(step=1))
                self.assertEqual(checkpoint_metadata(saves.directory / "current")["progress"]["step"], 0)
                clock.return_value = 301
                saves.on_update(model, Progress(step=2))
                metadata = checkpoint_metadata(saves.directory / "current")
                self.assertEqual((metadata["progress"]["step"], metadata["reason"]), (2, "elapsed-time recovery"))
                clock.return_value = 302
                saves.on_update(model, Progress(step=50))
                metadata = checkpoint_metadata(saves.directory / "current")
                self.assertEqual((metadata["progress"]["step"], metadata["reason"]), (50, "periodic recovery"))
                clock.return_value = 603
                with patch.object(model, "save_pretrained", side_effect=OSError("disk full")):
                    with self.assertRaisesRegex(OSError, "disk full"):
                        saves.on_update(model, Progress(step=51))
                self.assertEqual(saves.last_saved_monotonic, 302)
                self.assertEqual(checkpoint_metadata(saves.directory / "current")["progress"]["step"], 50)
                saves.on_update(model, Progress(step=51))
                self.assertEqual(checkpoint_metadata(saves.directory / "current")["progress"]["step"], 51)

    def test_remote_commit_failure_retains_old_checkpoint_until_recovery(self):
        with TemporaryDirectory() as directory:
            config = load_config(RECIPE)
            config.checkpoints.output_dir = directory
            model, loader, optimizer, scheduler = tiny_training(config)
            state = TrainingState(optimizer, scheduler, loader)
            saves = ModelCheckpoints(config, "remote", state, retention="rolling")
            saves.save(model, Progress(step=1), "current")
            saves.modal_volume = "test-checkpoints"
            backup = saves.directory / ".current-previous"

            def commit_failed():
                self.assertEqual(checkpoint_metadata(backup)["progress"]["step"], 1)
                self.assertEqual(checkpoint_metadata(saves.directory / "current")["progress"]["step"], 2)
                raise OSError("remote commit interrupted")

            with mock_volume() as volume:
                volume.return_value.commit.side_effect = commit_failed
                with self.assertRaisesRegex(OSError, "remote commit interrupted"):
                    saves.save(model, Progress(step=2), "current")
                volume.assert_called_once_with("test-checkpoints")
            self.assertTrue(backup.exists())
            # Simulate loss of the uncommitted new contents after process death.
            (saves.directory / "current/weights.pt").write_bytes(b"incomplete remote upload")
            source = resume_checkpoint(saves.directory)
            self.assertEqual(checkpoint_metadata(source)["progress"]["step"], 1)
            with mock_volume() as volume:
                saves.save(model, Progress(step=2), "current")
                volume.return_value.commit.assert_called_once_with()
            self.assertFalse(backup.exists())
            self.assertEqual(checkpoint_metadata(saves.directory / "current")["progress"]["step"], 2)

    def test_interrupted_probe_restores_completed_update_without_final_save(self):
        with TemporaryDirectory() as directory:
            config = load_config(RECIPE)
            config.checkpoints.output_dir = directory
            config.checkpoints.save_steps = []
            config.training.max_steps = 4
            config.training.gradient_accumulation_steps = 2
            config.training.eval_every_steps = 2
            config.training.eval_at_end = False

            def evaluate(model, progress, should_stop):
                torch.rand(1)
                return {config.checkpoints.selection_metric: 0.25, "val/loss": 2.0}

            reset_rng()
            reference, full_loader, full_optimizer, full_scheduler = tiny_training(config)
            expected = train(reference, full_loader, [], full_optimizer, full_scheduler,
                             config, torch.device("cpu"), lambda _: None, lambda: False,
                             evaluate=evaluate)
            expected_rng: UInt8[torch.Tensor, "N_rng"] = torch.get_rng_state()

            reset_rng()
            model, loader, optimizer, scheduler = tiny_training(config)
            state = TrainingState(optimizer, scheduler, loader)
            saves = ModelCheckpoints(config, "interrupted", state, retention="rolling")
            progress = Progress()
            saves.save(model, progress, "current", reason="initial recovery")

            def interrupted_probe(model, progress, should_stop):
                metadata = checkpoint_metadata(saves.directory / "current")
                self.assertEqual(metadata["progress"]["step"], 2)
                self.assertEqual(metadata["reason"], "before validation")
                self.assertFalse((saves.directory / "best").exists())
                torch.rand(1)
                raise RuntimeError("validation process lost")

            with self.assertRaisesRegex(RuntimeError, "validation process lost"):
                train(model, loader, [], optimizer, scheduler, config, torch.device("cpu"),
                      lambda _: None, lambda: False, progress=progress, evaluate=interrupted_probe,
                      on_validation=saves.on_validation, training_state=state,
                      before_validation=saves.before_validation)

            # Deliberately do not save on exception: a hard kill cannot run cleanup.
            self.assertFalse((saves.directory / "final").exists())
            self.assertFalse((saves.directory / "best").exists())
            source = resume_checkpoint(saves.directory)
            self.assertEqual(source, saves.directory / "current")
            restored, restored_loader, restored_optimizer, restored_scheduler = tiny_training(config)
            restored.load_state_dict(torch.load(source / "weights.pt", weights_only=True))
            restored_state = TrainingState(restored_optimizer, restored_scheduler, restored_loader)
            restored_saves = ModelCheckpoints(config, "interrupted", restored_state, retention="rolling")
            restored_progress = Progress()
            restored_state.restore(source, config, restored, restored_progress, restored_saves)
            self.assertEqual(restored_progress.step, 2)
            train(restored, restored_loader, [], restored_optimizer, restored_scheduler,
                  config, torch.device("cpu"), lambda _: None, lambda: False,
                  progress=restored_progress, evaluate=evaluate,
                  on_validation=restored_saves.on_validation, training_state=restored_state,
                  before_validation=restored_saves.before_validation)

            torch.testing.assert_close(restored.weight, reference.weight, atol=0, rtol=0)
            torch.testing.assert_close(torch.get_rng_state(), expected_rng, atol=0, rtol=0)
            self.assertEqual(asdict(restored_progress), asdict(expected))
            self.assertEqual(restored_loader.dataset.state_dict(), full_loader.dataset.state_dict())
            self.assertEqual(restored_scheduler.state_dict(), full_scheduler.state_dict())
            for name, value in full_optimizer.state_dict()["state"][0].items():
                torch.testing.assert_close(restored_optimizer.state_dict()["state"][0][name],
                                           value, atol=0, rtol=0)
            self.assertEqual(checkpoint_metadata(restored_saves.directory / "best")["progress"]["step"], 2)
            self.assertEqual(checkpoint_metadata(restored_saves.directory / "current")["progress"]["step"], 4)


if __name__ == "__main__":
    unittest.main()
