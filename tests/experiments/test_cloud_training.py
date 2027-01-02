"""Checkpoint durability, cloud attempt budgets and dependent-stage execution."""

from dataclasses import asdict
import json
import os
from pathlib import Path
import signal
import subprocess
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

from jaxtyping import UInt8
import torch

from evaluation.storage import atomic_json
from scripts.cloud_layout import excluded_source
from scripts.cloud_training import (
    CloudRun, completed_stage, execute_stage, reserve_attempt,
    stage_environment,
)
from scripts import modal_training
from training.checkpoint_storage import recover_replacement, resume_checkpoint
from training.checkpoints import ModelCheckpoints
from training.config import load_config
from training.engine import Progress, train
from scripts.legacy.execution import Execution, allocation_metadata
from training.resume import TrainingState
from tests.test_acquisition_training import RECIPE, reset_rng, tiny_training
from test_retrieval_segments import save_checkpoint


def cloud_run():
    return CloudRun("single-fact-restart-test", "a" * 64, "b" * 64)


class FakeExecutions(dict):
    def put(self, key, value, skip_if_exists=False):
        if skip_if_exists and key in self:
            return False
        self[key] = value
        return True


class CloudTrainingTests(unittest.TestCase):
    def test_cloud_exit_requests_resume_without_requeueing_slurm(self):
        with patch.dict(os.environ, stage_environment(cloud_run(), "acquisition", 0), clear=True):
            execution = Execution.current()
            self.assertEqual(execution.job_id, "single-fact-restart-test-acquisition")
            self.assertEqual(allocation_metadata({"hours_per_allocation": 2}),
                             {"hours_per_allocation": 4, "provider": "modal"})
            with patch("scripts.legacy.execution.subprocess.run") as command:
                with self.assertRaises(SystemExit) as stopped:
                    execution.resume_later(2)
                self.assertEqual(stopped.exception.code, 75)
                command.assert_not_called()

    def test_attempts_are_persistent_bounded_and_inputs_cannot_change(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "attempts.json"
            run = cloud_run()
            self.assertEqual(reserve_attempt(path, run, "acquisition", "first-call"), 0)
            self.assertEqual(reserve_attempt(path, run, "acquisition", "first-call"), 1)
            with self.assertRaisesRegex(RuntimeError, "exhausted"):
                reserve_attempt(path, run, "acquisition", "first-call")
            changed = CloudRun(run.name, "c" * 64, run.source_sha256)
            with self.assertRaisesRegex(ValueError, "settings changed"):
                reserve_attempt(path, changed, "acquisition", "other-call")
            self.assertEqual(len(json.loads(path.read_text())), 2)

    def test_soft_deadline_requests_safe_stop_but_model_errors_are_not_retries(self):
        child = Mock(args=["trainer"])
        child.wait.side_effect = [subprocess.TimeoutExpired("trainer", 10), 75]
        child.poll.return_value = 75
        with patch("scripts.cloud_training.subprocess.Popen", return_value=child):
            self.assertEqual(execute_stage(cloud_run(), "acquisition", 0), 75)
        child.send_signal.assert_called_once_with(signal.SIGUSR1)
        child.wait.side_effect = None
        child.wait.return_value = 1
        with patch("scripts.cloud_training.subprocess.Popen", return_value=child):
            with self.assertRaises(subprocess.CalledProcessError):
                execute_stage(cloud_run(), "acquisition", 0)

    def test_completion_requires_trace_receipt(self):
        run = cloud_run()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertFalse(completed_stage(run, "acquisition", root))
            path = root / run.name / "jobs/acquisition/complete.json"
            atomic_json(path, {"complete": True, "save_traces": False})
            with self.assertRaises(ValueError):
                completed_stage(run, "acquisition", root)
            atomic_json(path, {"complete": True, "save_traces": True})
            self.assertTrue(completed_stage(run, "acquisition", root))

    def test_source_upload_excludes_credentials_and_generated_data(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in (".env", "key.pem", "records.jsonl", "model.safetensors", "module.py", "recipe.yaml"):
                path = root / name
                path.touch()
                self.assertEqual(excluded_source(path), name not in ("module.py", "recipe.yaml"))
                self.assertEqual(excluded_source(Path(name), root), name not in ("module.py", "recipe.yaml"))
            link = root / "linked.py"
            link.symlink_to(root / ".env")
            self.assertTrue(excluded_source(link))

    def test_resume_chooses_newest_valid_state_and_recovers_replacement(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            save_checkpoint(root / "final", 10)
            save_checkpoint(root / "recovery", 20)
            self.assertEqual(resume_checkpoint(root), root / "recovery")
            (root / "recovery/trainer_state.pt").write_bytes(b"partial write")
            self.assertEqual(resume_checkpoint(root), root / "final")
            (root / "final").rename(root / ".final-previous")
            recover_replacement(root / "final")
            self.assertEqual(resume_checkpoint(root), root / "final")
            (root / "final").rename(root / ".final-previous")
            (root / "final").mkdir()
            recover_replacement(root / "final")
            self.assertTrue((root / ".final-incomplete").exists())
            self.assertEqual(resume_checkpoint(root), root / "final")

    def test_periodic_checkpoint_resumes_exact_optimizer_data_and_rng_state(self):
        with TemporaryDirectory() as directory:
            config = load_config(RECIPE)
            config.checkpoints.output_dir = directory
            config.training.max_steps = 4
            config.training.gradient_accumulation_steps = 2
            config.training.eval_every_steps = 100
            config.training.eval_at_end = False
            reset_rng()
            reference, loader, optimizer, scheduler = tiny_training(config)
            expected = train(reference, loader, [], optimizer, scheduler, config,
                             torch.device("cpu"), lambda _: None, lambda: False)
            expected_rng: UInt8[torch.Tensor, "N_rng"] = torch.get_rng_state()
            reset_rng()
            model, partial_loader, partial_optimizer, partial_scheduler = tiny_training(config)
            state = TrainingState(partial_optimizer, partial_scheduler, partial_loader)
            saves = ModelCheckpoints(config, "interrupted", state, sync_directory="/artifacts")

            def interrupt_after_update(model, progress):
                if progress.step == 2:
                    saves.save(model, progress, "recovery", reason="periodic recovery")
                    raise InterruptedError("worker lost after durable optimizer update")

            with patch("training.checkpoints.subprocess.run") as sync:
                with self.assertRaises(InterruptedError):
                    train(model, partial_loader, [], partial_optimizer, partial_scheduler, config,
                          torch.device("cpu"), lambda _: None, lambda: False,
                          on_update=interrupt_after_update)
                sync.assert_called_once_with(["sync", "/artifacts"], check=True)
            source = resume_checkpoint(saves.directory)
            restored, restored_loader, restored_optimizer, restored_scheduler = tiny_training(config)
            restored.load_state_dict(torch.load(source / "weights.pt", weights_only=True))
            progress = Progress()
            restored_state = TrainingState(restored_optimizer, restored_scheduler, restored_loader)
            restored_state.restore(source, config, restored, progress, ModelCheckpoints(config, "resumed", restored_state))
            train(restored, restored_loader, [], restored_optimizer, restored_scheduler, config,
                  torch.device("cpu"), lambda _: None, lambda: False, progress=progress)
            torch.testing.assert_close(reference.weight, restored.weight, rtol=0, atol=0)
            self.assertEqual(asdict(progress), asdict(expected))
            self.assertEqual(loader.dataset.state_dict(), restored_loader.dataset.state_dict())
            self.assertEqual(scheduler.state_dict(), restored_scheduler.state_dict())
            torch.testing.assert_close(torch.get_rng_state(), expected_rng, rtol=0, atol=0)
            for name, value in optimizer.state_dict()["state"][0].items():
                torch.testing.assert_close(value, restored_optimizer.state_dict()["state"][0][name], rtol=0, atol=0)

    def test_epoch_audits_do_not_reset_optimizer_schedule_or_data_order(self):
        with TemporaryDirectory() as directory:
            config = load_config(RECIPE)
            config.checkpoints.output_dir = directory
            config.training.max_steps = 15
            config.training.eval_every_steps = 5
            config.training.eval_at_end = False
            config.checkpoints.save_steps = [5, 10, 15]
            evaluate = lambda *args: {"val/loss": 1.0, config.checkpoints.selection_metric: 0.0}
            reset_rng()
            reference, loader, optimizer, scheduler = tiny_training(config)
            expected = train(reference, loader, [], optimizer, scheduler, config,
                             torch.device("cpu"), lambda _: None, lambda: False, evaluate=evaluate)
            expected_rng: UInt8[torch.Tensor, "N_rng"] = torch.get_rng_state()
            reset_rng()
            source = None
            for epoch in range(1, 4):
                model, staged_loader, staged_optimizer, staged_scheduler = tiny_training(config)
                progress = Progress()
                state = TrainingState(staged_optimizer, staged_scheduler, staged_loader)
                saves = ModelCheckpoints(config, "epoch-test", state)
                if source is not None:
                    model.load_state_dict(torch.load(source / "weights.pt", weights_only=True))
                    state.restore(source, config, model, progress, saves)
                stopped = Event()

                def stop_at_epoch(model, progress, metrics):
                    saves.on_validation(model, progress, metrics)
                    if progress.step == 5 * epoch:
                        stopped.set()

                train(model, staged_loader, [], staged_optimizer, staged_scheduler, config,
                      torch.device("cpu"), lambda _: None, stopped.is_set, progress=progress,
                      evaluate=evaluate, on_validation=stop_at_epoch)
                saves.save(model, progress, f"epoch-{epoch}", reason="epoch audit")
                source = saves.directory / f"epoch-{epoch}"
                self.assertEqual(staged_loader.dataset.cursor, 5)
                self.assertEqual(staged_loader.dataset.epoch, epoch - 1)
                # Loading/evaluating a model may consume RNG; the next restore must undo that.
                if epoch < 3:
                    torch.rand(100)
            torch.testing.assert_close(model.weight, reference.weight, rtol=0, atol=0)
            torch.testing.assert_close(torch.get_rng_state(), expected_rng, rtol=0, atol=0)
            self.assertEqual(asdict(progress), asdict(expected))
            self.assertEqual(staged_loader.dataset.state_dict(), loader.dataset.state_dict())
            self.assertEqual(staged_scheduler.state_dict(), scheduler.state_dict())
            for name, value in optimizer.state_dict()["state"][0].items():
                torch.testing.assert_close(value, staged_optimizer.state_dict()["state"][0][name], rtol=0, atol=0)

    def test_coordinator_starts_continuations_only_after_acquisition(self):
        events = []

        def start(run, phase):
            events.append(("start", phase))
            return phase

        def wait(phase):
            events.append(("complete", phase))

        with patch.object(modal_training, "executions", FakeExecutions()), \
             patch.object(modal_training.modal, "current_function_call_id", return_value="coordinator"), \
             patch.object(modal_training, "prepare_workspace"), \
             patch.object(modal_training, "stage_call", side_effect=start), \
             patch.object(modal_training, "wait_for_stage", side_effect=wait), \
             patch.object(modal_training, "completed_stage", return_value=True), \
             patch.object(modal_training, "artifacts"), \
             patch.object(modal_training, "compare"), \
             patch.object(modal_training, "atomic_json"):
            result = modal_training.run_experiment.local(asdict(cloud_run()))
        self.assertTrue(result["complete"])
        self.assertLess(events.index(("complete", "acquisition")), events.index(("start", "narrow")))
        self.assertLess(events.index(("complete", "acquisition")), events.index(("start", "mixed")))

    def test_duplicate_worker_attaches_without_touching_training(self):
        run = cloud_run()
        owners = FakeExecutions({f"owner:{run.name}:acquisition": "original-call"})
        with patch.object(modal_training, "executions", owners), \
             patch.object(modal_training.modal, "current_function_call_id", return_value="duplicate-call"), \
             patch.object(modal_training, "prepare_workspace") as prepare:
            self.assertEqual(modal_training.run_stage.local(asdict(run), "acquisition"),
                             {"existing_call": "original-call"})
            prepare.assert_not_called()


if __name__ == "__main__":
    unittest.main()
