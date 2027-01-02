"""Finite scientific budgets across durable, independently bounded Modal allocations."""

from contextlib import ExitStack
from dataclasses import asdict, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from evaluation.storage import atomic_json
from scripts.cloud_training import (
    CloudRun, campaign_progress, reserve_campaign_attempt, stage_command, stage_environment,
)
from scripts import modal_training


class FakeExecutions(dict):
    def put(self, key, value, skip_if_exists=False):
        if skip_if_exists and key in self:
            return False
        self[key] = value
        return True


def campaign(arm="answer_only"):
    return CloudRun("varied-durable-test", "a" * 64, "b" * 64, "varied-campaign",
                    hours=8, attempts=2, recipe_arm=arm)


class ModalCampaignTests(unittest.TestCase):
    def test_restarted_dispatcher_hydrates_existing_worker_without_spawning(self):
        run = campaign()
        key = f"campaign-call:{run.name}:{run.source_sha256}:epoch-1:0"

        class LazyCall:
            hydrated = False

            def hydrate(self):
                self.hydrated = True

            @property
            def object_id(self):
                if not self.hydrated:
                    raise AttributeError("unhydrated FunctionCall.from_id")
                return "existing-worker"

        call = LazyCall()
        with patch.object(modal_training, "executions", FakeExecutions({key: "existing-worker"})), \
             patch.object(modal_training.modal.FunctionCall, "from_id", return_value=call) as restore, \
             patch.object(modal_training.run_campaign_allocation, "spawn") as spawn:
            restored = modal_training.campaign_worker_call(run, "epoch-1", 0)
            self.assertEqual(restored.object_id, "existing-worker")
            restore.assert_called_once_with("existing-worker")
            spawn.assert_not_called()

    def test_campaign_has_finite_examples_without_total_walltime_cap(self):
        for arm in ("answer_only", "answer_eos", "lr6e4", "paired_ga2", "input_rmsnorm", "slow_cosine"):
            run = campaign(arm)
            plan = run.plan()
            self.assertIsNone(plan["maximum_gpu_hours"])
            self.assertEqual(plan["successful_supervised_examples"], 6144)
            self.assertEqual(plan["epoch_steps"], [1024, 2048, 3072] if arm == "paired_ga2" else [2048, 4096, 6144])
            self.assertEqual(stage_command(run, "epoch-1")[-2:], ["--arm", arm])
        with self.assertRaisesRegex(ValueError, "22 hours"):
            CloudRun("legacy-test", "a" * 64, "b" * 64, "varied-answer-only", hours=8)

    def test_continuations_do_not_spend_crash_budget_or_overwrite_attempt_logs(self):
        run = campaign()
        env = stage_environment(run, "epoch-1", 19)
        self.assertEqual(env["FWM_ATTEMPT"], "19")
        self.assertEqual(env["FWM_MAX_ATTEMPTS"], "0")
        self.assertEqual(env["FWM_CHECKPOINT_RETENTION"], "rolling")
        self.assertIn("bbbbbbbbbbbb-epoch-1-19", env["FWM_TRAINING_METRICS"])
        continued = replace(run, source_sha256="c" * 64, continuation_from_source=run.source_sha256)
        self.assertEqual(stage_environment(continued, "epoch-1", 0)["FWM_CONTINUATION_FROM_SOURCE"], run.source_sha256)
        with TemporaryDirectory() as directory:
            first = Path(directory) / "allocation-0"
            self.assertEqual(reserve_campaign_attempt(first, run, "epoch-1", 0, "same-call"), 0)
            self.assertEqual(reserve_campaign_attempt(first, run, "epoch-1", 0, "same-call"), 1)
            with self.assertRaisesRegex(RuntimeError, "exhausted"):
                reserve_campaign_attempt(first, run, "epoch-1", 0, "same-call")
            self.assertEqual(reserve_campaign_attempt(Path(directory) / "allocation-1", run, "epoch-1", 1, "next-call"), 0)

    def test_progress_includes_loss_audit_and_interrupted_probe_rows(self):
        run = campaign()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "checkpoints" / f"{run.name}-train"
            atomic_json(checkpoint / "current/training_metadata.json", {"progress": {"step": 2048}})
            for path in (root / "output" / run.name / "audits/epoch-1/val-loss/records.jsonl",
                         checkpoint / "probes/step-2048/train/predictions.jsonl"):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('{"example_id":"one"}\n')
            self.assertEqual(campaign_progress(run, "epoch-1", root), {"step": 2048, "result_rows": 2})

    def worker_context(self, stack, run, directory, state=None):
        state = state if state is not None else FakeExecutions()
        state[f"campaign-source:{run.name}"] = run.source_sha256
        stack.enter_context(patch.object(modal_training, "executions", state))
        stack.enter_context(patch.object(modal_training.modal, "current_function_call_id", return_value="worker-call"))
        stack.enter_context(patch.object(modal_training, "prepare_workspace"))
        stack.enter_context(patch.object(modal_training, "campaign_directory", return_value=Path(directory)))
        stack.enter_context(patch.object(modal_training, "artifacts"))
        stack.enter_context(patch.object(modal_training, "cache"))
        stack.enter_context(patch.object(modal_training.subprocess, "run"))
        return state

    def test_productive_timeout_returns_receipt_and_replay_does_not_retrain(self):
        run = campaign()
        with TemporaryDirectory() as directory, ExitStack() as stack:
            self.worker_context(stack, run, directory)
            stack.enter_context(patch.object(modal_training, "completed_stage", return_value=False))
            execute = stack.enter_context(patch.object(modal_training, "execute_stage", return_value=75))
            stack.enter_context(patch.object(modal_training, "campaign_progress", side_effect=[{"step": 0}, {"step": 32}]))
            result = modal_training.run_campaign_allocation.local(asdict(run), "epoch-1", 0)
            self.assertFalse(result["complete"])
            self.assertEqual(result["after"]["step"], 32)
            self.assertEqual(modal_training.run_campaign_allocation.local(asdict(run), "epoch-1", 0), result)
            execute.assert_called_once()

    def test_model_failure_and_no_progress_stop_instead_of_spawning_retry(self):
        for error in (ValueError("model error"), None):
            run = campaign()
            with TemporaryDirectory() as directory, ExitStack() as stack:
                self.worker_context(stack, run, directory)
                stack.enter_context(patch.object(modal_training, "completed_stage", return_value=False))
                execute = stack.enter_context(patch.object(modal_training, "execute_stage", side_effect=error, return_value=75))
                stack.enter_context(patch.object(modal_training, "campaign_progress", return_value={"step": 0}))
                with self.assertRaises((ValueError, RuntimeError)):
                    modal_training.run_campaign_allocation.local(asdict(run), "epoch-1", 0)
                execute.assert_called_once()
                self.assertTrue((Path(directory) / "failure-0.json").exists())
                self.assertFalse((Path(directory) / "result.json").exists())

    def test_duplicate_allocation_never_starts_another_training_writer(self):
        run = campaign()
        identity = f"{run.name}:{run.source_sha256}:epoch-1:0"
        state = FakeExecutions({f"campaign-owner:{identity}": "original-worker"})
        with patch.object(modal_training, "executions", state), \
             patch.object(modal_training.modal, "current_function_call_id", return_value="duplicate"), \
             patch.object(modal_training, "prepare_workspace") as prepare:
            self.assertEqual(modal_training.run_campaign_allocation.local(asdict(run), "epoch-1", 0),
                             {"existing_call": "original-worker"})
            prepare.assert_not_called()

    def dispatcher_context(self, stack, run, directory, result, state=None):
        state = state if state is not None else FakeExecutions()
        state[f"campaign-source:{run.name}"] = run.source_sha256
        stack.enter_context(patch.object(modal_training, "executions", state))
        stack.enter_context(patch.object(modal_training.modal, "current_function_call_id", return_value="dispatcher-call"))
        stack.enter_context(patch.object(modal_training, "prepare_workspace"))
        stack.enter_context(patch.object(modal_training, "register_campaign"))
        stack.enter_context(patch.object(modal_training, "artifacts"))
        stack.enter_context(patch.object(modal_training, "campaign_directory", return_value=Path(directory)))
        worker = Mock(object_id="worker-call")
        worker.get.return_value = result
        stack.enter_context(patch.object(modal_training, "campaign_worker_call", return_value=worker))
        return state, worker

    def test_dispatcher_handoffs_one_allocation_and_deduplicates_replay(self):
        run = campaign()
        with TemporaryDirectory() as directory, ExitStack() as stack:
            self.dispatcher_context(stack, run, directory, {"complete": False})
            next_call = Mock(object_id="next-dispatcher")
            spawn = stack.enter_context(patch.object(modal_training.campaign_dispatch, "spawn", return_value=next_call))
            result = modal_training.campaign_dispatch.local(asdict(run), "epoch-1", 0)
            self.assertEqual(result["allocation"], 1)
            self.assertEqual(result["phase"], "epoch-1")
            self.assertEqual(json.loads((Path(directory) / "submitted.json").read_text())["next_dispatcher"], "next-dispatcher")
            modal_training.campaign_dispatch.local(asdict(run), "epoch-1", 0)
            spawn.assert_called_once_with(asdict(run), "epoch-1", 1)

    def test_completed_epoch_advances_and_cancel_during_worker_prevents_new_allocation(self):
        run = campaign()
        with TemporaryDirectory() as directory, ExitStack() as stack:
            state, worker = self.dispatcher_context(stack, run, directory, {"complete": True})
            stack.enter_context(patch.object(modal_training, "completed_stage", return_value=True))
            spawn = stack.enter_context(patch.object(modal_training.campaign_dispatch, "spawn", return_value=Mock(object_id="next")))
            result = modal_training.campaign_dispatch.local(asdict(run), "epoch-1", 0)
            self.assertEqual((result["phase"], result["allocation"]), ("epoch-2", 0))
        with TemporaryDirectory() as directory, ExitStack() as stack:
            state, worker = self.dispatcher_context(stack, run, directory, {"complete": False})
            def cancelled_result():
                state[f"cancel:{run.name}"] = {"reason": "operator stopped campaign"}
                return {"complete": False}
            worker.get.side_effect = cancelled_result
            spawn = stack.enter_context(patch.object(modal_training.campaign_dispatch, "spawn"))
            self.assertTrue(modal_training.campaign_dispatch.local(asdict(run), "epoch-1", 0)["cancelled"])
            spawn.assert_not_called()

    def test_source_migration_requires_explicit_matching_parent_and_terminal_calls(self):
        run = campaign()
        legacy = asdict(CloudRun(run.name, run.dataset_sha256, "c" * 64, "varied-answer-only", hours=3))
        state = FakeExecutions({f"request:{run.name}": legacy, f"coordinator:{run.name}": "old-coordinator"})
        with patch.object(modal_training, "executions", state), \
             patch.object(modal_training, "atomic_json") as write, \
             patch.object(modal_training, "artifacts"), \
             patch.object(modal_training, "require_terminal_call") as terminal:
            with self.assertRaisesRegex(ValueError, "explicit continuation"):
                modal_training.register_campaign(run)
            continued = replace(run, continuation_from_source="c" * 64)
            terminal.side_effect = RuntimeError("old coordinator active")
            with self.assertRaisesRegex(RuntimeError, "active"):
                modal_training.register_campaign(continued)
            write.assert_not_called()
            terminal.side_effect = None
            modal_training.register_campaign(continued)
            self.assertEqual(state[f"campaign-source:{run.name}"], run.source_sha256)
            self.assertEqual(write.call_args.args[1]["previous_request"], legacy)

    def test_migration_never_treats_connection_failure_as_a_stopped_worker(self):
        with patch.object(modal_training.modal.FunctionCall, "from_id") as lookup:
            lookup.return_value.get.side_effect = TimeoutError()
            with self.assertRaisesRegex(RuntimeError, "still active"):
                modal_training.require_terminal_call("old-worker")
            lookup.return_value.get.side_effect = modal_training.modal.exception.ConnectionError("network unavailable")
            with self.assertRaisesRegex(RuntimeError, "Could not verify"):
                modal_training.require_terminal_call("old-worker")
            lookup.return_value.get.side_effect = modal_training.modal.exception.FunctionTimeoutError("ended")
            modal_training.require_terminal_call("old-worker")

    def test_cli_requires_deployed_app_and_uses_durable_spawn(self):
        with patch.object(modal_training, "check_varied_inputs"), \
             patch.object(modal_training, "check_recipes"), \
             patch.object(modal_training, "file_sha256", return_value="a" * 64), \
             patch.object(modal_training, "source_fingerprint", return_value="b" * 64), \
             patch.object(modal_training.modal.Function, "from_name") as lookup:
            with self.assertRaisesRegex(ValueError, "deployed-app"):
                modal_training.main("varied-durable-test", "varied-campaign", launch=True, recipe_arm="answer_only")
            lookup.return_value.spawn.return_value.object_id = "detached-dispatcher"
            modal_training.main("varied-durable-test", "varied-campaign", launch=True, recipe_arm="answer_only", deployed_app="taal-campaign-revision")
            lookup.assert_called_once_with("taal-campaign-revision", "campaign_dispatch")
            lookup.return_value.spawn.assert_called_once()
            lookup.return_value.remote.assert_not_called()


if __name__ == "__main__":
    unittest.main()
