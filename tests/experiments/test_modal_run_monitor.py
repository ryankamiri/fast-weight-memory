import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import modal

from scripts.modal_run_monitor import (
    STALL_SECONDS, call_status, last_complete_record, load_targets, monitor,
    poll_targets, read_artifact,
)


TARGET = {"name": "cosine-b2-pilot", "call_id": "fc-example", "output": "output/cosine-b2"}


class Call:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error

    def get(self, timeout=None):
        if timeout != 0:
            raise AssertionError("The monitor must never wait for a function result")
        if self.error:
            raise self.error
        return self.result


class Volume:
    def __init__(self, files=None):
        self.files = files or {}
        self.reads = []

    def read_file(self, path):
        self.reads.append(path)
        if path not in self.files:
            raise FileNotFoundError(path)
        yield self.files[path]

    def metric(self, step, timestamp=100):
        self.files[TARGET["output"] + "/training-metrics-0.jsonl"] = (
            json.dumps({"timestamp_unix": timestamp, "metrics": {"train/step": step,
                        "train/loss": 2.0, "train/examples_seen": 2 * step,
                        "memory/layer27/large_diagnostic": 42.0},
                        "data_state": {"private_large_cursor": [1, 2, 3]}}) + "\n"
        ).encode() + b'\x00\x00{"metrics":'


def running(call_id):
    if call_id != TARGET["call_id"]:
        raise AssertionError(call_id)
    return Call(error=TimeoutError())


def previous(snapshot):
    return {row["name"]: row for row in snapshot["targets"]}


class ModalRunMonitorTests(unittest.TestCase):
    def test_third_training_segment_is_monitored(self):
        volume = Volume()
        volume.metric(272, 100)
        volume.files[TARGET['output'] + '/training-metrics-2.jsonl'] = (
            json.dumps({'timestamp_unix': 200, 'metrics': {'train/step': 700}}) + '\n').encode()
        snapshot, _ = poll_targets([TARGET], volume, now=201, call_factory=running)
        self.assertEqual(snapshot['targets'][0]['metrics']['train/step'], 700)

    def test_poll_timeout_is_running_but_remote_timeout_is_failure(self):
        self.assertEqual(call_status(Call(error=TimeoutError()))["status"], "running")
        self.assertEqual(call_status(Call(error=modal.exception.TimeoutError()))["status"], "running")
        self.assertEqual(call_status(Call(error=modal.exception.FunctionTimeoutError("GPU timed out")))["status"], "failed")
        remote = TimeoutError("User function raised a TimeoutError")
        remote.__line_cache__ = {}
        self.assertEqual(call_status(Call(error=remote))["status"], "failed")
        self.assertEqual(call_status(Call(error=modal.exception.InputCancellation("Cancelled")))["status"], "cancelled")
        self.assertEqual(call_status(Call(error=OSError("Network unavailable")))["status"], "unknown")
        remote_bug = ValueError("Remote code failed")
        remote_bug.__line_cache__ = {}
        self.assertEqual(call_status(Call(error=remote_bug))["status"], "failed")

    def test_partial_jsonl_and_nul_tail_are_not_mistaken_for_complete_metrics(self):
        self.assertEqual(last_complete_record(b'{"step":1}\n{"step":2}'), {"step": 1})
        self.assertEqual(last_complete_record(b'{"step":1}\n\0\0\n{"step":2'), {"step": 1})
        self.assertEqual(last_complete_record(b'{"step":1}\n{invalid}\n'), {"step": 1})
        self.assertIsNone(last_complete_record(b'\0\0{"step":2}\n'))
        self.assertIsNone(read_artifact(Volume({"x": b'\0{"x":1}'}), "x"))
        self.assertIsNone(read_artifact(Volume(), "missing"))

    def test_startup_and_two_healthy_advancing_snapshots_choose_poll_interval(self):
        volume = Volume()
        first, events = poll_targets([TARGET], volume, now=100, call_factory=running)
        self.assertFalse(first["all_terminal"])
        self.assertEqual(first["next_poll_seconds"], 300)
        self.assertEqual(first["targets"][0]["phase"], "startup")
        self.assertEqual(events, [])
        volume.metric(1)
        second, _ = poll_targets([TARGET], volume, previous(first), 400, running)
        self.assertEqual(second["next_poll_seconds"], 300)
        volume.metric(2, 700)
        third, events = poll_targets([TARGET], volume, previous(second), 700, running)
        self.assertEqual(third["next_poll_seconds"], 600)
        self.assertEqual(third["targets"][0]["metrics"]["train/step"], 2)
        self.assertNotIn("data_state", third["targets"][0])
        self.assertNotIn("memory/layer27/large_diagnostic", third["targets"][0]["metrics"])
        self.assertEqual(events, [])

    def test_stall_alert_is_deduplicated_and_audit_is_not_training_stall(self):
        volume = Volume()
        volume.metric(1)
        first, _ = poll_targets([TARGET], volume, now=100, call_factory=running)
        stalled, events = poll_targets([TARGET], volume, previous(first), 100 + STALL_SECONDS, running)
        self.assertEqual([event["kind"] for event in events], ["stall"])
        again, events = poll_targets([TARGET], volume, previous(stalled), 1400, running)
        self.assertEqual(events, [])
        volume.files[TARGET["output"] + "/audit/seen16/manifest.json"] = b'{"ready":true}'
        audit, events = poll_targets([TARGET], volume, previous(again), 1800, running)
        self.assertEqual(audit["targets"][0]["phase"], "audit")
        self.assertFalse(audit["targets"][0]["stalled"])
        self.assertEqual(events, [])

    def test_new_audit_and_terminal_events_emit_only_once(self):
        volume = Volume({TARGET["output"] + "/audit/val8/accuracy.json":
                         b'{"strata":{"all":{"exact_accuracy":0.5,"total":8}}}'})
        first, events = poll_targets([TARGET], volume, now=100, call_factory=running)
        self.assertEqual([event["kind"] for event in events], ["audit_result"])
        completed = lambda _: Call({"status": "partial_audit"})
        second, events = poll_targets([TARGET], volume, previous(first), 200, completed)
        self.assertTrue(second["all_terminal"])
        self.assertEqual([event["kind"] for event in events], ["completion"])
        reads = len(volume.reads)
        def no_call_after_terminal(_):
            raise AssertionError("Terminal calls must not be polled again")
        _, events = poll_targets([TARGET], volume, previous(second), 300, no_call_after_terminal)
        self.assertEqual(events, [])
        self.assertEqual(len(volume.reads), reads)

    def test_one_shot_writes_compact_files_and_reuses_exact_target_identity(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            target_file = directory / "input.json"
            target_file.write_text(json.dumps([TARGET]))
            targets = load_targets(target_file)
            volume = Volume()
            with patch("scripts.modal_run_monitor.poll_targets", side_effect=lambda t, v, p: poll_targets(t, v, p, 100, running)):
                with contextlib.redirect_stdout(io.StringIO()) as stdout:
                    snapshot = monitor(targets, directory / "monitor", once=True, volume=volume)
            self.assertEqual(stdout.getvalue(), "")
            self.assertEqual(snapshot["monitor_exit_reason"], "one_shot")
            for filename in ("latest_status.json", "status.jsonl", "events.jsonl", "targets.json"):
                self.assertTrue((directory / "monitor" / filename).is_file())
            self.assertEqual((directory / "monitor/events.jsonl").read_text(), "")
            with self.assertRaises(ValueError):
                monitor([{**TARGET, "name": "different"}], directory / "monitor", once=True, volume=volume)

    def test_path_and_duration_bounds(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "targets.json"
            for targets in ([], [TARGET, TARGET], [{**TARGET, "output": "../checkpoints/run"}],
                            [{**TARGET, "output": "/output/run"}], [{**TARGET, "call_id": "ap-wrong"}]):
                path.write_text(json.dumps(targets))
                with self.assertRaises(ValueError):
                    load_targets(path)
            for hours in (0, -1, 6.1):
                with self.assertRaises(ValueError):
                    monitor([TARGET], directory, max_hours=hours, volume=Volume())


if __name__ == "__main__":
    unittest.main()
