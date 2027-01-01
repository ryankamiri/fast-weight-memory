import math

import pytest
import yaml

from scripts.modal_batching_pilots import (
    ARMS, AUDIT_RESERVE_SECONDS, MAX_SECONDS, SAVE_RESERVE_SECONDS,
    check_smoke, materialize_pilot_recipe, pilot_deadlines, pilot_recipe,
)
from scripts.varied_retrieval_preflight import RECIPE_ROOT
from training.config import load_config


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("B", [1, 2, 4, 8, 16, 32])
def test_batch_recipe_preserves_examples_and_inner_memory_math(arm, B, tmp_path):
    base = yaml.safe_load((RECIPE_ROOT / f"varied_retrieval_{arm}.yaml").read_text())
    recipe = pilot_recipe(arm, B)
    path = materialize_pilot_recipe(tmp_path, arm, B)
    config = load_config(path)
    assert isinstance(config.model.memory_normalization_eps, float)
    assert config.model.memory_normalization_eps == base["model"]["memory_normalization_eps"]
    assert materialize_pilot_recipe(tmp_path, arm, B) == path
    assert recipe["model"] == base["model"]
    assert config.training.max_steps * B * config.training.gradient_accumulation_steps == 6144
    assert config.scheduler.schedule_steps == config.training.max_steps
    assert config.optimizer.lr == pytest.approx(base["optimizer"]["lr"] * math.sqrt(B))
    assert config.scheduler.final_lr == pytest.approx(base["scheduler"]["final_lr"] * math.sqrt(B))
    assert config.optimizer.beta1 == base["optimizer"]["beta1"]
    assert config.optimizer.beta2 == base["optimizer"]["beta2"]
    assert config.optimizer.eps == base["optimizer"]["eps"]
    assert config.loss.eos_weight == 0
    assert config.loss.reduction == "example_mean"
    assert config.training.gradient_checkpointing
    assert config.training.save_traces
    assert config.checkpoints.save_training_state
    assert config.model.memory_chunk_size == 1
    assert config.model.execution_precision == "fp32"
    assert config.data.preserve_order
    assert config.data.batch_size == B


def test_existing_pilot_recipe_cannot_silently_change(tmp_path):
    materialize_pilot_recipe(tmp_path, "slow_cosine", 2)
    with pytest.raises(ValueError, match="Pilot recipe changed"):
        materialize_pilot_recipe(tmp_path, "slow_cosine", 4)


def test_replayed_pilot_keeps_original_deadline():
    started = 100.0
    train, audit = pilot_deadlines(started)
    assert train == started + MAX_SECONDS - AUDIT_RESERVE_SECONDS - SAVE_RESERVE_SECONDS
    assert audit == started + MAX_SECONDS - 60
    assert pilot_deadlines(started) == (train, audit)
    assert MAX_SECONDS == 7200
    assert AUDIT_RESERVE_SECONDS == 40 * 60
    assert SAVE_RESERVE_SECONDS == 5 * 60
    assert train - started == 75 * 60
    assert audit < started + MAX_SECONDS


def test_smoke_gate_requires_exact_source_and_measured_batch_fit():
    result = {"source_sha256": "a" * 64, "complete": True,
              "parity_passed": True, "accepted_batch_sizes": [1, 2]}
    check_smoke(result, "a" * 64, 2)
    for source, B in [("b" * 64, 2), ("a" * 64, 4)]:
        with pytest.raises(ValueError):
            check_smoke(result, source, B)
    for field in ["complete", "parity_passed"]:
        with pytest.raises(ValueError):
            check_smoke({**result, field: False}, "a" * 64, 2)


@pytest.mark.parametrize("B", [4, 16])
def test_large_batch_fit_is_not_reported_as_independent_numerical_parity(B):
    result = {"source_sha256": "a" * 64, "complete": True,
              "evidence_kind": "large_batch_fit_with_inherited_review",
              "fit_passed": True, "base_numerical_review_accepted": True,
              "numerical_files_unchanged": True, "completed_required_updates": 2,
              "mixed_length_status": "passed", "accepted_batch_sizes": [B],
              "strict_parity_tested": False}
    check_smoke(result, "a" * 64, B)
    for field, value in [("fit_passed", False), ("base_numerical_review_accepted", False),
                         ("numerical_files_unchanged", False), ("completed_required_updates", 1),
                         ("mixed_length_status", "skipped_start_work_deadline")]:
        with pytest.raises(ValueError):
            check_smoke({**result, field: value}, "a" * 64, B)
    with pytest.raises(ValueError):
        check_smoke(result, "a" * 64, 32)
    with pytest.raises(ValueError):
        check_smoke(result, "b" * 64, B)


@pytest.mark.parametrize("arm,B", [("answer_eos", 2), ("slow_cosine", 64), ("slow_cosine", True)])
def test_rejects_undeclared_grid_cells(arm, B):
    with pytest.raises(ValueError):
        pilot_recipe(arm, B)


def test_stop_training_child_soft_stops_and_does_not_kill_completed_process():
    import signal
    from unittest.mock import Mock
    from scripts.modal_batching_pilots import stop_training_child

    process = Mock()
    process.poll.return_value = None
    assert stop_training_child(process, 20) is False
    process.send_signal.assert_called_once_with(signal.SIGTERM)
    process.wait.assert_called_once_with(timeout=20)
    process.kill.assert_not_called()
    process.reset_mock()
    process.poll.return_value = 0
    assert stop_training_child(process, 20) is False
    process.send_signal.assert_not_called()
    process.wait.assert_not_called()


def test_stop_training_child_bounds_unresponsive_save_and_propagates_interrupt():
    import subprocess
    from unittest.mock import Mock
    from scripts.modal_batching_pilots import stop_training_child

    process = Mock()
    process.poll.return_value = None
    process.wait.side_effect = [subprocess.TimeoutExpired("train", 20), 137]
    assert stop_training_child(process, 20) is True
    process.kill.assert_called_once()
    assert process.wait.call_count == 2
    process.wait.side_effect = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        stop_training_child(process, 20)


def test_supervisor_forwards_preemption_and_keeps_interrupt_reason(tmp_path, monkeypatch):
    import json
    from unittest.mock import Mock
    import scripts.modal_batching_pilots as pilot

    process = Mock()
    process.poll.return_value = None
    process.returncode = 0
    monkeypatch.setattr(pilot, "resume_checkpoint", lambda path: None)
    monkeypatch.setattr(pilot.subprocess, "Popen", lambda *args, **kwargs: process)
    monkeypatch.setattr(pilot.time, "sleep", Mock(side_effect=KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        pilot.train_until_deadline(tmp_path / "recipe.yaml", "test", tmp_path, float("inf"), 0)
    process.wait.assert_called_once_with(timeout=pilot.PREEMPTION_SAVE_SECONDS)
    assert pilot.PREEMPTION_SAVE_SECONDS < 30
    receipt = json.loads((tmp_path / "training-exit-0.json").read_text())
    assert receipt["interruption"] == "KeyboardInterrupt"
    assert receipt["forced_kill"] is False
    assert receipt["stopped_for_budget"] is False


def test_continuation_requires_immutable_hash_checked_full_snapshot(tmp_path, monkeypatch):
    import json
    from evaluation.storage import file_sha256
    from scripts.modal_batching_pilots import initial_checkpoint_source

    monkeypatch.chdir(tmp_path)
    source = tmp_path / "checkpoints" / "parent-run" / "step-17-immutable"
    source.mkdir(parents=True)
    (source / "trainer_state.pt").write_bytes(b"trusted full training state")
    metadata = {"files": {"trainer_state.pt": file_sha256(source / "trainer_state.pt")},
                "progress": {"step": 17}}
    (source / "training_metadata.json").write_text(json.dumps(metadata))
    expected = file_sha256(source / "training_metadata.json")
    path = str(source.relative_to(tmp_path))
    assert initial_checkpoint_source(path, expected, "new-run") == source.relative_to(tmp_path)
    assert initial_checkpoint_source("", "", "new-run") is None
    with pytest.raises(ValueError, match="new run name"):
        initial_checkpoint_source(path, expected, "parent-run")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        initial_checkpoint_source(path, "0" * 64, "new-run")
    with pytest.raises(ValueError, match="immutable"):
        initial_checkpoint_source("checkpoints/parent-run/current", expected, "new-run")
    (source / "trainer_state.pt").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checksum mismatch"):
        initial_checkpoint_source(path, expected, "new-run")


def test_reviewed_control_only_source_preserves_actual_smoke_identity():
    result = {"source_sha256": "b" * 64, "measured_source_sha256": "a" * 64,
              "complete": True, "evidence_kind": "large_batch_fit_with_inherited_review",
              "fit_passed": True, "base_numerical_review_accepted": True,
              "numerical_files_unchanged": True, "completed_required_updates": 2,
              "mixed_length_status": "passed", "accepted_batch_sizes": [4],
              "source_compatibility_review": {
                  "measured_source_sha256": "a" * 64, "launch_source_sha256": "b" * 64,
                  "controls_only": True, "arithmetic_files_unchanged": True,
                  "changed_files": ["scripts/modal_binding_learnability.py", "scripts/modal_batching_pilots.py", "training/train.py"],
                  "evidence_sha256": "c" * 64}}
    check_smoke(result, "b" * 64, 4)
    with pytest.raises(ValueError):
        check_smoke({**result, "source_compatibility_review": {}}, "b" * 64, 4)
    for field, value in [("controls_only", False), ("arithmetic_files_unchanged", False),
                         ("launch_source_sha256", "a" * 64), ("measured_source_sha256", "b" * 64),
                         ("changed_files", ["architectures/titans/neural_memory.py"]),
                         ("changed_files", []), ("evidence_sha256", "")]:
        with pytest.raises(ValueError):
            check_smoke({**result, "source_compatibility_review": {
                **result["source_compatibility_review"], field: value}}, "b" * 64, 4)


def test_objective_change_is_fit_evidence_not_numerical_equivalence():
    review = {"measured_source_sha256": "a" * 64, "launch_source_sha256": "b" * 64,
              "controls_only": False, "arithmetic_files_unchanged": True,
              "objective_configuration_changed": True,
              "objective_numerical_equivalence_claimed": False,
              "objective_cpu_integration_passed": True,
              "changed_files": ["scripts/modal_binding_learnability.py", "scripts/modal_checkpoint_snapshot.py"],
              "evidence_sha256": "c" * 64}
    result = {"source_sha256": "b" * 64, "measured_source_sha256": "a" * 64,
              "complete": True, "evidence_kind": "large_batch_fit_with_inherited_review",
              "fit_passed": True, "base_numerical_review_accepted": True,
              "numerical_files_unchanged": True, "completed_required_updates": 2,
              "mixed_length_status": "passed", "accepted_batch_sizes": [4],
              "source_compatibility_review": review}
    check_smoke(result, "b" * 64, 4)
    for field, value in [("objective_cpu_integration_passed", False),
                         ("objective_numerical_equivalence_claimed", True),
                         ("objective_configuration_changed", False)]:
        with pytest.raises(ValueError):
            check_smoke({**result, "source_compatibility_review": {**review, field: value}}, "b" * 64, 4)
