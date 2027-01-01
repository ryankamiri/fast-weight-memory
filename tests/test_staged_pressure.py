"""Real-tokenizer contracts, protected-parent training and dependency safety."""

import json
import sys
import types
from contextlib import ExitStack, chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import pytest
import torch
from test_acquisition32 import fixture
from transformers import AutoTokenizer

import scripts.modal_staged_pressure as worker
from evaluation.storage import atomic_json, file_sha256
from scripts.ruler_staged_continuation_data import validate_rows

ROOT = Path(__file__).resolve().parents[1]
PREPARED = ROOT / "experiment_results/taal/66_staged_pressure_2026-12-03/prepared"


def test_real_tokenizer_and_identical_development():
    tokenizer = AutoTokenizer.from_pretrained(
        "Qwen/Qwen3-0.6B-Base",
        revision="da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
        local_files_only=True,
    )
    with TemporaryDirectory() as tmp:
        for arm in ("a", "b"):
            source = PREPARED / arm
            manifest = json.loads((source / "manifest.json").read_text())
            rows = worker.prepare_data(
                source,
                file_sha256(source / "manifest.json"),
                Path(tmp) / arm,
                tokenizer,
                arm,
                manifest["parent_metadata_sha256"],
                True,
            )
            assert len(rows["audit_val"]) == 128
            assert not (Path(tmp) / arm / "test.jsonl").exists()
            bad = dict(rows["train"][0], labels=[0])
            with pytest.raises(ValueError):
                validate_rows([bad] + rows["train"][1:], tokenizer, 128)
        assert (PREPARED / "a/val.jsonl").read_bytes() == (
            PREPARED / "b/val.jsonl"
        ).read_bytes()
        assert (PREPARED / "a/audit_val.jsonl").read_bytes() == (
            PREPARED / "b/audit_val.jsonl"
        ).read_bytes()
        old = (
            ROOT
            / "experiment_results/taal/64_multiepoch_retrieval_2026-12-01/word-recovery/prefix-curriculum/large-prefix-mixture/results/dataset/train.jsonl"
        )
        a = [
            json.loads(x) for x in (PREPARED / "a/train.jsonl").read_text().splitlines()
        ]
        assert a == [json.loads(x) for x in old.read_text().splitlines()]
        b = [
            json.loads(x) for x in (PREPARED / "b/train.jsonl").read_text().splitlines()
        ]
        from collections import Counter

        assert Counter(r["metadata"]["condition"] for r in b) == {
            "early160": 16,
            "early512": 16,
            "late160": 32,
            "late512": 64,
        }


def test_failed_training_and_duplicate_coordinator_never_spawn():
    request = {
        "name": "pressure-test-eval",
        "dataset_sha256": "1" * 64,
        "source_sha256": "2" * 64,
        "suite": "varied-answer-eos",
        "hours": 0.5,
        "attempts": 1,
    }
    with (
        TemporaryDirectory() as tmp,
        patch.object(
            worker, "Path", side_effect=lambda value: Path(tmp) / str(value).lstrip("/")
        ),
        patch.object(worker.executions, "put", return_value=True),
        patch.object(worker.modal, "current_function_call_id", return_value="fc-test"),
        patch.object(worker.artifacts, "reload"),
        patch.object(worker.artifacts, "commit"),
        patch.object(worker.modal.FunctionCall, "from_id") as call,
        patch.object(worker.evaluate, "spawn") as spawn,
    ):
        call.return_value.get.return_value = {"complete": False}
        result = worker.dependent_evaluate.local(
            request, "fc-train", "data", "3" * 64, "a", "4" * 64
        )
        assert not result["complete"]
        spawn.assert_not_called()
        worker.executions.put.return_value = False
        worker.dependent_evaluate.local(
            request, "fc-train", "data", "3" * 64, "a", "4" * 64
        )
        spawn.assert_not_called()


@pytest.mark.parametrize("short_pilot", [False, True, 32])
def test_tiny_inherited_training_checkpoint_and_traced_audit(short_pilot):
    torch.set_num_threads(1)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        parent, data, _, tokenizer = fixture(root)
        digest = file_sha256(parent / "training_metadata.json")
        original = file_sha256(parent / "model.safetensors")
        records = {
            s: [
                json.loads(x) for x in (data / (s + ".jsonl")).read_text().splitlines()
            ][:n]
            for s, n in [("train", 128), ("val", 32)]
        }
        for rows in records.values():
            for row in rows:
                row.update(
                    input=row["prompt"],
                    outputs=[row["answer"]],
                    index=row["example_id"],
                )
        manifest = json.loads((data / "manifest.json").read_text())
        for split, rows in records.items():
            path = data / (split + ".jsonl")
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            manifest["files"][split] = {"rows": len(rows), "sha256": file_sha256(path)}
        manifest["tokenizer_backend"] = json.loads(tokenizer.backend_tokenizer.to_str())
        manifest["special_tokens"] = tokenizer.special_tokens_map
        atomic_json(data / "manifest.json", manifest)

        def data_fixture(
            source, manifest, output, tok, arm, parent_digest, include_audit=False
        ):
            import shutil

            shutil.copytree(data, output, dirs_exist_ok=True)
            return records | {"audit_val": records["val"]}

        def cpu_train(
            recipe,
            name,
            output,
            deadline,
            attempt,
            initial_checkpoint=None,
            probe_policy="recipe",
        ):
            import training.train as cli

            cuda = types.SimpleNamespace(
                is_available=lambda: True,
                set_device=lambda _: None,
                is_bf16_supported=lambda: True,
                get_device_name=lambda _: "CPU",
            )

            class CpuTorch:
                def __getattr__(self, key):
                    if key == "cuda":
                        return cuda
                    if key == "device":
                        return lambda *a, **k: torch.device("cpu")
                    return getattr(torch, key)

            fake = MagicMock()
            fake.id = name
            with (
                patch.object(cli, "torch", CpuTorch()),
                patch.object(
                    cli.AutoTokenizer, "from_pretrained", return_value=tokenizer
                ),
                patch.object(
                    cli.wandb,
                    "init",
                    return_value=MagicMock(
                        __enter__=lambda _: fake, __exit__=lambda *a: False
                    ),
                ),
                patch.object(
                    sys,
                    "argv",
                    [
                        "training.train",
                        "--config",
                        str(recipe),
                        "--resume",
                        str(initial_checkpoint),
                        "--probe-policy",
                        "recipe",
                        "--checkpoint-retention",
                        "rolling",
                    ],
                ),
                patch.dict("os.environ", {"CHECKPOINT_RUN_ID": name}),
            ):
                cli.main()
            return {"returncode": 0}

        request = {
            "name": "pressure-cpu-a",
            "dataset_sha256": "1" * 64,
            "source_sha256": "2" * 64,
            "suite": "varied-answer-eos",
            "hours": 1 if short_pilot else 2,
            "attempts": 1,
        }
        from training.checkpoint_storage import copy_checkpoint

        def copy_local(source, destination, metadata=None, **kwargs):
            return copy_checkpoint(source, destination, metadata)

        with chdir(root), ExitStack() as stack:
            for target, name in [
                (worker, "prepare_workspace"),
                (worker.artifacts, "commit"),
                (worker.cache, "commit"),
            ]:
                stack.enter_context(patch.object(target, name))
            stack.enter_context(patch("scripts.modal_ruler_numeric.artifacts.commit"))
            stack.enter_context(
                patch.object(worker.executions, "put", return_value=True)
            )
            stack.enter_context(
                patch.object(
                    worker.modal, "current_function_call_id", return_value="fc-cpu"
                )
            )
            source_mock = stack.enter_context(
                patch.object(worker, "initial_checkpoint_source", return_value=parent)
            )
            stack.enter_context(
                patch.object(worker, "prepare_data", side_effect=data_fixture)
            )
            stack.enter_context(
                patch.object(worker, "train_until_deadline", side_effect=cpu_train)
            )
            stack.enter_context(
                patch.object(worker, "copy_checkpoint", side_effect=copy_local)
            )
            for arm in ("a", "b"):
                request["name"] = "pressure-cpu-" + arm
                result = worker.learn.local(
                    request,
                    str(parent),
                    digest,
                    str(data),
                    "3" * 64,
                    arm,
                    "cpu",
                    updates=32 if short_pilot == 32 else 64 if short_pilot else 128,
                    learning_rate=0.00003 if short_pilot == 32 else 0.0001 if short_pilot else 0.0003,
                    probe_every=8 if short_pilot == 32 else 16 if short_pilot else 64,
                    include_train_probe=not short_pilot,
                    select_best=short_pilot,
                )
                assert result["complete"] and result["progress"]["step"] == (
                    32 if short_pilot == 32 else 64 if short_pilot else 128
                )
                if short_pilot:
                    from training.checkpoint_storage import checkpoint_metadata

                    selected = checkpoint_metadata(result["checkpoint"])
                    assert selected["training_config"]["optimizer"]["lr"] == (0.00003 if short_pilot == 32 else 0.0001)
                    assert selected["progress"]["step"] in ((8, 16, 24, 32) if short_pilot == 32 else (16, 32, 48, 64))
                    assert not (
                        Path("checkpoints") / request["name"] / "probes/step-16/train"
                    ).exists()
                    assert (
                        Path("checkpoints")
                        / request["name"]
                        / "probes/step-16/val/predictions.jsonl"
                    ).exists()
                assert file_sha256(parent / "model.safetensors") == original
                source_mock.return_value = Path(result["checkpoint"])
                evaluated = worker.evaluate.local(
                    request | {"name": "pressure-cpu-eval-" + arm, "hours": 0.5},
                    result["checkpoint"],
                    result["metadata_sha256"],
                    str(data),
                    "3" * 64,
                    arm,
                    digest,
                    False,
                    "cpu",
                    expected_steps=result["selected_step"],
                )
                assert evaluated["complete"]
                source_mock.return_value = parent
