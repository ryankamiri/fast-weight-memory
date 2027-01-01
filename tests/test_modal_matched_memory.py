"""Dependency gates and actual CPU fresh-arm smoke paths."""
import json
import sys
import types
import unittest
from contextlib import chdir
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import torch
from safetensors.torch import load_file

import scripts.modal_matched_memory as worker
from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from architectures.taal.qwen.configuration import TaalQwen3Config
from evaluation.storage import atomic_json, file_sha256
from training.checkpoint_storage import copy_checkpoint
from test_acquisition32 import fixture


class MatchedWorkerTests(unittest.TestCase):
    def test_dependent_failure_never_allocates_gpu(self):
        request = dict(name="matched-test-dependency", dataset_sha256="1" * 64,
            source_sha256="2" * 64, suite="varied-answer-eos", hours=.25, attempts=1)
        with TemporaryDirectory() as tmp, patch.object(worker, "Path", side_effect=lambda p: Path(tmp) / str(p).lstrip("/")), \
                patch.object(worker.modal.FunctionCall, "from_id", return_value=MagicMock(get=lambda: {"complete": False})), \
                patch.object(worker.evaluate, "spawn") as spawn, patch.object(worker.artifacts, "commit"):
            result = worker.dependent_evaluate.local(request, "fc-test", "data", "3" * 64, "taal", 0)
            self.assertEqual(result["blocked_by_training"], "fc-test")
            spawn.assert_not_called()

    def test_shard_limits_and_wrong_gpu_routes_fail_before_allocation(self):
        self.assertEqual(sum(worker.evaluation_limits(mode)["shards"] for mode in worker.MODES), 40)
        for mode in worker.MODES:
            limits = worker.evaluation_limits(mode)
            self.assertEqual(limits["rows"] * limits["shards"], 512)
        with patch.object(worker, "claim") as claim:
            for mode, shard in (("taal", 8), ("static", 4), ("best", -1), ("gated-delta", True)):
                with self.assertRaises(ValueError):
                    worker.run_evaluation({}, "p", "h", "d", "m", mode, shard, "cpu")
            with self.assertRaises(ValueError):
                worker.evaluate_fast.local({}, "p", "h", "d", "m", "taal", 0)
            with self.assertRaises(ValueError):
                worker.evaluate.local({}, "p", "h", "d", "m", "static", 0)
            claim.assert_not_called()

    def test_actual_cpu_three_arm_smoke(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent, data, _, tokenizer = fixture(root)
            manifest = json.loads((data / "manifest.json").read_text())
            for split, count in (("train", 128), ("val", 32)):
                path = data / f"{split}.jsonl"
                records = [json.loads(line) for line in path.read_text().splitlines()][:count]
                for i, row in enumerate(records):
                    row.update(example_id=f"{split}-{i}", index=i, group_id=f"{split}-family-{i // 4}", input=row["prompt"], outputs=[row["answer"]])
                path.write_text("".join(json.dumps(r) + "\n" for r in records))
                manifest["files"][split] = {"rows": count, "sha256": file_sha256(path)}
            manifest.update(design_version=worker.DESIGN, config={"kv_window": 128},
                tokenizer_backend=json.loads(tokenizer.backend_tokenizer.to_str()), special_tokens=tokenizer.special_tokens_map)
            atomic_json(data / "manifest.json", manifest)
            (data / "test.jsonl").write_text("SEALED POISON")
            base_state = {k: v for k, v in load_file(parent / "model.safetensors").items() if ".taal." not in k}
            def fresh(config):
                saved = TaalQwen3Config.from_pretrained(parent)
                override = asdict(config.model)
                override.pop("model_id")
                override.pop("revision")
                cfg = TaalQwen3Config.from_dict(saved.to_dict() | override)
                model = TaalQwen3ForCausalLM(cfg)
                model.load_state_dict(base_state, strict=False)
                return model
            def cpu_train(recipe, name, output, deadline, attempt, initial_checkpoint=None, probe_policy="recipe"):
                import training.train as cli
                cuda = types.SimpleNamespace(is_available=lambda: True, set_device=lambda _: None,
                    is_bf16_supported=lambda: True, get_device_name=lambda _: "CPU")
                class CpuTorch:
                    def __getattr__(self, key):
                        if key == "cuda": return cuda
                        if key == "device": return lambda *a, **k: torch.device("cpu")
                        return getattr(torch, key)
                fake = MagicMock()
                fake.id = name
                with patch.object(cli.AutoTokenizer, "from_pretrained", return_value=tokenizer), \
                        patch.object(cli, "torch", CpuTorch()), \
                        patch.object(cli.wandb, "init", return_value=MagicMock(__enter__=lambda _: fake, __exit__=lambda *a: False)), \
                        patch.object(sys, "argv", ["training.train", "--config", str(recipe), "--resume", str(initial_checkpoint), "--probe-policy", "end-only", "--checkpoint-retention", "rolling"]), \
                        patch.dict("os.environ", {"CHECKPOINT_RUN_ID": name}):
                    cli.main()
                return {"returncode": 0}
            request = dict(name="matched-cpu-smoke", dataset_sha256="1" * 64,
                source_sha256="2" * 64, suite="varied-answer-eos", hours=.5, attempts=1)
            with chdir(root), patch.object(worker, "prepare_workspace"), \
                    patch.object(worker.executions, "put", return_value=True), \
                    patch.object(worker.modal, "current_function_call_id", return_value="fc-test"), \
                    patch.object(worker, "initial_checkpoint_source", return_value=parent), \
                    patch.object(worker, "load_model", side_effect=fresh), \
                    patch.object(worker, "train_until_deadline", side_effect=cpu_train), \
                    patch.object(worker.artifacts, "commit"), patch.object(worker.cache, "commit"), \
                    patch("scripts.modal_ruler_numeric.artifacts.commit"):
                result = worker.smoke.local(request, str(parent), file_sha256(parent / "training_metadata.json"),
                    str(data), file_sha256(data / "manifest.json"), device="cpu")
                training_results = {}
                for arm in worker.ARMS:
                    train_request = request | {"name": "matched-cpu-train-" + arm, "hours": 2}
                    with patch.object(worker, "copy_checkpoint", side_effect=lambda src, dst, **kw: copy_checkpoint(src, dst)):
                        training_results[arm] = worker.learn.local(train_request, str(parent),
                            file_sha256(parent / "training_metadata.json"), str(data),
                            file_sha256(data / "manifest.json"), arm, device="cpu")
                    self.assertTrue(training_results[arm]["complete"])
                    self.assertEqual(training_results[arm]["progress"]["step"], 128)
                    self.assertTrue(training_results[arm]["checkpoint"].endswith("step-128-immutable"))
                # Open a synthetic test only after all fixed training selections are complete.
                val = [json.loads(line) for line in (data / "val.jsonl").read_text().splitlines()]
                test_rows = []
                for i in range(512):
                    row = dict(val[i % 32])
                    row.update(example_id=f"test-{i}", index=i)
                    test_rows.append(row)
                path = data / "test.jsonl"
                path.write_text("".join(json.dumps(r) + "\n" for r in test_rows))
                manifest["files"]["test"] = {"rows": 512, "sha256": file_sha256(path)}
                atomic_json(data / "manifest.json", manifest)
                trained = training_results["gated-delta"]
                eval_request = request | {"name": "matched-cpu-eval-gated-delta", "hours": .25}
                with patch.object(worker, "initial_checkpoint_source", return_value=Path(trained["checkpoint"])):
                    evaluated = worker.evaluate_fast.local(eval_request, trained["checkpoint"], trained["metadata_sha256"],
                        str(data), file_sha256(data / "manifest.json"), "gated-delta", 0, device="cpu")
                self.assertTrue(evaluated["complete"])
                self.assertEqual(evaluated["completed"], 128)
                trained = training_results["taal"]
                slow_request = request | {"name": "matched-cpu-eval-taal", "hours": .25}
                with patch.object(worker, "initial_checkpoint_source", return_value=Path(trained["checkpoint"])):
                    evaluated = worker.evaluate.local(slow_request, trained["checkpoint"], trained["metadata_sha256"],
                        str(data), file_sha256(data / "manifest.json"), "taal", 7, device="cpu")
                self.assertTrue(evaluated["complete"])
                self.assertEqual(evaluated["completed"], 64)
                self.assertEqual(evaluated["hard_seconds"], 900)
            self.assertTrue(result["complete"])
            self.assertEqual(set(result["arms"]), set(worker.ARMS))
            for arm, info in result["arms"].items():
                self.assertEqual(info["progress"]["step"], 2)
                self.assertTrue(info["evaluation"]["complete"])
                settings = worker.recipe_settings(parent, data, "recipe-test", arm)
                self.assertEqual(settings["model"]["num_persistent_tokens"], 0)
                self.assertIsNone(settings["training"]["initialize_from_checkpoint"])
                self.assertEqual(settings["optimizer"]["lr"], .0003)
                self.assertEqual(settings["training"]["max_steps"], 128)
