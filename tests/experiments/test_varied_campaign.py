"""Matched campaign exposure, recipe isolation, and epoch-boundary recovery."""

from contextlib import ExitStack, contextmanager
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
import yaml

from scripts.varied_retrieval import pipeline
from scripts.varied_retrieval_preflight import ARMS, CAMPAIGN_ARMS, check_recipes, epoch_steps
from training.config import load_config


RECIPES = Path("training/configs/taal")


class VariedCampaignTests(unittest.TestCase):
    def test_six_arms_preserve_the_existing_eos_pair(self):
        self.assertEqual(ARMS, ("answer_only", "answer_eos"))
        self.assertEqual(check_recipes()["changed_fields"], ["loss.eos_weight", "wandb.name"])
        self.assertEqual(len(CAMPAIGN_ARMS), 6)
        for arm in CAMPAIGN_ARMS:
            with self.subTest(arm=arm):
                checked = check_recipes(arm)
                self.assertEqual(checked["successful_examples_per_epoch"], 2048)
                self.assertEqual(checked["precision"], "fp32")
        with self.assertRaisesRegex(ValueError, "Unknown"):
            check_recipes("not-a-recipe")

    def test_ga2_matches_examples_warmup_and_probe_exposure(self):
        reference = load_config(RECIPES / "varied_retrieval_answer_only.yaml")
        paired = load_config(RECIPES / "varied_retrieval_paired_ga2.yaml")
        self.assertEqual(epoch_steps(reference), (2048, 4096, 6144))
        self.assertEqual(epoch_steps(paired), (1024, 2048, 3072))
        self.assertEqual(paired.data.batch_size, 1)
        self.assertEqual(paired.training.gradient_accumulation_steps, 2)
        self.assertEqual(paired.training.max_steps * 2, reference.training.max_steps)
        self.assertEqual(paired.scheduler.warmup_steps * 2, reference.scheduler.warmup_steps)
        self.assertEqual(paired.training.eval_every_steps * 2, reference.training.eval_every_steps)
        self.assertAlmostEqual(paired.optimizer.lr, reference.optimizer.lr * math.sqrt(2))
        for field in ("beta1", "beta2", "eps"):
            self.assertEqual(getattr(paired.optimizer, field), getattr(reference.optimizer, field))
        self.assertIn("LR-only", check_recipes("paired_ga2")["batch_scaling"])

    def test_epoch_schedule_rejects_changed_exposure_or_missing_checkpoint(self):
        paired = load_config(RECIPES / "varied_retrieval_paired_ga2.yaml")
        with self.assertRaisesRegex(ValueError, "complete gradient-accumulation"):
            epoch_steps(paired, 2047)
        paired.training.max_steps = 6144
        with self.assertRaisesRegex(ValueError, "three matched"):
            epoch_steps(paired)
        paired.training.max_steps = 3072
        paired.checkpoints.save_steps.remove(1024)
        with self.assertRaisesRegex(ValueError, "retained full-state"):
            epoch_steps(paired)

    def test_selected_arm_rejects_an_undeclared_second_intervention(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference = (RECIPES / "varied_retrieval_answer_only.yaml").read_text()
            (root / "varied_retrieval_answer_only.yaml").write_text(reference)
            path = root / "varied_retrieval_input_rmsnorm.yaml"
            config = yaml.safe_load((RECIPES / path.name).read_text())
            path.write_text(yaml.safe_dump(config))
            with patch("scripts.varied_retrieval_preflight.RECIPE_ROOT", root):
                self.assertEqual(check_recipes("input_rmsnorm")["epoch_steps"], [2048, 4096, 6144])
                config["model"]["memory_mlp_output_layernorm"] = True
                path.write_text(yaml.safe_dump(config))
                with self.assertRaisesRegex(ValueError, "declared matched intervention"):
                    check_recipes("input_rmsnorm")

    @contextmanager
    def pipeline_fixture(self, arm="paired_ga2"):
        with TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory)
            recipes = root / "recipes"
            recipes.mkdir()
            for name in CAMPAIGN_ARMS:
                path = RECIPES / f"varied_retrieval_{name}.yaml"
                recipe = yaml.safe_load(path.read_text())
                recipe["checkpoints"]["output_dir"] = str(root / "checkpoints")
                (recipes / path.name).write_text(yaml.safe_dump(recipe))
            config = load_config(recipes / f"varied_retrieval_{arm}.yaml")
            step = epoch_steps(config)[0]
            checkpoint = root / f"checkpoints/run-train/step-{step}"
            stack.enter_context(patch("scripts.varied_retrieval.RECIPE_ROOT", recipes))
            stack.enter_context(patch("scripts.varied_retrieval_preflight.RECIPE_ROOT", recipes))
            stack.enter_context(patch("scripts.varied_retrieval.check_inputs", return_value={"files": {"train": {"rows": 2048}}}))
            stack.enter_context(patch("scripts.varied_retrieval.file_sha256", return_value="dataset"))
            stack.enter_context(patch("scripts.varied_retrieval.validate_checkpoint", return_value={
                "progress": {"step": step, "examples_seen": 2050, "skipped_updates": 1},
            }))
            yield root / "run", checkpoint, stack

    def test_timeout_at_exact_target_resumes_audit_without_retraining(self):
        with self.pipeline_fixture() as (output, checkpoint, stack):
            def train_to_boundary(*args, **kwargs):
                checkpoint.mkdir(parents=True)
                return True

            train = stack.enter_context(patch("scripts.varied_retrieval.run_segment", side_effect=train_to_boundary))
            load = stack.enter_context(patch("scripts.varied_retrieval.AutoTokenizer.from_pretrained", side_effect=RuntimeError("audit-start")))
            execution = stack.enter_context(patch("scripts.retrieval_exposure_audit.Execution.current"))
            execution.return_value.resume_later.side_effect = SystemExit(75)
            with self.assertRaises(SystemExit) as interrupted:
                pipeline(output, "epoch-1", "paired_ga2", "fixture", 0, torch.device("cpu"))
            self.assertEqual(interrupted.exception.code, 75)
            self.assertEqual(train.call_args.kwargs["stop_after_step"], 1024)
            load.assert_not_called()
            self.assertFalse((output / "jobs/epoch-1/complete.json").exists())
            progress = json.loads((output / "jobs/epoch-1/training.json").read_text())
            self.assertEqual(progress["updates_per_epoch"], 1024)
            self.assertEqual(progress["gradient_accumulation_steps"], 2)
            self.assertGreater(progress["actual_dataset_passes"], 1)
            with self.assertRaisesRegex(RuntimeError, "audit-start"):
                pipeline(output, "epoch-1", "paired_ga2", "fixture", 1, torch.device("cpu"))
            self.assertEqual(train.call_count, 1)

    def test_ga2_requires_its_own_previous_epoch_target(self):
        with self.pipeline_fixture() as (output, checkpoint, stack):
            prior = output / "jobs/epoch-1/complete.json"
            prior.parent.mkdir(parents=True)
            prior.write_text(json.dumps({"complete": True, "save_traces": True, "step": 2048}))
            train = stack.enter_context(patch("scripts.varied_retrieval.run_segment"))
            with self.assertRaisesRegex(ValueError, "preceding epoch"):
                pipeline(output, "epoch-2", "paired_ga2", "fixture", 0, torch.device("cpu"))
            train.assert_not_called()

    def test_explicit_cloud_continuation_preserves_original_receipt(self):
        with self.pipeline_fixture("answer_only") as (output, checkpoint, stack):
            checkpoint.mkdir(parents=True)
            stack.enter_context(patch("scripts.varied_retrieval.AutoTokenizer.from_pretrained", side_effect=RuntimeError("audit-start")))
            stack.enter_context(patch("scripts.varied_retrieval.allocation_metadata", side_effect=lambda value: dict(value, provider="modal")))
            environment = {"FWM_EXECUTION_PROVIDER": "modal", "FWM_MAX_ATTEMPTS": "2", "FWM_ALLOCATION_ID": "old-epoch-1-0"}
            with patch.dict("os.environ", environment):
                with self.assertRaisesRegex(RuntimeError, "audit-start"):
                    pipeline(output, "epoch-1", "answer_only", "old-job", 0, torch.device("cpu"))
            job = output / "jobs/epoch-1/job.json"
            original = job.read_bytes()
            environment.update({"FWM_MAX_ATTEMPTS": "0", "FWM_ALLOCATION_ID": "new-epoch-1-1", "FWM_CONTINUATION_FROM_SOURCE": "a" * 64})
            with patch.dict("os.environ", environment):
                with self.assertRaisesRegex(RuntimeError, "audit-start"):
                    pipeline(output, "epoch-1", "answer_only", "new-job", 1, torch.device("cpu"))
            self.assertEqual(job.read_bytes(), original)
            phase = output / "jobs/epoch-1"
            self.assertTrue((phase / "runtime-attempt-old-epoch-1-0.json").is_file())
            self.assertTrue((phase / "runtime-attempt-new-epoch-1-1.json").is_file())
            receipt = json.loads((phase / "continuation-new-epoch-1-1.json").read_text())
            self.assertEqual(receipt["current_allocation"]["max_allocations"], 0)
            self.assertEqual(receipt["previous_allocation"]["max_allocations"], 2)


if __name__ == "__main__":
    unittest.main()
