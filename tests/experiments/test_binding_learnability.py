"""Fixed-pair acquisition integrity and fresh-stage configuration checks."""

import copy
import json
import importlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from transformers import AutoTokenizer
import torch
import yaml

from data.retrieval import RetrievalDataset, load_retrieval_splits
from data.dataloader import create_dataloader
from scripts.modal_binding_learnability import binding_dataset, binding_limits, binding_recipe, binding_rows, update_timing
from training.config import load_config
from architectures.taal.qwen.configuration import TaalQwen3Config
from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from training.checkpoint_storage import checkpoint_metadata
from scripts.varied_retrieval import generation
from scripts.modal_memory_likelihood import run_diagnostic
from scripts.varied_retrieval_early_audit import counterfactual_pairs
from evaluation.storage import read_results


ROOT = Path(__file__).resolve().parents[2]


def parent_metadata():
    recipe = yaml.safe_load((ROOT / "training/configs/taal/varied_retrieval_input_rmsnorm.yaml").read_text())
    recipe["data"]["batch_size"] = 16
    recipe["optimizer"]["lr"] = 0.0012
    recipe["loss"]["reduction"] = "example_mean"
    recipe["loss"]["objective"] = "causal_lm"
    return {"progress": {"step": 44}, "training_config": recipe}


class BindingRecipeTests(unittest.TestCase):
    def test_new_stage_preserves_memory_math_but_resets_training_on_new_data(self):
        parent = parent_metadata()
        original = copy.deepcopy(parent)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            recipe = binding_recipe(parent, root / "step-44-immutable", root / "dataset")
            path = root / "recipe.yaml"
            path.write_text(yaml.safe_dump(recipe))
            config = load_config(path)
        self.assertEqual(parent, original)
        self.assertEqual(recipe["model"], original["training_config"]["model"])
        self.assertEqual(config.training.initialize_from_checkpoint, str(root / "step-44-immutable"))
        self.assertIsNone(config.training.initial_taal_gate)
        self.assertEqual(config.data.batch_size, 4)
        self.assertEqual(config.optimizer.lr, 0.0012 * (4 / 16) ** 0.5)
        self.assertEqual(config.training.gradient_accumulation_steps, 1)
        self.assertEqual(config.loss.eos_weight, 0)
        self.assertEqual(config.validation.probe_families, 2)
        self.assertFalse(config.training.eval_at_end)
        self.assertFalse(config.checkpoints.save_best)
        self.assertTrue(config.checkpoints.save_training_state)

    def test_wrong_parent_fails_before_training(self):
        parent = parent_metadata()
        parent["progress"]["step"] = 21
        with self.assertRaisesRegex(ValueError, "step44"):
            binding_recipe(parent, Path("parent"), Path("dataset"))

    def test_eos_followup_changes_objective_only_and_has_bounded_budget(self):
        parent = {"progress": {"step": 78}, "training_config": binding_recipe(parent_metadata(), Path("parent44"), Path("old-data"))}
        recipe = binding_recipe(parent, Path("parent78"), Path("new-data"), 1.0)
        self.assertEqual(recipe["model"], parent["training_config"]["model"])
        self.assertEqual(recipe["optimizer"], parent["training_config"]["optimizer"])
        self.assertEqual(recipe["loss"], parent["training_config"]["loss"] | {"eos_weight": 1.0})
        self.assertEqual(binding_limits(1.0, 20, 30), (1200, 1800))
        self.assertEqual(binding_limits(0.0, 75, 90), (4500, 5400))
        for settings in ((1.0, 20, 29), (1.0, 76, 90), (2.0, 20, 30)):
            with self.assertRaises(ValueError):
                binding_limits(*settings)

    def test_first_three_timing_uses_completed_update_measurements(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.jsonl"
            path.write_text("\n".join(json.dumps({"metrics": {
                "train/step": step, "timing/update_wall_s_excluding_probes_checkpoints": seconds,
            }}) for step, seconds in ((1, 11), (2, 8), (3, 9), (4, 100))))
            result = update_timing(path)
        self.assertEqual(result["median_update_seconds"], 9)
        self.assertEqual(len(result["first_three_updates"]), 3)


class ActualTokenizerBindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.tokenizer = AutoTokenizer.from_pretrained(
                "Qwen/Qwen3-0.6B-Base", revision="da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
                local_files_only=True,
            )
        except OSError as error:
            raise unittest.SkipTest("Actual Qwen tokenizer unavailable locally") from error

    def test_actual_tokenizer_same_filler_remaps_and_repeat_each_complete_batch(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = binding_dataset(self.tokenizer, root / "dataset")
            self.assertEqual(binding_dataset(self.tokenizer, root / "dataset"), manifest)
            recipe = binding_recipe(parent_metadata(), root / "step-44-immutable", root / "dataset")
            path = root / "recipe.yaml"
            path.write_text(yaml.safe_dump(recipe))
            config = load_config(path)
            splits, _ = load_retrieval_splits(config.data)
            train = splits["train"]
            self.assertEqual(len(train), 4)
            self.assertTrue(all(row["metadata"]["verified_gap_tokens"] == 192 for row in train))
            for left, right in (train[:2], train[2:]):
                start, end = left["metadata"]["fact_token_spans"][0]
                self.assertEqual(left["metadata"]["fact_token_spans"], right["metadata"]["fact_token_spans"])
                self.assertEqual(left["prompt_input_ids"][:start], right["prompt_input_ids"][:start])
                self.assertEqual(left["prompt_input_ids"][end:], right["prompt_input_ids"][end:])
                self.assertNotEqual(left["answer"], right["answer"])
                self.assertEqual(len(left["input_ids"]), len(right["input_ids"]))
            dataset = RetrievalDataset(train, 42, False, "tiny-binding")
            for epoch in range(3):
                dataset.set_epoch(epoch)
                self.assertEqual(list(dataset), train)
            for records in (config.data.train, config.data.val):
                loader = create_dataloader(config.data, records, config.loss, True, config.training.seed)
                batches = list(loader)
                self.assertEqual(len(batches), 1)
                batch = batches[0]
                self.assertEqual(tuple(batch["input_ids"].shape), (4, 244))
                self.assertEqual(batch["sequence_lengths"].tolist(), [234, 234, 244, 244])
                self.assertTrue(torch.equal(batch["write_mask"], batch["attention_mask"]))
                self.assertTrue((batch["labels"][~batch["attention_mask"]] == -100).all())
                expected = splits[records.split]
                for i, row in enumerate(expected):
                    length = len(row["input_ids"])
                    self.assertEqual(batch["input_ids"][i, :length].tolist(), row["input_ids"])
                    self.assertEqual(batch["labels"][i, :length].tolist(), row["labels"])
            train_path = root / "dataset/train.jsonl"
            train_path.write_text(train_path.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "already differs"):
                binding_dataset(self.tokenizer, root / "dataset")

    def test_unequal_answer_token_lengths_are_rejected(self):
        with patch("scripts.modal_binding_learnability.PAIRS", (("words", "amber", "silver river"),)):
            with self.assertRaisesRegex(ValueError, "equal-length"):
                binding_rows(self.tokenizer, "train")

    def test_real_trainer_initialization_updates_and_rolling_checkpoint_on_cpu(self):
        self.run_real_trainer(0.0)

    def test_eos_followup_real_trainer_and_final_audits_on_cpu(self):
        self.run_real_trainer(1.0)

    def run_real_trainer(self, eos_weight):
        trainer = importlib.import_module("training.train")
        class CpuTorch:
            cuda = SimpleNamespace(is_available=lambda: True, set_device=lambda device: None,
                                   is_bf16_supported=lambda: True, get_device_name=lambda device: "CPU integration fixture")
            def device(self, kind, index=0):
                return torch.device("cpu")
            def __getattr__(self, name):
                return getattr(torch, name)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            binding_dataset(self.tokenizer, root / "dataset")
            parent = parent_metadata()
            if eos_weight:
                parent = {"progress": {"step": 78}, "training_config": binding_recipe(parent, root / "step-44", root / "old-data")}
            recipe = binding_recipe(parent, root / "parent-immutable", root / "dataset", eos_weight)
            # Bound runtime and substitute only the model size; token IDs, B4,
            # masks, loss, optimizer, validation setup and checkpoint code are real.
            recipe["training"]["max_steps"] = 2
            recipe["training"]["eval_every_steps"] = 2
            recipe["checkpoints"]["output_dir"] = str(root / "checkpoints")
            path = root / "recipe.yaml"
            path.write_text(yaml.safe_dump(recipe))
            model_config = TaalQwen3Config(
                vocab_size=len(self.tokenizer), hidden_size=8, intermediate_size=12,
                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=4,
                working_memory_size=128, max_persistent_kv_tokens=0, memory_dim=4,
                memory_depth=2, memory_chunk_size=1, memory_conv_kernel_size=4,
                num_persistent_tokens=8, memory_pre_rmsnorm=True, memory_max_write_grad_norm=1.0,
                execution_precision="fp32", eos_token_id=self.tokenizer.eos_token_id,
            )
            model_config._attn_implementation = "sdpa"
            model = TaalQwen3ForCausalLM(model_config)
            run = MagicMock()
            run.__enter__.return_value = run
            args = ["training.train", "--config", str(path), "--probe-policy", "end-only",
                    "--checkpoint-retention", "rolling", "--recovery-every-steps", "1"]
            environment = {"CHECKPOINT_RUN_ID": "cpu-binding-integration", "WORLD_SIZE": "1",
                           "FWM_TRAINING_METRICS": str(root / "metrics.jsonl")}
            with patch.object(trainer, "torch", CpuTorch()), patch.object(trainer, "load_model", return_value=model), \
                 patch.object(trainer.AutoTokenizer, "from_pretrained", return_value=self.tokenizer), \
                 patch.object(trainer.wandb, "init", return_value=run), patch.object(trainer.signal, "signal"), \
                 patch("sys.argv", args), patch.dict(os.environ, environment):
                trainer.main()
            final = root / "checkpoints/cpu-binding-integration/final"
            saved = checkpoint_metadata(final)
            self.assertEqual(saved["progress"]["step"], 2)
            self.assertEqual(saved["progress"]["examples_seen"], 8)
            state = torch.load(final / "trainer_state.pt", weights_only=False)
            self.assertTrue(state["optimizer"]["state"])
            self.assertTrue((final / "tokenizer.json").exists())
            self.assertTrue((final.parent / "current/trainer_state.pt").exists())
            self.assertFalse((final.parent / "best").exists())
            restored = TaalQwen3ForCausalLM.from_pretrained(final, local_files_only=True).eval()
            rows = load_retrieval_splits(load_config(path).data)[0]["train"]
            for label, scale in (("reads-on", 1.0), ("reads-off", 0.0)):
                audit = root / label
                self.assertTrue(generation(restored, self.tokenizer, {"checkpoint": str(final), "tokenizer": str(final)}, rows,
                                           audit, SimpleNamespace(stopped=lambda: False), scale,
                                           root / "dataset/manifest.json"))
                predictions = read_results(audit / "predictions.jsonl", "example_id")
                self.assertEqual(counterfactual_pairs(rows, predictions)["questions"], 4)
                self.assertTrue((audit / "memory_traces/manifest.json").exists())
            likelihood = run_diagnostic(restored, self.tokenizer, rows, root / "likelihood", float("inf"),
                                        mode="clean-remap", scope="CPU tiny-model fixture; not research results")
            self.assertTrue(likelihood["complete"])
            self.assertEqual(len(likelihood["cases"]), 16)
