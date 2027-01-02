"""Matched exposure schedules use real tokenized rows without touching test data."""

from collections import Counter
import copy
import json
import importlib
import os
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from transformers import AutoTokenizer
import yaml

from data.dataloader import create_dataloader
from architectures.taal.qwen.configuration import TaalQwen3Config
from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from evaluation.storage import file_sha256
from training.checkpoint_storage import checkpoint_metadata
from tests.test_balanced_retrieval import tiny_tokenizer
from data.retrieval import load_retrieval_splits
from scripts.modal_multiepoch_retrieval import ARMS, continuation_recipe, make_dataset, select_pairs
from training.config import load_config
from training.legacy.retrieval_validation import RetrievalValidation


class MultiEpochTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        recipe = yaml.safe_load(Path('training/configs/taal/varied_retrieval_input_rmsnorm.yaml').read_text())
        recipe['loss'].update(eos_weight=1.0, reduction='example_mean')
        cls.parent = {'training_config': recipe}
        cls.tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B-Base',
            revision='da87bfb608c14b7cf20ba1ce41287e8de496c0cd', local_files_only=True)

    def test_real_dataset_configs_probes_and_schedule(self):
        schedules = {}
        for arm in ARMS:
            with self.subTest(arm=arm), TemporaryDirectory() as directory:
                root = Path(directory)
                manifest = make_dataset('data/varied_retrieval', root / 'data', arm)
                settings = continuation_recipe(self.parent, Path('immutable-parent'), root / 'data', arm)
                path = root / 'recipe.yaml'; path.write_text(yaml.safe_dump(settings))
                config = load_config(path)
                splits, _ = load_retrieval_splits(config.data)
                train = splits['train']
                self.assertEqual(len(train), 1024)
                self.assertEqual(len(set(r['example_id'] for r in train)), 1024)
                counts = Counter(r['metadata']['source_example_id'] for r in train)
                self.assertEqual(len(counts), 256)
                self.assertEqual(Counter(counts.values()), {4:256} if arm=='direct' else {11:32,3:224})
                schedules[arm] = [r['metadata']['source_example_id'] for r in train]
                self.assertTrue(all(len(r['input_ids'])<=320 for r in train))
                self.assertTrue(all(r['metadata']['verified_gap_tokens']>128 for r in train))
                self.assertEqual(config.training.max_steps,64)
                self.assertEqual(config.training.eval_every_steps,16)
                self.assertEqual(config.optimizer.lr,.0012)
                self.assertEqual(config.loss.prompt_weight,.1 if arm=='curriculum-ntp' else 0)
                loader=create_dataloader(config.data,config.data.train,config.loss,False,42)
                batches=list(loader)
                self.assertEqual(len(batches),64)
                validation=RetrievalValidation(config,self.tokenizer,root/'checkpoints')
                self.assertEqual(len(validation.rows['train']),4)
                self.assertEqual(len(validation.rows['val']),2)
                self.assertEqual(manifest['continuation_design']['unique_training_rows'],256)
        self.assertEqual(schedules['curriculum'],schedules['curriculum-ntp'])
        self.assertEqual(set(schedules['direct']),set(schedules['curriculum']))

    def test_parent_not_mutated_and_batch_scaling(self):
        before=copy.deepcopy(self.parent)
        settings=continuation_recipe(self.parent,Path('parent'),Path('data'),'direct',32)
        self.assertEqual(self.parent,before)
        self.assertEqual(settings['training']['max_steps'],32)
        self.assertAlmostEqual(settings['optimizer']['lr'],.0012*2**.5)

    def test_insufficient_data_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'Not enough'):
            select_pairs([])


class MultiEpochEntryPointTests(unittest.TestCase):
    def test_actual_entrypoint_parent_load_probe_save_and_resume_all_arms(self):
        torch.set_num_threads(1)
        trainer = importlib.import_module("training.train")

        class CpuTorch:
            cuda = SimpleNamespace(is_available=lambda: True, set_device=lambda device: None,
                                   is_bf16_supported=lambda: True, get_device_name=lambda device: "CPU integration fixture")
            def device(self, kind, index=0):
                return torch.device("cpu")
            def __getattr__(self, name):
                return getattr(torch, name)

        tokenizer = tiny_tokenizer()
        parent_recipe = yaml.safe_load(Path("training/configs/taal/varied_retrieval_input_rmsnorm.yaml").read_text())
        parent_recipe["loss"].update(eos_weight=1.0, reduction="example_mean")
        for arm in ARMS:
            with self.subTest(arm=arm), TemporaryDirectory() as directory:
                root = Path(directory)
                dataset = root / "data"
                manifest = make_dataset("data/varied_retrieval", dataset, arm)
                # Keep the exact exposure order and B16. Substitute a tiny byte
                # tokenizer/model and short prompts only to bound CPU runtime.
                # This exercises IO/control flow, not GPU fit or eviction quality.
                manifest["tokenizer_backend"] = json.loads(tokenizer.backend_tokenizer.to_str())
                manifest["special_tokens"] = tokenizer.special_tokens_map
                for split in ("train", "val"):
                    path = dataset / f"{split}.jsonl"
                    records = [json.loads(line) for line in path.read_text().splitlines()]
                    for row in records:
                        row["prompt"] = "Read the value. Answer:"
                        prompt = tokenizer.encode(row["prompt"], add_special_tokens=False)
                        answer = tokenizer.encode(" " + row["answer"], add_special_tokens=False)
                        row["prompt_input_ids"] = prompt
                        row["input_ids"] = prompt + answer + [tokenizer.eos_token_id]
                        row["labels"] = [-100] * len(prompt) + answer + [tokenizer.eos_token_id]
                        row["metadata"].update(fact_token_spans=[], query_start_token=0,
                                               verified_gap_tokens=0, answer_token_count=len(answer))
                    path.write_text("".join(json.dumps(row) + "\n" for row in records))
                    manifest["files"][split]["sha256"] = file_sha256(path)
                (dataset / "manifest.json").write_text(json.dumps(manifest))
                settings = continuation_recipe({"training_config": parent_recipe}, root / "parent", dataset, arm)
                settings["model"]["memory_dim"] = 4
                settings["training"].update(max_steps=2, eval_every_steps=1)
                settings["validation"]["probe_max_new_tokens"] = 2
                settings["checkpoints"].update(output_dir=str(root / "checkpoints"), save_steps=[1])
                recipe = root / "recipe.yaml"
                recipe.write_text(yaml.safe_dump(settings))
                config = load_config(recipe)
                model_settings = asdict(config.model)
                model_settings.pop("model_id")
                model_settings.pop("revision")
                model_config = TaalQwen3Config(vocab_size=len(tokenizer), hidden_size=8,
                    intermediate_size=12, num_hidden_layers=1, num_attention_heads=2,
                    num_key_value_heads=1, head_dim=4, eos_token_id=tokenizer.eos_token_id,
                    **model_settings)
                model_config._attn_implementation = "sdpa"
                model = TaalQwen3ForCausalLM(model_config)
                model.model.layers[0].taal.residual_gate.data.fill_(0.05)
                model.save_pretrained(root / "parent")
                tokenizer.save_pretrained(root / "parent")
                run = MagicMock()
                run.__enter__.return_value = run
                run_name = "cpu-multiepoch-" + arm
                args = ["training.train", "--config", str(recipe), "--probe-policy", "recipe",
                        "--checkpoint-retention", "rolling", "--recovery-every-steps", "1"]
                environment = {"CHECKPOINT_RUN_ID": run_name, "WORLD_SIZE": "1",
                               "FWM_TRAINING_METRICS": str(root / "metrics.jsonl")}
                with patch.object(trainer, "torch", CpuTorch()), \
                     patch.object(trainer.AutoTokenizer, "from_pretrained", return_value=tokenizer), \
                     patch.object(trainer.wandb, "init", return_value=run), patch.object(trainer.signal, "signal"), \
                     patch.dict(os.environ, environment):
                    with patch("sys.argv", args + ["--stop-after-step", "1"]):
                        trainer.main()
                    final = root / "checkpoints" / run_name / "final"
                    first = checkpoint_metadata(final)
                    self.assertEqual(first["progress"]["step"], 1)
                    state = torch.load(final / "trainer_state.pt", weights_only=False)
                    self.assertTrue(state["optimizer"]["state"])
                    self.assertEqual(state["data"]["cursor"], 16)
                    self.assertFalse(state["data"]["shuffle"])
                    with patch("sys.argv", args + ["--resume", str(final)]):
                        trainer.main()
                saved = checkpoint_metadata(final)
                self.assertEqual(saved["progress"]["step"], 2)
                self.assertEqual(saved["progress"]["examples_seen"], 32)
                resumed_state = torch.load(final / "trainer_state.pt", weights_only=False)
                self.assertEqual(resumed_state["data"]["cursor"], 32)
                self.assertEqual(saved["progress"]["skipped_updates"], 0)
                self.assertEqual(saved["training_config"]["loss"].get("prompt_weight", 0), 0.1 if arm == "curriculum-ntp" else 0)
                restored = TaalQwen3ForCausalLM.from_pretrained(final, local_files_only=True)
                self.assertEqual(restored.config.memory_dim, 4)
                self.assertTrue((final.parent / "current/trainer_state.pt").exists())
                self.assertTrue((final.parent / "best/training_metadata.json").exists())
                self.assertTrue((final.parent / "probes/step-2/val/memory_traces/manifest.json").exists())
                metrics = [json.loads(line)["metrics"] for line in (root / "metrics.jsonl").read_text().splitlines()]
                self.assertTrue(any("val/probe_greedy_accuracy" in row for row in metrics))
                if arm == "curriculum-ntp":
                    self.assertTrue(any("train/prompt_loss" in row for row in metrics))
