"""True retrieval minibatches: right padding, equal episodes and faithful resume."""

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from jaxtyping import UInt8
import torch
from torch.utils.data import DataLoader

from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from data.dataloader import CausalLMCollator, create_dataloader
from data.retrieval import RetrievalDataset
from training.checkpoints import ModelCheckpoints
from training.config import CausalLMLossConfig, load_config
from training.engine import Accumulation, Progress, forward_batch, train
from training.resume import TrainingState
from training.train import configure_trainable_parameters
from test_acquisition_training import RECIPE, fixture_config, reset_rng
from test_taal_qwen_causal_lm import TaalQwen3CausalLMTests


def rows():
    return [
        {"input_ids": [index + 1, 7, 8] + [10 + index] * (index % 3 + 1) + [39],
         "labels": [-100] * 3 + [10 + index] * (index % 3 + 1) + [39]}
        for index in range(8)
    ]


def training_fixture(config):
    model_config = TaalQwen3CausalLMTests().config(
        execution_precision="fp32", max_persistent_kv_tokens=0,
        memory_max_write_grad_norm=1.0,
    )
    model = TaalQwen3ForCausalLM(model_config)
    model.model.layers[0].taal.residual_gate.data.fill_(0.1)
    parameters = configure_trainable_parameters(model, "taal_only")
    loader = DataLoader(RetrievalDataset(rows(), 19, True, {"fixture": "batch-resume"}),
                        batch_size=config.data.batch_size, num_workers=0,
                        collate_fn=CausalLMCollator(39), generator=torch.Generator().manual_seed(19))
    optimizer = torch.optim.AdamW(parameters, lr=3e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1)
    return model, loader, optimizer, scheduler


class RetrievalMinibatchTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_right_padding_masks_inputs_and_supervision_without_changing_positions(self):
        selected = rows()[:4]
        batch = CausalLMCollator(39)(selected)
        self.assertEqual(batch["input_ids"].shape, (4, 7))
        self.assertEqual(batch["sequence_lengths"].tolist(), [5, 6, 7, 5])
        self.assertEqual(batch["attention_mask"].dtype, torch.bool)
        torch.testing.assert_close(batch["write_mask"], batch["attention_mask"])
        for B, row in enumerate(selected):
            S = len(row["input_ids"])
            self.assertEqual(batch["input_ids"][B, :S].tolist(), row["input_ids"])
            self.assertEqual(batch["labels"][B, :S].tolist(), row["labels"])
            self.assertTrue(bool((batch["labels"][B, S:] == -100).all()))
            self.assertTrue(bool((batch["input_ids"][B, S:] == 39).all()))
        with self.assertRaisesRegex(ValueError, "padding token|pad token"):
            CausalLMCollator()(selected)
        unsupervised = {"input_ids": [1, 2], "labels": [-100, -100]}
        with self.assertRaisesRegex(ValueError, "Each causal-LM"):
            CausalLMCollator(39)([selected[0], unsupervised])

    def test_manifest_loader_keeps_all_rows_and_uses_true_batch_size(self):
        with TemporaryDirectory() as directory:
            config, tokenizer = fixture_config(Path(directory))
            for B in (2, 4):
                config.data.batch_size = B
                config.loss.reduction = "example_mean"
                config.validate()
                loader = create_dataloader(config.data, config.data.train, config.loss, False, 42)
                batches = list(loader)
                self.assertTrue(all(batch["input_ids"].shape[0] == B for batch in batches))
                self.assertEqual(sum(batch["input_ids"].shape[0] for batch in batches), len(loader.dataset.rows))
                self.assertEqual(loader.dataset.cursor, len(loader.dataset.rows))
                expected_pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
                self.assertEqual(loader.collate_fn.pad_token_id, expected_pad)
            config.loss.reduction = "token_mean"
            with self.assertRaisesRegex(ValueError, "equal episode weighting"):
                config.validate()
            # The new default must not alter historical recipe/checkpoint identities.
            original = load_config(RECIPE)
            self.assertNotIn("reduction", original.to_dict()["loss"])

    def test_one_batched_forward_matches_mean_of_independent_episode_losses(self):
        reset_rng()
        config = load_config(RECIPE)
        config.data.batch_size = 2
        config.loss.reduction = "example_mean"
        model, _, _, _ = training_fixture(config)
        selected = rows()[:2]
        batch = CausalLMCollator(39)(selected)
        for eos_weight in (0.0, 1.0, 0.1):
            loss_config = CausalLMLossConfig(eos_weight=eos_weight, reduction="example_mean")
            with patch.object(model, "forward", wraps=model.forward) as forward:
                batched = forward_batch(model, batch, loss_config)
            self.assertEqual(forward.call_count, 1)
            self.assertIsNone(forward.call_args.kwargs["state"])
            self.assertFalse(forward.call_args.kwargs["use_cache"])
            self.assertNotIn("sequence_lengths", forward.call_args.kwargs)
            independent = [forward_batch(model, CausalLMCollator()([row]), loss_config).loss for row in selected]
            torch.testing.assert_close(batched.loss, torch.stack(independent).mean(), atol=1e-6, rtol=1e-6)
            repeated = forward_batch(model, batch, loss_config)
            torch.testing.assert_close(batched.loss, repeated.loss, atol=0, rtol=0)
            metrics = Accumulation()
            metrics.add(batched, batch, sum(map(lambda row: len(row["input_ids"]), selected)))
            result = metrics.metrics("train", loss_config)
            self.assertAlmostEqual(result["train/loss"], batched.loss.item())
            self.assertEqual(metrics.examples, 2)
            self.assertEqual(metrics.padded_tokens, 1)

    def test_partial_true_batch_accumulation_resumes_exactly_and_counts_real_tokens(self):
        with TemporaryDirectory() as directory:
            config = load_config(RECIPE)
            config.data.batch_size = 2
            config.loss.reduction = "example_mean"
            config.training.gradient_accumulation_steps = 2
            config.training.max_steps = 3
            config.training.eval_every_steps = 100
            config.training.eval_at_end = False
            config.checkpoints.save_steps = []
            config.checkpoints.output_dir = directory
            reset_rng()
            reference, full_loader, full_optimizer, full_scheduler = training_fixture(config)
            logs = []
            expected = train(reference, full_loader, [], full_optimizer, full_scheduler, config,
                             torch.device("cpu"), logs.append, lambda: False)
            expected_rng: UInt8[torch.Tensor, "N_rng"] = torch.get_rng_state()
            self.assertEqual(expected.examples_seen, 12)
            self.assertTrue(all(record["train/examples_per_update"] == 4 for record in logs))
            self.assertTrue(any(record["train/padding_tokens_per_update"] > 0 for record in logs))
            self.assertIn("train/example_mean_objective_nll", logs[0])
            self.assertNotIn("train/token_weighted_objective_nll", logs[0])
            reset_rng()
            model, loader, optimizer, scheduler = training_fixture(config)
            progress = Progress()
            calls = [0]
            original = model.forward

            def forward(*args, **kwargs):
                calls[0] += 1
                return original(*args, **kwargs)

            state = TrainingState(optimizer, scheduler, loader)
            with patch.object(model, "forward", side_effect=forward):
                train(model, loader, [], optimizer, scheduler, config, torch.device("cpu"),
                      lambda _: None, lambda: calls[0] >= 3, progress=progress, training_state=state)
            self.assertEqual((progress.step, progress.examples_seen, loader.dataset.cursor), (1, 4, 4))
            order = list(RetrievalDataset(rows(), 19, True, {"fixture": "batch-resume"}))
            self.assertEqual(progress.tokens_seen, sum(len(row["input_ids"]) for row in order[:4]))
            saves = ModelCheckpoints(config, "batch", state, retention="rolling")
            saves.save_final(model, progress, "signal")
            restored, restored_loader, restored_optimizer, restored_scheduler = training_fixture(config)
            restored.load_state_dict(TaalQwen3ForCausalLM.from_pretrained(saves.directory / "final").state_dict())
            resumed = Progress()
            restored_state = TrainingState(restored_optimizer, restored_scheduler, restored_loader)
            restored_state.restore(saves.directory / "final", config, restored, resumed,
                                   ModelCheckpoints(config, "batch", restored_state, retention="rolling"))
            train(restored, restored_loader, [], restored_optimizer, restored_scheduler, config,
                  torch.device("cpu"), lambda _: None, lambda: False, progress=resumed,
                  training_state=restored_state)
            for name, value in reference.state_dict().items():
                torch.testing.assert_close(restored.state_dict()[name], value, atol=0, rtol=0)
            torch.testing.assert_close(torch.get_rng_state(), expected_rng, atol=0, rtol=0)
            self.assertEqual(asdict(resumed), asdict(expected))
            self.assertEqual(restored_loader.dataset.state_dict(), full_loader.dataset.state_dict())
            self.assertEqual(restored_scheduler.state_dict(), full_scheduler.state_dict())
            for index, state_values in full_optimizer.state_dict()["state"].items():
                for name, value in state_values.items():
                    torch.testing.assert_close(restored_optimizer.state_dict()["state"][index][name], value, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
