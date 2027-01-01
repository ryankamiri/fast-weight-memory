import copy
from dataclasses import asdict
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader

from architectures.taal.qwen.configuration import TaalQwen3Config
from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from data.dataloader import CausalLMCollator
from data.retrieval import RetrievalDataset
from evaluation.storage import file_sha256
from scripts.modal_chunk8_lr_resume import fork_resume_checkpoint
from training.checkpoints import ModelCheckpoints
from training.checkpoint_storage import checkpoint_metadata
from training.config import load_config
from training.engine import Progress, build_scheduler, train
from training.optimization import build_optimizer
from training.resume import TrainingState
from training.train import configure_trainable_parameters, load_initial_checkpoint


def make_loader(batch_size=16, row_count=64):
    rows = [{'input_ids': [1, 2, i % 20 + 3, 39], 'labels': [-100, -100, i % 20 + 3, 39]}
            for i in range(row_count)]
    dataset = RetrievalDataset(rows, 42, True, {'fixed_dataset_hash': 'same-across-branches'})
    return DataLoader(dataset, batch_size=batch_size, collate_fn=CausalLMCollator(39),
                      generator=torch.Generator().manual_seed(42))


def assert_tree_equal(case, left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, dict):
        case.assertEqual(left.keys(), right.keys())
        for key in left:
            assert_tree_equal(case, left[key], right[key])
    elif isinstance(left, (list, tuple)):
        case.assertEqual(len(left), len(right))
        for a, b in zip(left, right, strict=True):
            assert_tree_equal(case, a, b)
    else:
        case.assertEqual(left, right)


def make_parent(root, steps=2, vocab_size=40, eos_token_id=39, data_config=None, row_count=64, chunk_size=8):
    config = load_config(Path(__file__).resolve().parents[1] / 'training/configs/taal/varied_retrieval_input_rmsnorm.yaml')
    if data_config is not None:
        config.data = copy.deepcopy(data_config)
    config.model.memory_chunk_size = chunk_size
    config.model.memory_dim = 4
    config.data.batch_size = 16
    config.optimizer.lr = 0.0012
    config.scheduler.warmup_steps = 0
    config.scheduler.final_lr = 0.0012
    config.training.max_steps = steps
    config.training.gradient_checkpointing = False
    config.training.eval_at_end = False
    config.checkpoints.output_dir = str(root / 'checkpoints')
    config.checkpoints.save_steps = []
    config.loss.eos_weight = 1.0
    config.loss.reduction = "example_mean"
    fields = asdict(config.model)
    fields.pop('model_id'); fields.pop('revision')
    model_config = TaalQwen3Config(vocab_size=vocab_size, eos_token_id=eos_token_id, hidden_size=8, intermediate_size=12,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=4, **fields)
    model_config._attn_implementation = 'sdpa'
    model = TaalQwen3ForCausalLM(model_config)
    configure_trainable_parameters(model, 'taal_only')
    loader = make_loader(row_count=row_count)
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    state = TrainingState(optimizer, scheduler, loader)
    progress = Progress()
    train(model, loader, [], optimizer, scheduler, config, torch.device('cpu'), lambda _: None,
          lambda: False, progress=progress, training_state=state, probe_policy='end-only')
    saves = ModelCheckpoints(config, 'parent', state, retention='rolling')
    saves.save_final(model, progress, 'completed')
    parent = saves.directory / 'final'
    return config, parent


class Chunk8LRResumeTests(unittest.TestCase):
    def test_real_training_restore_preserves_moments_rng_cursor_and_changes_only_lr(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        random.seed(42)
        np.random.seed(42)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config, parent = make_parent(root)
            digest = file_sha256(parent / 'trainer_state.pt')
            original = torch.load(parent / 'trainer_state.pt', weights_only=False)
            self.assertEqual(original['data']['cursor'], 32)
            self.assertTrue(original['optimizer']['state'])
            continued = []
            for lr in (0.0012, 0.0006):
                branch, recipe = root / f'branch-{lr}', root / f'recipe-{lr}.yaml'
                fork_resume_checkpoint(parent, branch, lr, 3, recipe)
                fork = torch.load(branch / 'trainer_state.pt', weights_only=False)
                for key in ('progress', 'rng', 'data', 'loader_rng', 'best_metric_value',
                            'saved_steps', 'trainable_parameters'):
                    assert_tree_equal(self, fork[key], original[key])
                assert_tree_equal(self, fork['optimizer']['state'], original['optimizer']['state'])
                self.assertEqual(fork['scheduler']['last_epoch'], original['scheduler']['last_epoch'])
                self.assertEqual(fork['scheduler']['_step_count'], original['scheduler']['_step_count'])
                for group in fork['optimizer']['param_groups']:
                    self.assertEqual(group['lr'], lr)
                branch_config = load_config(recipe)
                restored = load_initial_checkpoint(branch_config, branch)
                configure_trainable_parameters(restored, 'taal_only')
                new_loader = make_loader()
                new_optimizer = build_optimizer(restored, branch_config)
                new_scheduler = build_scheduler(new_optimizer, branch_config)
                restored_state = TrainingState(new_optimizer, new_scheduler, new_loader)
                restored_progress = Progress()
                restored_saves = ModelCheckpoints(branch_config, f'resumed-{lr}', restored_state)
                restored_state.restore(branch, branch_config, restored, restored_progress, restored_saves)
                self.assertEqual(asdict(restored_progress), original['progress'])
                self.assertEqual(new_loader.dataset.state_dict(), original['data'])
                assert_tree_equal(self, new_optimizer.state_dict()['state'], original['optimizer']['state'])
                torch.testing.assert_close(torch.get_rng_state(), original['rng']['torch'], atol=0, rtol=0)
                train(restored, new_loader, [], new_optimizer, new_scheduler, branch_config,
                      torch.device('cpu'), lambda _: None, lambda: False, progress=restored_progress,
                      training_state=restored_state, probe_policy='end-only')
                self.assertEqual(restored_progress.step, 3)
                self.assertEqual(new_loader.dataset.cursor, 48)
                self.assertTrue(all(group['lr'] == lr for group in new_optimizer.param_groups))
                continued.append((restored, new_optimizer, new_scheduler, new_loader, restored_progress))
                wrong = copy.deepcopy(branch_config)
                wrong.optimizer.lr = 0.0009
                with self.assertRaisesRegex(ValueError, 'Resume recipe differs'):
                    restored_state.restore(branch, wrong, restored, restored_progress, restored_saves)
            # The unchanged-LR branch must match an ordinary strict resume exactly.
            config.training.max_steps = 3
            reference = load_initial_checkpoint(config, parent)
            configure_trainable_parameters(reference, 'taal_only')
            ref_loader = make_loader(); ref_optimizer = build_optimizer(reference, config)
            ref_scheduler = build_scheduler(ref_optimizer, config)
            ref_state = TrainingState(ref_optimizer, ref_scheduler, ref_loader); ref_progress = Progress()
            ref_state.restore(parent, config, reference, ref_progress, ModelCheckpoints(config, 'reference', ref_state))
            train(reference, ref_loader, [], ref_optimizer, ref_scheduler, config, torch.device('cpu'),
                  lambda _: None, lambda: False, progress=ref_progress, training_state=ref_state, probe_policy='end-only')
            assert_tree_equal(self, reference.state_dict(), continued[0][0].state_dict())
            assert_tree_equal(self, ref_optimizer.state_dict(), continued[0][1].state_dict())
            self.assertEqual(file_sha256(parent / 'trainer_state.pt'), digest)
            self.assertEqual(checkpoint_metadata(parent)['progress']['step'], 2)

    def test_b4_branch_preserves_order_moments_and_matches_presentation_counts(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config, parent = make_parent(root, steps=4)
            original = torch.load(parent / 'trainer_state.pt', weights_only=False)
            self.assertEqual(original['data']['cursor'], 64)
            branch, recipe = root / 'b4', root / 'b4.yaml'
            fork_resume_checkpoint(parent, branch, .0003, 8, recipe, batch_size=4)
            saved = torch.load(branch / 'trainer_state.pt', weights_only=False)
            for key in ('rng', 'loader_rng', 'data', 'progress'):
                assert_tree_equal(self, saved[key], original[key])
            assert_tree_equal(self, saved['optimizer']['state'], original['optimizer']['state'])
            cfg = load_config(recipe)
            self.assertEqual(cfg.data.batch_size, 4)
            self.assertEqual(cfg.optimizer.lr, .0003)
            self.assertEqual(cfg.scheduler.final_lr, .0003)
            # Identical next-epoch example order; only grouping changes.
            b16, b4 = make_loader(), make_loader(4)
            for loader in (b16, b4):
                loader.dataset.load_state_dict(saved['data'])
                loader.dataset.set_epoch(1)
            ids16 = [row for batch in b16 for row in batch['input_ids'].tolist()]
            ids4 = [row for batch in b4 for row in batch['input_ids'].tolist()]
            self.assertEqual(ids16, ids4)
            model = load_initial_checkpoint(cfg, branch)
            configure_trainable_parameters(model, 'taal_only')
            loader = make_loader(4)
            optimizer = build_optimizer(model, cfg); scheduler = build_scheduler(optimizer, cfg)
            state = TrainingState(optimizer, scheduler, loader); progress = Progress()
            state.restore(branch, cfg, model, progress, ModelCheckpoints(cfg, 'b4-restored', state))
            train(model, loader, [], optimizer, scheduler, cfg, torch.device('cpu'),
                  lambda _: None, lambda: False, progress=progress, training_state=state,
                  probe_policy='end-only')
            self.assertEqual(progress.step, 8)
            self.assertEqual(progress.examples_seen - original['progress']['examples_seen'], 16)
            self.assertEqual(loader.dataset.cursor, 16)
            self.assertEqual(512 * cfg.data.batch_size, 128 * config.data.batch_size)
            with self.assertRaises(ValueError):
                fork_resume_checkpoint(parent, root / 'bad', .0006, 8, root / 'bad.yaml', batch_size=4)

    def test_midpoint_runs_real_teacher_forced_likelihood_without_generation(self):
        import time
        from unittest.mock import patch
        from scripts.modal_chunk8_lr_resume import midpoint_likelihood
        import test_varied_early_audit
        import test_taal_qwen_causal_lm
        fixture = test_varied_early_audit.EarlyAuditTests()
        fixture.setUpClass()
        cohorts = {'seen16': fixture.rows('train', 1), 'val32': fixture.rows('val', 1)}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = test_taal_qwen_causal_lm.TaalQwen3CausalLMTests().config(
                vocab_size=len(fixture.tokenizer), eos_token_id=fixture.tokenizer.eos_token_id,
                memory_chunk_size=8, execution_precision='fp32', max_persistent_kv_tokens=0)
            model = TaalQwen3ForCausalLM(config).eval()
            model.save_pretrained(root / 'checkpoint')
            with patch.object(TaalQwen3ForCausalLM, 'generate', side_effect=AssertionError('No midpoint generation')):
                result = midpoint_likelihood(root / 'checkpoint', cohorts, root / 'midpoint',
                                              time.time() + 60, 'cpu')
            self.assertTrue(result['complete'])
            self.assertEqual(result['cohorts']['seen16']['questions'], 2)
            self.assertEqual(result['cohorts']['val32']['questions'], 1)
            self.assertIn('answer_token_nll', result['cohorts']['seen16'])
            self.assertIn('eos_nll', result['cohorts']['seen16'])
            self.assertFalse(list((root / 'midpoint').rglob('*.gz')))

    def test_actual_worker_both_segments_midpoint_and_final_audit_on_cpu(self):
        from contextlib import chdir
        from unittest.mock import patch, MagicMock
        import shutil
        import scripts.modal_chunk8_lr_resume as worker
        from test_acquisition_training import fixture_config
        import test_varied_early_audit
        torch.set_num_threads(1)
        fixture = test_varied_early_audit.EarlyAuditTests()
        fixture.setUpClass()
        tokenizer = fixture.tokenizer
        with TemporaryDirectory() as directory:
            root = Path(directory)
            data_config, _ = fixture_config(root)
            config, parent = make_parent(root, 256, len(tokenizer), tokenizer.eos_token_id, data_config.data)
            tokenizer.save_pretrained(parent)
            metadata = checkpoint_metadata(parent)
            for path in parent.iterdir():
                if path.name != 'training_metadata.json':
                    metadata['files'][path.name] = file_sha256(path)
            (parent / 'training_metadata.json').write_text(json.dumps(metadata))
            immutable = parent.parent / 'step256'
            parent.rename(immutable)
            metadata_sha = file_sha256(immutable / 'training_metadata.json')
            cohorts = {'seen16': fixture.rows('train', 8), 'val32': fixture.rows('val', 32)}
            dataset = Path(config.data.manifest_path).parent
            (dataset / 'audit-cohorts.json').write_text(json.dumps(cohorts))
            calls = []

            def cpu_training(recipe, run_name, output, deadline, attempt, initial_checkpoint=None, probe_policy='recipe'):
                # Substitute CPU for the hardware subprocess, while executing
                # real model loading, strict restore, optimizer and checkpoint IO.
                settings = load_config(recipe)
                final = Path('checkpoints') / run_name / 'final'
                source = final if final.exists() else initial_checkpoint
                model = load_initial_checkpoint(settings, source)
                configure_trainable_parameters(model, 'taal_only')
                loader = make_loader(); optimizer = build_optimizer(model, settings)
                scheduler = build_scheduler(optimizer, settings)
                state = TrainingState(optimizer, scheduler, loader); progress = Progress()
                saves = ModelCheckpoints(settings, run_name, state, retention='rolling')
                saves.tokenizer = tokenizer
                state.restore(source, settings, model, progress, saves)
                calls.append((progress.step, settings.training.max_steps, probe_policy, attempt))
                train(model, loader, [], optimizer, scheduler, settings, torch.device('cpu'),
                      lambda _: None, lambda: False, progress=progress, training_state=state,
                      probe_policy=probe_policy)
                saves.save_final(model, progress, 'completed')
                return {'returncode': 0, 'stopped_for_budget': False}

            request = {'name': 'cpu-c8-lr-worker', 'dataset_sha256': 'a' * 64,
                       'source_sha256': 'b' * 64, 'suite': 'varied-answer-eos', 'hours': 1, 'attempts': 1}
            with chdir(root), patch.object(worker, 'prepare_workspace'), \
                 patch.object(worker, 'artifacts', MagicMock()), patch.object(worker, 'cache', MagicMock()), \
                 patch.object(worker, 'executions', MagicMock()), \
                 patch.object(worker.modal, 'current_function_call_id', return_value='cpu'), \
                 patch.object(worker, 'train_until_deadline', side_effect=cpu_training):
                result = worker.continue_learning.local(request, 'checkpoints/parent/step256',
                                                       metadata_sha, 0.0006, 'cpu')
            self.assertTrue(result['complete'], result)
            self.assertEqual(calls, [(256, 320, 'end-only', 0), (320, 384, 'end-only', 1)])
            self.assertEqual(result['midpoint_progress']['step'], 320)
            self.assertEqual(result['progress']['step'], 384)
            self.assertEqual(result['midpoint_likelihood']['cohorts']['seen16']['questions'], 16)
            self.assertEqual(result['final_audit']['cohorts']['val32']['likelihood']['questions'], 32)
            output = root / 'output' / request['name']
            self.assertEqual(len(list((output / 'final-audit').glob('*/memory_traces/episodes/*.gz'))), 48)
            self.assertFalse((output / 'step0').exists())
            self.assertFalse(list((output / 'midpoint').rglob('*.gz')))
            self.assertEqual(checkpoint_metadata(immutable)['progress']['step'], 256)
