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


from test_chunk8_lr_resume import make_parent, make_loader
from training.checkpoint_storage import copy_checkpoint

class B4WorkerTests(unittest.TestCase):
    def test_runtime_projection_does_not_multiply_startup_by_remaining_steps(self):
        from scripts.modal_chunk8_b4_resume import project_remaining
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'metrics.jsonl'
            rows = [{'metrics': {'train/step': step,
                     'timing/update_wall_s_excluding_probes_checkpoints': 3.0}}
                    for step in range(257, 273)]
            path.write_text('\n'.join(json.dumps(row) for row in rows))
            result = project_remaining(path, 16, 148, 496, 4352)
            self.assertEqual(result['seconds_per_update'], 3)
            self.assertEqual(result['observed_non_update_seconds'], 100)
            self.assertEqual(result['estimated_remaining_training_seconds'], 1688)
            fallback = project_remaining(Path(directory) / 'missing', 16, 148, 496, 4352)
            self.assertIn('fallback', fallback['method'])
            self.assertEqual(fallback['estimated_remaining_training_seconds'], 4588)

    def test_actual_b4_worker_restores_trains_saves_equal_update_and_audits(self, slow=False):
        from contextlib import chdir
        from unittest.mock import patch, MagicMock
        import shutil
        import scripts.modal_chunk8_b4_resume as worker
        from test_acquisition_training import fixture_config
        import test_varied_early_audit
        torch.set_num_threads(1)
        fixture = test_varied_early_audit.EarlyAuditTests()
        fixture.setUpClass()
        tokenizer = fixture.tokenizer
        with TemporaryDirectory() as directory:
            root = Path(directory)
            data_config, _ = fixture_config(root)
            config, parent = make_parent(root, 256, len(tokenizer), tokenizer.eos_token_id, data_config.data, row_count=256)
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
            import time
            from types import SimpleNamespace
            offset = [0]
            clock = SimpleNamespace(time=lambda: time.time() + offset[0])

            def cpu_training(recipe, run_name, output, deadline, attempt, initial_checkpoint=None, probe_policy='recipe'):
                # Substitute CPU for the hardware subprocess, while executing
                # real model loading, strict restore, optimizer and checkpoint IO.
                settings = load_config(recipe)
                final = Path('checkpoints') / run_name / 'final'
                source = final if final.exists() else initial_checkpoint
                model = load_initial_checkpoint(settings, source)
                configure_trainable_parameters(model, 'taal_only')
                loader = make_loader(settings.data.batch_size, 256); optimizer = build_optimizer(model, settings)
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
                if slow:
                    offset[0] += 200
                return {'returncode': 0, 'stopped_for_budget': False}

            request = {'name': 'cpu-c8-lr-worker', 'dataset_sha256': 'a' * 64,
                       'source_sha256': 'b' * 64, 'suite': 'varied-answer-eos', 'hours': 1.5, 'attempts': 1}
            with chdir(root), patch.object(worker, 'time', clock), patch.object(worker, 'prepare_workspace'), \
                 patch.object(worker, 'artifacts', MagicMock()), patch.object(worker, 'cache', MagicMock()), \
                 patch.object(worker, 'executions', MagicMock()), \
                 patch.object(worker.modal, 'current_function_call_id', return_value='cpu'), \
                 patch.object(worker, 'train_until_deadline', side_effect=cpu_training), \
                 patch.object(worker, 'copy_checkpoint', side_effect=lambda source, target, **kw: copy_checkpoint(source, target)):
                result = worker.continue_b4.local(request, 'checkpoints/parent/step256', metadata_sha, 'cpu')
            if slow:
                self.assertFalse(result['complete'])
                self.assertEqual(result['progress']['step'], 272)
                self.assertEqual(len(calls), 1)
                self.assertIn('estimate exceeds', result['stop_reason'])
                self.assertTrue(result['final_audit']['complete'])
                return
            self.assertTrue(result['complete'], result)
            self.assertEqual(calls, [(256, 272, 'end-only', 0), (272, 384, 'end-only', 1), (384, 768, 'end-only', 2)])
            self.assertEqual(result['progress']['step'], 768)
            self.assertEqual(result['progress']['examples_seen'], 6144)
            equal = root / 'checkpoints' / request['name'] / 'equal-update-step384'
            self.assertEqual(checkpoint_metadata(equal)['progress']['examples_seen'], 4608)
            self.assertEqual(result['final_audit']['cohorts']['val32']['likelihood']['questions'], 32)
            output = root / 'output' / request['name']
            self.assertEqual(len(list((output / 'final-audit').glob('*/memory_traces/episodes/*.gz'))), 48)
            self.assertFalse((output / 'step0').exists())
            self.assertFalse(list((output / 'midpoint').rglob('*.gz')))
            self.assertEqual(checkpoint_metadata(immutable)['progress']['step'], 256)

    def test_slow_first16_stops_with_checkpoint_and_final_audit(self):
        self.test_actual_b4_worker_restores_trains_saves_equal_update_and_audits(slow=True)
