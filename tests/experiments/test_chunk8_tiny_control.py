from contextlib import chdir
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import torch
from torch.utils.data import DataLoader
from data.dataloader import CausalLMCollator
from data.retrieval import RetrievalDataset, load_retrieval_splits
from evaluation.storage import file_sha256
from scripts import modal_chunk8_tiny_control as worker
from training.checkpoint_storage import checkpoint_metadata
from training.checkpoints import ModelCheckpoints
from training.config import load_config
from training.engine import Progress, build_scheduler, train
from training.optimization import build_optimizer
from training.resume import TrainingState
from training.train import configure_trainable_parameters, load_initial_checkpoint
from test_chunk8_lr_resume import make_parent
from tests.test_acquisition_training import fixture_config
import test_varied_early_audit


class C8TinyTests(unittest.TestCase):
    def test_real_cpu_worker_conversion_training_and_both_traced_audits(self, already_success=False):
        torch.set_num_threads(1)
        test_varied_early_audit.EarlyAuditTests.setUpClass()
        fixture = test_varied_early_audit.EarlyAuditTests(); tokenizer = fixture.tokenizer
        with TemporaryDirectory() as directory:
            root = Path(directory)
            data_config, _ = fixture_config(root)
            config, parent = make_parent(root, 16, len(tokenizer), tokenizer.eos_token_id,
                                          data_config.data, chunk_size=1)
            tokenizer.save_pretrained(parent)
            metadata = checkpoint_metadata(parent)
            metadata['files'].update({p.name: file_sha256(p) for p in parent.iterdir()
                                      if p.name != 'training_metadata.json'})
            (parent / 'training_metadata.json').write_text(json.dumps(metadata))
            immutable = parent.parent / 'step16'; parent.rename(immutable)
            source = Path(config.data.manifest_path).parent
            manifest = json.loads((source / 'manifest.json').read_text())
            for split in ('train', 'val'):
                rows = fixture.rows(split, 2)
                path = source / f'{split}.jsonl'
                path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
                manifest['files'][split] = {'rows': len(rows), 'sha256': file_sha256(path)}
            (source / 'manifest.json').write_text(json.dumps(manifest))
            calls = []
            actual_audit = worker.paired_audit
            def audit_decision(*args, **kwargs):
                result = actual_audit(*args, **kwargs)
                if already_success:
                    # Separate branch-control test: actual CPU generation/export
                    # runs, but emulate a successful capability decision.
                    result['capability_pass'] = True
                return result


            def cpu_train(recipe, name, output, deadline, attempt, probe_policy):
                cfg = load_config(recipe)
                model = load_initial_checkpoint(cfg, Path(cfg.training.initialize_from_checkpoint))
                configure_trainable_parameters(model, 'taal_only')
                splits, _ = load_retrieval_splits(cfg.data)
                dataset = RetrievalDataset(splits['train'], 42, False, {'fixture': True})
                loader = DataLoader(dataset, batch_size=4, collate_fn=CausalLMCollator(tokenizer.eos_token_id),
                                    generator=torch.Generator().manual_seed(42))
                optimizer = build_optimizer(model, cfg); scheduler = build_scheduler(optimizer, cfg)
                state = TrainingState(optimizer, scheduler, loader); progress = Progress()
                train(model, loader, [], optimizer, scheduler, cfg, torch.device('cpu'),
                      lambda _: None, lambda: False, progress=progress, training_state=state,
                      probe_policy=probe_policy)
                saves = ModelCheckpoints(cfg, name, state, retention='rolling'); saves.tokenizer = tokenizer
                saves.save_final(model, progress, 'completed')
                calls.append(progress.step)
                return {'stopped_for_budget': False}

            request = {'name': 'cpu-c8-tiny-test', 'dataset_sha256': 'a'*64,
                       'source_sha256': 'b'*64, 'hours': .5, 'attempts': 1, 'suite': 'varied-answer-eos'}
            with chdir(root), patch.object(worker, 'prepare_workspace'), \
                 patch.object(worker, 'artifacts', MagicMock()), patch.object(worker, 'cache', MagicMock()), \
                 patch.object(worker, 'executions', MagicMock()), \
                 patch.object(worker.modal, 'current_function_call_id', return_value='cpu'), \
                 patch.object(worker, 'PARENT_WEIGHTS', metadata['files']['model.safetensors']), \
                 patch.object(worker, 'TRAIN_SHA', file_sha256(source / 'train.jsonl')), \
                 patch.object(worker, 'train_until_deadline', side_effect=cpu_train), \
                 patch.object(worker, 'paired_audit', side_effect=audit_decision):
                result = worker.check_capability.local(request, str(immutable.relative_to(root)),
                    file_sha256(immutable / 'training_metadata.json'), str(source), 'cpu')
            self.assertTrue(result['complete'])
            if already_success:
                self.assertFalse(result['trained'])
                self.assertEqual(calls, [])
                self.assertIn('training skipped', result['stop_reason'])
                return
            self.assertTrue(result['trained'])
            self.assertEqual(calls, [128])
            self.assertEqual(result['progress']['examples_seen'], 512)
            output = root / 'output' / request['name']
            self.assertEqual(len(list(output.glob('*-audit/*/memory_traces/episodes/*.gz'))), 16)
            self.assertEqual(file_sha256(output / 'dataset/train.jsonl'), file_sha256(source / 'train.jsonl'))
            self.assertEqual(file_sha256(output / 'c8-initializer/model.safetensors'), metadata['files']['model.safetensors'])

    def test_successful_initial_audit_skips_training(self):
        self.test_real_cpu_worker_conversion_training_and_both_traced_audits(already_success=True)
