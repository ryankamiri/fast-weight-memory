"""Real CPU memory-off generations and matched-control policy guards."""

from contextlib import chdir
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import torch

from evaluation.storage import atomic_json, file_sha256
import scripts.modal_ruler_memory_control as worker
from test_modal_ruler_near_acquisition import audit_fixture


def fixture(root):
    old_source, metadata, _, request = audit_fixture(root)
    source = old_source.with_name('immutable-step256')
    old_source.rename(source)
    metadata['progress'] = {'step': 256, 'skipped_updates': 0, 'nan_losses': 0,
                            'nan_gradients': 0, 'infinite_losses': 0, 'infinite_gradients': 0}
    atomic_json(source / 'training_metadata.json', metadata)
    request['name'] = 'memory-off-control-cpu'
    return source, metadata, root / 'original', request


class MemoryControlTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_actual32_generations_traces_policy_and_source_preservation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, metadata, dataset, request = fixture(root)
            checksum = file_sha256(source / 'training_metadata.json')
            with chdir(root), patch.object(worker, 'prepare_workspace'), patch.object(worker, 'initial_checkpoint_source', return_value=source), patch.object(worker, 'artifacts', MagicMock()), patch.object(worker, 'cache', MagicMock()), patch.object(worker, 'executions', MagicMock()), patch.object(worker.modal, 'current_function_call_id', return_value='cpu-test'), patch('scripts.modal_ruler_numeric.artifacts', MagicMock()):
                result = worker.evaluate.local(request, str(source), checksum, str(dataset),
                                               file_sha256(dataset / 'manifest.json'), device='cpu')
            self.assertTrue(result['complete'])
            self.assertTrue(result['source_preserved'])
            self.assertTrue(result['executed_policy_verified'])
            self.assertEqual(result['training_updates'], 0)
            self.assertEqual(result['audit']['conditions']['reads-off/val']['completed'], 32)
            self.assertEqual(result['audit']['likelihood'], {})
            output = root / 'output' / request['name'] / 'audit-step256/reads-off/val'
            self.assertEqual(len(list((output / 'token_traces').glob('*.json'))), 32)
            self.assertEqual(len(list((output / 'memory_traces/episodes').glob('*.gz'))), 32)
            backend = json.loads((output / 'manifest.json').read_text())['backend']
            self.assertEqual(backend['memory_read_scale'], 0.0)
            self.assertEqual(backend['read_scale_scope'], 'whole_episode')
            self.assertFalse(backend['retain_task_prefix'])
            self.assertEqual(backend['model_config']['max_persistent_kv_tokens'], 0)
            self.assertEqual(file_sha256(source / 'training_metadata.json'), checksum)
            for name, expected in metadata['files'].items():
                self.assertEqual(file_sha256(source / name), expected)

    def test_step_health_and_partial_controls(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, metadata, dataset, request = fixture(root)
            with self.assertRaisesRegex(ValueError, 'step256'):
                worker.validate_checkpoint(source, metadata | {'progress': metadata['progress'] | {'step': 128}})
            for key in ('nan_losses', 'skipped_updates'):
                invalid = copy.deepcopy(metadata)
                invalid['progress'][key] = 1
                with self.assertRaisesRegex(ValueError, 'health'):
                    worker.validate_checkpoint(source, invalid)
            partial = {'complete': False, 'conditions': {}, 'likelihood': {}}
            with chdir(root), patch.object(worker, 'prepare_workspace'), patch.object(worker, 'initial_checkpoint_source', return_value=source), patch.object(worker, 'artifacts', MagicMock()), patch.object(worker, 'cache', MagicMock()), patch.object(worker, 'executions', MagicMock()), patch.object(worker.modal, 'current_function_call_id', return_value='cpu-test'), patch.object(worker, 'audit', return_value=partial):
                result = worker.evaluate.local(request, str(source), file_sha256(source / 'training_metadata.json'),
                                               str(dataset), file_sha256(dataset / 'manifest.json'), device='cpu')
            self.assertFalse(result['complete'])
            self.assertFalse(result['executed_policy_verified'])
            with self.assertRaisesRegex(ValueError, '15-minute'):
                worker.evaluate.local(request | {'hours': 1}, '', '', '', '', device='cpu')
            with patch.object(worker, 'executions') as executions:
                executions.put.return_value = False
                with self.assertRaisesRegex(ValueError, 'Already attempted'):
                    worker.evaluate.local(request, '', '', '', '', device='cpu')
