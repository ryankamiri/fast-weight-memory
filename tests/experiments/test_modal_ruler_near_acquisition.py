"""Separate allocation wrapper and real CPU near/far checkpoint-control audit."""

from contextlib import chdir
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import torch

from evaluation.storage import atomic_json, file_sha256
import scripts.modal_ruler_near_acquisition as worker
from scripts.ruler_near_acquisition_data import build as build_near
from scripts.ruler_numeric_data import build as build_numeric
from test_ruler_gradient_distance import fixture


def audit_fixture(root):
    model, tokenizer, config, state, _, _ = fixture()
    source = root / 'checkpoints' / 'inherited-test' / 'immutable-step128'
    model.save_pretrained(source)
    tokenizer.save_pretrained(source)
    for item in state['optimizer']['state'].values():
        item['step'].fill_(128)
    torch.save(state, source / 'trainer_state.pt')
    config.training.initialize_from_checkpoint = 'checkpoints/word-parent/broader-component-step1920'
    config.training.initial_taal_gate = None
    metadata = {'progress': {'step': 128}, 'training_config': config.to_dict(),
                'files': {path.name: file_sha256(path) for path in source.iterdir() if path.is_file()}}
    atomic_json(source / 'training_metadata.json', metadata)
    initial = root / 'output' / 'inherited-test' / 'initialization.json'
    atomic_json(initial, {'initialization': 'inherited', 'starting_step': 0,
                         'optimizer_state_entries': 0, 'backbone': {'verified_equal': True}})
    original = root / 'original'
    build_numeric(tokenizer, 'Read the numbers.\n{context}\nWhat number for {query}?',
                  ' The number is', 'The grass is green. The sky is blue. The sun is yellow.',
                  ['entity' + chr(97 + index) for index in range(24)],
                  [{'index': str(index), 'input': 'Number ' + str(9000000 + index),
                    'outputs': [str(9000000 + index)]} for index in range(16)], original, digit_width=1)
    metadata['training_config']['data']['manifest_path'] = str(original / 'manifest.json')
    atomic_json(source / 'training_metadata.json', metadata)
    dataset = root / 'near'
    build_near(tokenizer, original, dataset)
    request = {'name': 'near-control-cpu', 'dataset_sha256': 'a' * 64, 'source_sha256': 'b' * 64,
               'suite': 'varied-answer-eos', 'hours': 0.25, 'attempts': 1}
    return source, metadata, dataset, request


class NearWorkerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_training_wrapper_uses_shared_logic_with_distinct_near_condition(self):
        request = {'name': 'near-train-cpu', 'dataset_sha256': 'a' * 64, 'source_sha256': 'b' * 64,
                   'suite': 'varied-answer-eos', 'hours': 1, 'attempts': 1}
        with patch.object(worker.initialization_worker.learn, 'local', return_value={'complete': True}) as call:
            result = worker.learn.local(request, 'checkpoint', 'c' * 64, 'dataset', 'd' * 64, device='cpu')
        self.assertTrue(result['complete'])
        call.assert_called_once_with(request, 'checkpoint', 'c' * 64, 'dataset', 'd' * 64,
                                     initialization='inherited', device='cpu', acquisition='near')
        with self.assertRaisesRegex(ValueError, 'one-hour'):
            worker.learn.local(request | {'hours': 1.5}, '', '', '', '', device='cpu')

    def test_actual_cpu_control_audit_has64_generations_traces_and_unchanged_source(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, metadata, dataset, request = audit_fixture(root)
            metadata_sha = file_sha256(source / 'training_metadata.json')
            with chdir(root), patch.object(worker, 'prepare_workspace'), patch.object(worker, 'initial_checkpoint_source', return_value=source), patch.object(worker, 'artifacts', MagicMock()), patch.object(worker, 'cache', MagicMock()), patch.object(worker, 'executions', MagicMock()), patch.object(worker.modal, 'current_function_call_id', return_value='cpu-test'), patch('scripts.modal_ruler_numeric.artifacts', MagicMock()):
                result = worker.audit_control.local(request, str(source), metadata_sha, str(dataset),
                                                     file_sha256(dataset / 'manifest.json'), device='cpu')
            self.assertTrue(result['complete'])
            self.assertTrue(result['source_preserved'])
            self.assertEqual(result['training_updates'], 0)
            self.assertEqual(sum(item['completed'] for item in result['audit']['conditions'].values()), 64)
            self.assertEqual(result['audit']['likelihood'], {})
            output = root / 'output' / request['name']
            self.assertEqual(len(list(output.glob('audit-step128/*/*/token_traces/*.json'))), 64)
            self.assertEqual(len(list(output.glob('audit-step128/*/*/memory_traces/episodes/*.gz'))), 64)
            provenance = json.loads((output / 'request.json').read_text())['provenance']
            self.assertTrue(provenance['initialization_record_available'])
            self.assertTrue(provenance['training_manifest_available'])
            self.assertEqual(file_sha256(source / 'training_metadata.json'), metadata_sha)
            for name, expected in metadata['files'].items():
                self.assertEqual(file_sha256(source / name), expected)

    def test_guards_and_partial_result_remain_explicit(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, metadata, dataset, request = audit_fixture(root)
            with self.assertRaisesRegex(ValueError, 'step128'):
                worker.control_provenance(source, metadata | {'progress': {'step': 127}})
            wrong = copy.deepcopy(metadata)
            wrong['training_config']['training']['initial_taal_gate'] = 0.05
            with self.assertRaisesRegex(ValueError, 'preserved gates'):
                worker.control_provenance(source, wrong)
            partial = {'complete': False, 'conditions': {'trained/val': {'complete': False, 'completed': 4, 'planned': 32}}, 'likelihood': {}}
            with chdir(root), patch.object(worker, 'prepare_workspace'), patch.object(worker, 'initial_checkpoint_source', return_value=source), patch.object(worker, 'artifacts', MagicMock()), patch.object(worker, 'cache', MagicMock()), patch.object(worker, 'executions', MagicMock()), patch.object(worker.modal, 'current_function_call_id', return_value='cpu-test'), patch.object(worker, 'audit', return_value=partial):
                result = worker.audit_control.local(request, str(source), file_sha256(source / 'training_metadata.json'),
                                                     str(dataset), file_sha256(dataset / 'manifest.json'), device='cpu')
            self.assertFalse(result['complete'])
            self.assertEqual(result['audit']['conditions']['trained/val']['completed'], 4)
            with self.assertRaisesRegex(ValueError, '15-minute'):
                worker.audit_control.local(request | {'hours': 1}, '', '', '', '', device='cpu')
            with patch.object(worker, 'executions') as executions:
                executions.put.return_value = False
                with self.assertRaisesRegex(ValueError, 'Already attempted'):
                    worker.audit_control.local(request, '', '', '', '', device='cpu')
