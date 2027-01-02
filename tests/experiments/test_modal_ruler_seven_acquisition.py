"""Seven-digit wrapper parent provenance, fixed initialization and allocation guards."""

from contextlib import chdir
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import torch
from transformers import AutoTokenizer

from evaluation.storage import atomic_json, file_sha256
import scripts.modal_ruler_seven_acquisition as worker
from scripts.ruler_numeric_data import build as build_numeric, numeric_digit_width
from test_modal_ruler_near_acquisition import audit_fixture


def setup(root, step):
    source, metadata, _, request = audit_fixture(root)
    metadata['progress'] = {'step': step, 'skipped_updates': 0, 'nan_losses': 0,
                            'nan_gradients': 0, 'infinite_losses': 0, 'infinite_gradients': 0}
    if step == 1920:
        metadata['training_config']['data']['manifest_path'] = str(root / 'word-source-unavailable.json')
    atomic_json(source / 'training_metadata.json', metadata)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    dataset = root / 'seven'
    build_numeric(tokenizer, 'Read the numbers.\n{context}\nWhat number for {query}?',
                  ' The number is', 'The grass is green. The sky is blue. The sun is yellow.',
                  ['entity' + chr(97 + index) for index in range(24)],
                  [{'index': str(index), 'input': 'Number ' + str(9000000 + index),
                    'outputs': [str(9000000 + index)]} for index in range(16)], dataset, digit_width=7)
    request.update(name='seven-wrapper-' + str(step), hours=1.5)
    return source, metadata, dataset, request


class SevenWrapperTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_both_parents_use_inherited_seven_with_explicit_compute_confound(self):
        for step, kind in ((1920, 'word_trained_step1920'), (256, 'one_digit_trained_step256')):
            with self.subTest(step=step), TemporaryDirectory() as directory:
                root = Path(directory)
                source, metadata, dataset, request = setup(root, step)
                checksum = file_sha256(source / 'training_metadata.json')
                manifest = json.loads((dataset / 'manifest.json').read_text())
                del manifest['digit_width']
                atomic_json(dataset / 'manifest.json', manifest)
                manifest_sha = file_sha256(dataset / 'manifest.json')
                with chdir(root), patch.object(worker, 'prepare_workspace'), patch.object(worker, 'initial_checkpoint_source', return_value=source), patch.object(worker, 'artifacts', MagicMock()), patch.object(worker.initialization_worker.learn, 'local', return_value={'complete': True}) as train:
                    result = worker.learn.local(request, str(source), checksum, str(dataset), manifest_sha, device='cpu')
                self.assertTrue(result['complete'])
                train.assert_called_once_with(request, str(source), checksum, str(dataset), manifest_sha,
                                              initialization='inherited', device='cpu', acquisition='seven')
                saved = json.loads((root / 'output' / request['name'] / 'seven-digit-parent.json').read_text())
                self.assertEqual(saved['provenance']['parent_type'], kind)
                self.assertEqual(saved['provenance']['additional_one_digit_updates'], 256 if step == 256 else 0)
                self.assertEqual(saved['adaptation_updates'], 256)
                self.assertTrue(saved['new_optimizer'])
                self.assertIn('additional compute', saved['confound'])
                self.assertEqual(saved['reservation_usd'], 5)
                self.assertEqual(file_sha256(source / 'training_metadata.json'), checksum)

    def test_legacy_manifest_verifies_actual_seven_digit_answers(self):
        with TemporaryDirectory() as directory:
            _, _, dataset, _ = setup(Path(directory), 1920)
            manifest = json.loads((dataset / 'manifest.json').read_text())
            del manifest['digit_width']
            self.assertEqual(numeric_digit_width(dataset, manifest), 7)
            with self.assertRaisesRegex(ValueError, 'Declared digit width'):
                numeric_digit_width(dataset, manifest | {'digit_width': 1})

    def test_parent_and_data_guards_precede_training(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, metadata, dataset, request = setup(root, 256)
            with self.assertRaisesRegex(ValueError, 'step1920'):
                worker.parent_provenance(source, metadata | {'progress': metadata['progress'] | {'step': 128}})
            wrong = copy.deepcopy(metadata)
            wrong['training_config']['training']['initial_taal_gate'] = 0.05
            with self.assertRaisesRegex(ValueError, 'not fresh'):
                worker.parent_provenance(source, wrong)
            wrong = copy.deepcopy(metadata)
            wrong['progress']['nan_losses'] = 1
            with self.assertRaisesRegex(ValueError, 'health'):
                worker.parent_provenance(source, wrong)
            with self.assertRaisesRegex(ValueError, '90-minute'):
                worker.learn.local(request | {'hours': 1}, '', '', '', '', device='cpu')
            with chdir(root), patch.object(worker, 'prepare_workspace'), patch.object(worker, 'initial_checkpoint_source', return_value=source), patch.object(worker, 'artifacts', MagicMock()), patch.object(worker.initialization_worker.learn, 'local') as train:
                one_digit = root / 'original'
                with self.assertRaisesRegex(ValueError, 'seven-digit dataset'):
                    worker.learn.local(request, str(source), file_sha256(source / 'training_metadata.json'),
                                       str(one_digit), file_sha256(one_digit / 'manifest.json'), device='cpu')
                train.assert_not_called()
