"""Provenance guards for the seven-digit near diagnostic; core CPU path tested separately."""
from contextlib import chdir
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import torch
from unittest.mock import MagicMock, patch

from evaluation.storage import atomic_json, file_sha256
import scripts.modal_ruler_near_seven_acquisition as worker
from scripts.ruler_near_acquisition_data import build
from test_modal_ruler_seven_acquisition import setup


class NearSevenWrapperTests(unittest.TestCase):
    def test_exact_parent_source_and_bounded_shared_worker(self):
        torch.set_num_threads(1)
        from transformers import AutoTokenizer
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source, metadata, original, request = setup(root, 256)
            metadata['training_config']['data']['manifest_path'] = str(original / 'manifest.json')
            atomic_json(source / 'training_metadata.json', metadata)
            tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
            near = root / 'near-seven'
            manifest = build(tokenizer, original, near, 7)
            request['hours'] = 1.25
            checksum = file_sha256(source / 'training_metadata.json')
            with chdir(root), patch.object(worker, 'prepare_workspace'), patch.object(worker, 'initial_checkpoint_source', return_value=source), patch.object(worker, 'artifacts', MagicMock()), patch.object(worker.worker.learn, 'local', return_value={'complete': True}) as call:
                result = worker.learn.local(request, str(source), checksum, str(near), file_sha256(near / 'manifest.json'), 'cpu')
            self.assertTrue(result['complete'])
            self.assertEqual(call.call_args.kwargs['acquisition'], 'near-seven')
            self.assertEqual(file_sha256(source / 'training_metadata.json'), checksum)
            saved = json.loads((root / 'output' / request['name'] / 'near-seven-parent.json').read_text())
            self.assertEqual(saved['hard_timeout_seconds'], 4500)
            self.assertEqual(saved['reservation_usd'], 4)
            metadata['training_config']['training']['initialize_from_checkpoint'] = 'numeric-step256'
            with self.assertRaisesRegex(ValueError, 'direct word-parent'):
                worker.validate_parent(source, metadata, manifest)
            with self.assertRaisesRegex(ValueError, '75-minute'):
                worker.learn.local(request | {'hours': 1.5}, str(source), checksum, str(near), '', 'cpu')
