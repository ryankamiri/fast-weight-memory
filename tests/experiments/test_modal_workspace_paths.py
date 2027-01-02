"""Repeat preparation accepts the same mount reached through a provider symlink."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import scripts.modal_training as worker

class WorkspacePathTests(TestCase):
    def test_repeat_preparation_resolves_mount_target_and_rejects_other_paths(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / 'app'
            root.mkdir()
            (root / 'data').mkdir()
            real = base / 'real-artifacts'
            real.mkdir()
            mount = base / 'artifacts'
            mount.symlink_to(real, target_is_directory=True)
            datasets = base / 'datasets'
            dataset = datasets / 'varied-retrieval' / 'hash'
            dataset.mkdir(parents=True)
            (dataset / 'upload.json').write_text(json.dumps({'verified': True, 'dataset_sha256': 'hash'}))
            run = SimpleNamespace(source_sha256='source', dataset_kind='varied-retrieval', dataset_sha256='hash', suite='varied-answer-eos')
            def mapped_path(value):
                if value.startswith('/artifacts'):
                    return mount / value.removeprefix('/artifacts').lstrip('/')
                if value == '/datasets':
                    return datasets
                return Path(value)
            with patch.object(worker, 'ROOT', root), patch.object(worker, 'Path', side_effect=mapped_path), patch.object(worker, 'source_fingerprint', return_value='source'), patch.object(worker, 'file_sha256', return_value='hash'), patch.object(worker, 'check_varied_inputs'), patch.object(worker, 'check_recipes'):
                worker.prepare_workspace(run)
                worker.prepare_workspace(run)
                self.assertEqual((root / 'checkpoints').resolve(), (real / 'checkpoints').resolve())
                (root / 'checkpoints').unlink()
                (root / 'checkpoints').mkdir()
                with self.assertRaisesRegex(ValueError, 'Unexpected existing workspace'):
                    worker.prepare_workspace(run)
