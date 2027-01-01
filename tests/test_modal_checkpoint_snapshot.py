"""Full-state snapshot integrity and bounded inventory namespace routing."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

from evaluation.storage import file_sha256
import scripts.modal_checkpoint_snapshot as worker
from test_acquisition32 import fixture


class SnapshotTests(unittest.TestCase):
    def test_actual_full_state_snapshot_preserves_bytes_and_reuses(self):
        with TemporaryDirectory() as directory:
            root=Path(directory); source,_,_,_=fixture(root)
            metadata=worker.checkpoint_metadata(source)
            step=metadata['progress']['step']; digest=metadata['files']['model.safetensors']
            destination=root/'step-immutable'
            copied,state,created=worker.snapshot_checkpoint(source,destination,step,digest,str(root),None)
            self.assertTrue(created)
            self.assertEqual(copied,metadata)
            self.assertEqual(file_sha256(destination/'trainer_state.pt'),file_sha256(source/'trainer_state.pt'))
            self.assertFalse(worker.snapshot_checkpoint(source,destination,step,digest,str(root),None)[2])
            with self.assertRaisesRegex(ValueError,'checksum'):
                worker.snapshot_checkpoint(source,destination,step,'0'*64,str(root),None)

    def test_wrapper_accepts_only_allowed_inventory_namespace(self):
        state={'data':{'cursor':512}}
        metadata={'files':{'trainer_state.pt':'c'*64},'progress':{'step':128},'training_config':{}}
        with patch.object(worker,'source_fingerprint',return_value='a'*64),patch.object(worker,'artifacts',MagicMock()),patch.object(worker,'snapshot_checkpoint',return_value=(metadata,state,True)) as snapshot,patch.object(worker,'file_sha256',return_value='d'*64):
            result=worker.snapshot.local('a'*64,'ruler-eight-value-native-matched-b4-128updates-20261202-frozen',128,'b'*64)
            self.assertTrue(result['verified'])
            self.assertEqual(snapshot.call_args.args[0],Path('/artifacts/checkpoints/ruler-eight-value-native-matched-b4-128updates-20261202-frozen/final'))
            worker.snapshot.local('a'*64, 'staged-pressure-b-train-128-dec03', 64, 'b'*64, 'best')
            self.assertEqual(snapshot.call_args.args[0], Path('/artifacts/checkpoints/staged-pressure-b-train-128-dec03/best'))
            with self.assertRaises(ValueError):
                worker.snapshot.local('a'*64, 'staged-pressure-b-train-128-dec03', 64, 'b'*64, '../escape')
            for name in ('../ruler-eight-value-escape','other-run','ruler-eight-value-x/child'):
                with self.assertRaises(ValueError):
                    worker.snapshot.local('a'*64,name,128,'b'*64)
