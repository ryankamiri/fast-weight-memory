"""Exercise the native worker with real CPU training and traced generation."""

from contextlib import chdir
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import types
import unittest
from unittest.mock import MagicMock, patch

import torch

from data.retrieval import load_retrieval_splits
from evaluation.storage import atomic_json, file_sha256
import scripts.modal_ruler_benchmark_training as worker
from scripts.modal_checkpoint_snapshot import snapshot_checkpoint
from scripts.modal_batching_pilots import initial_checkpoint_source
from scripts.ruler_benchmark_training_data import freeze, COUNTS
from scripts.external_retrieval_panel_data import MODEL_REVISION, RULER_REVISION
from tests.experiments.cpu_workers import ruler_training
from test_acquisition32 import fixture


def native_dataset(root, tokenizer):
    cohorts = {}
    for si, (split, count) in enumerate(COUNTS.items()):
        cohorts[split] = [
            {'index': i, 'input': f'One of the special magic numbers for amber is: {1000000 + si * 1000 + i}.\nWhat number for amber?',
             'answer_prefix': ' The number is', 'outputs': [str(1000000 + si * 1000 + i)]}
            for i in range(count)]
    path = root / 'native'
    freeze(tokenizer, cohorts, path, {'ruler_revision': RULER_REVISION, 'tokenizer_revision': MODEL_REVISION})
    return path


class NativeWorkerTests(unittest.TestCase):
    def test_loader_isolation_and_legacy_key_policy(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _, _, _, tokenizer = fixture(root)
            data = native_dataset(root, tokenizer)
            config = types.SimpleNamespace(manifest_path=data/'manifest.json', split_files={s: str(data/f'{s}.jsonl') for s in ('train', 'val')}, seq_len=1024)
            rows, manifest = load_retrieval_splits(config)
            self.assertEqual([len(rows[s]) for s in ('train', 'val')], [512,128])
            manifest['generator_version'] = 'varied-single-fact-v1'
            atomic_json(data/'manifest.json', manifest)
            with self.assertRaisesRegex(ValueError, 'record keys overlap'):
                load_retrieval_splits(config)
            manifest['generator_version'] = 'ruler-benchmark-native-v1'
            rows['val'][0]['prompt'] = rows['train'][0]['prompt']
            path = data/'val.jsonl'
            path.write_text(''.join(json.dumps(r)+'\n' for r in rows['val']))
            manifest['files']['val']['sha256'] = file_sha256(path)
            atomic_json(data/'manifest.json', manifest)
            with self.assertRaisesRegex(ValueError, 'prompts or complete assignments overlap'):
                load_retrieval_splits(config)
            rows['val'][0]['prompt'] = 'A different prompt'
            rows['val'][0]['answer'] = rows['train'][0]['answer']
            rows['val'][0]['metadata']['bindings']['amber'] = rows['train'][0]['answer']
            path.write_text(''.join(json.dumps(r)+'\n' for r in rows['val']))
            manifest['files']['val']['sha256'] = file_sha256(path)
            atomic_json(data/'manifest.json', manifest)
            with self.assertRaisesRegex(ValueError, 'prompts or complete assignments overlap'):
                load_retrieval_splits(config)

    def test_manifest_mismatch_fails_before_copy(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _, _, _, tokenizer = fixture(root)
            data = native_dataset(root, tokenizer)
            with self.assertRaisesRegex(ValueError, 'manifest changed'):
                worker.prepare_training_data(data, '0'*64, root/'copy', tokenizer)
            self.assertFalse((root/'copy').exists())

    def test_actual128_updates_and136_traced_generations(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            parent, _, _, tokenizer = fixture(root)
            dataset = native_dataset(root, tokenizer)
            # A poisoned sealed file must not be opened, validated, or copied by this worker.
            (dataset/'test.jsonl').write_text('SEALED: not valid JSON')
            (dataset/'test.official.jsonl').write_text('SEALED: not valid JSON')
            cpu_train = ruler_training(tokenizer)
            request = {'name':'cpu-native','dataset_sha256':'a'*64,'source_sha256':'b'*64,'suite':'varied-answer-eos','hours':2,'attempts':1}
            with chdir(root), patch.object(worker,'prepare_workspace'), patch.object(worker,'initial_checkpoint_source',return_value=parent), patch.object(worker,'artifacts',MagicMock()), patch.object(worker,'cache',MagicMock()), patch.object(worker,'executions',MagicMock()), patch.object(worker.modal,'current_function_call_id',return_value='cpu'), patch.object(worker,'train_until_deadline',side_effect=cpu_train), patch('scripts.modal_ruler_numeric.artifacts',MagicMock()):
                result = worker.learn.local(request,str(parent),file_sha256(parent/'training_metadata.json'),str(dataset),file_sha256(dataset/'manifest.json'),device='cpu')
                first = root/'checkpoints/cpu-native/final'
                preserved = {p.name:file_sha256(p) for p in first.iterdir() if p.is_file()}
                snapshot = Path('checkpoints/cpu-native/step-128-immutable')
                snapshot_metadata, snapshot_state, created = snapshot_checkpoint(first, snapshot, 128, file_sha256(first/'model.safetensors'), sync_directory=None, modal_volume=None)
                self.assertTrue(created)
                self.assertTrue(snapshot_state['optimizer']['state'])
                self.assertEqual(snapshot_metadata['training_config']['loss']['objective'], 'causal_lm')
                self.assertFalse(snapshot_checkpoint(first, snapshot, 128, file_sha256(first/'model.safetensors'), sync_directory=None, modal_volume=None)[2])
                with self.assertRaisesRegex(ValueError, 'Source step'):
                    snapshot_checkpoint(first, Path('checkpoints/bad-snapshot'), 127, file_sha256(first/'model.safetensors'), sync_directory=None, modal_volume=None)
                continuation_request = dict(request, name='cpu-native-second-pass')
                with patch.object(worker, 'initial_checkpoint_source', initial_checkpoint_source), patch.object(worker, 'initialize_arm', side_effect=AssertionError('Resume must not reset Adam')):
                    resumed = worker.learn.local(continuation_request,str(snapshot),file_sha256(snapshot/'training_metadata.json'),str(dataset),file_sha256(dataset/'manifest.json'),device='cpu',continuation=True)
                self.assertTrue(resumed['complete'], resumed)
                self.assertEqual((resumed['progress']['step'], resumed['progress']['examples_seen']), (256,1024))
                self.assertEqual(preserved,{p.name:file_sha256(p) for p in first.iterdir() if p.is_file()})
                final_state = torch.load(root/'checkpoints/cpu-native-second-pass/final/trainer_state.pt', weights_only=False)
                self.assertEqual((final_state['data']['epoch'],final_state['data']['cursor']), (1,512))
                self.assertTrue(all(int(v['step']) == 256 for v in final_state['optimizer']['state'].values()))
                self.assertEqual(sum(c['completed'] for c in resumed['audit']['conditions'].values()),136)
                self.assertEqual(len(list((root/'output/cpu-native-second-pass/audit-step256').glob('*/*/memory_traces/episodes/*.gz'))),136)

            self.assertTrue(result['complete'], result)
            self.assertEqual(result['progress']['step'],128)
            output = root/'output/cpu-native'
            self.assertEqual({p.name for p in (output/'dataset').iterdir()}, {'manifest.json','train.jsonl','val.jsonl'})
            self.assertFalse((output/'initial').exists())
            slots = root/'checkpoints/cpu-native'
            self.assertEqual({p.name for p in slots.iterdir() if (p/'model.safetensors').exists()}, {'current','best','final','step-128-immutable'})
            self.assertNotEqual(file_sha256(slots/'final/model.safetensors'), file_sha256(parent/'model.safetensors'))
            self.assertEqual(sum(c['completed'] for c in result['audit']['conditions'].values()),136)
            self.assertEqual(len(list((output/'audit-step128').glob('*/*/token_traces/*.json'))),136)
            self.assertEqual(len(list((output/'audit-step128').glob('*/*/memory_traces/episodes/*.gz'))),136)
