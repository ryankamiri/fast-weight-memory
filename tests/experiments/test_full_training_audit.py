from contextlib import chdir
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest

import torch
from tokenizers.decoders import ByteLevel

from architectures.taal.qwen.configuration import TaalQwen3Config
from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from evaluation.storage import file_sha256, read_results
from scripts.modal_full_training_audit import audit_checkpoint, compare_serial
from tests.test_balanced_retrieval import tiny_tokenizer
import test_varied_early_audit


class FullTrainingAuditTests(unittest.TestCase):
    def test_real_c8_B4_backend_traces_scoring_and_resume(self):
        torch.set_num_threads(1)
        tokenizer = tiny_tokenizer()
        tokenizer.backend_tokenizer.decoder = ByteLevel()
        fixture = test_varied_early_audit.EarlyAuditTests()
        fixture.tokenizer = tokenizer
        rows = fixture.rows('train', 4)[::2]
        self.assertEqual(len({len(r['prompt_input_ids']) for r in rows}), 1)
        config = TaalQwen3Config(vocab_size=len(tokenizer), hidden_size=8, intermediate_size=12,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=4,
            working_memory_size=128, max_persistent_kv_tokens=0, memory_dim=4, memory_depth=2,
            memory_chunk_size=8, memory_conv_kernel_size=4, num_persistent_tokens=8,
            memory_pre_rmsnorm=True, memory_max_write_grad_norm=1.0, execution_precision='fp32',
            eos_token_id=tokenizer.eos_token_id)
        config._attn_implementation = 'sdpa'
        model = TaalQwen3ForCausalLM(config).eval()
        with torch.no_grad():
            model.lm_head.weight.zero_()
        with TemporaryDirectory() as directory, chdir(directory):
            checkpoint = Path('step-768-immutable')
            model.save_pretrained(checkpoint)
            tokenizer.save_pretrained(checkpoint)
            weights = file_sha256(checkpoint / 'model.safetensors')
            (checkpoint / 'training_metadata.json').write_text(json.dumps({'progress': {'step': 768},
                'files': {'model.safetensors': weights}}))
            metadata = file_sha256(checkpoint / 'training_metadata.json')
            manifest = Path('manifest.json')
            manifest.write_text('{}')
            # Actual shared backend, C8 generation, scoring, traces and checkpoint loading.
            serial_root = Path('serial')
            (serial_root / 'seen16').mkdir(parents=True)
            (serial_root / 'seen16/predictions.jsonl').write_text('')
            output = Path('audit')
            args = (checkpoint, weights, metadata, {'train256': rows}, manifest,
                    serial_root, output, time.time()+120, 'a'*64, 'cpu')
            result = audit_checkpoint(*args)
            self.assertTrue(result['complete'])
            predictions = read_results(output / 'train256/predictions.jsonl', 'example_id')
            self.assertEqual(len(predictions), 4)
            self.assertEqual(len(list((output / 'train256/memory_traces').rglob('*.gz'))), 4)
            m = json.loads((output / 'train256/manifest.json').read_text())
            self.assertEqual(m['batching']['max_batch_size'], 4)
            self.assertEqual(m['batching']['planning_scope'], 'global-fixed-example-order')
            (serial_root / 'seen16/predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in predictions.values()))
            # Partial resume: remove one committed result; original grouping persists.
            path = output / 'train256/predictions.jsonl'
            kept = list(predictions.values())[:3]
            path.write_text(''.join(json.dumps(r)+'\n' for r in kept))
            result = audit_checkpoint(*args)
            self.assertTrue(result['complete'])
            resumed = read_results(path, 'example_id')
            self.assertEqual(len(resumed), 4)
            for r in kept:
                self.assertEqual(resumed[r['example_id']], r)
            self.assertEqual(result['cohorts']['train256']['serial_comparison']['completed_overlap'], 4)
            self.assertFalse(result['cohorts']['train256']['serial_comparison']['rerun_automatically'])
            with self.assertRaisesRegex(ValueError, 'metadata changed'):
                audit_checkpoint(checkpoint, weights, 'b'*64, {'train256': rows}, manifest,
                                 serial_root, output, time.time()+120, 'a'*64, 'cpu')

    def test_serial_mismatch_is_recorded_not_hidden(self):
        rows = [{'example_id': 'a', 'answer':'x'}]
        old = {'a': {'generated_token_ids':[1], 'stop_reason':'eos','hypothesis':'x','scores':{'exact_match':1}}}
        new = {'a': {'generated_token_ids':[2], 'stop_reason':'max_new_tokens','hypothesis':'y','scores':{'exact_match':0}}}
        result = compare_serial(rows, new, old)
        self.assertEqual(len(result['differences']), 1)
        self.assertEqual(len(result['differences'][0]['fields']), 4)
        self.assertFalse(result['rerun_automatically'])

    def test_freeze_exact_terminal_run_checks_hashes_and_preserves_parent(self):
        from unittest.mock import patch, MagicMock
        import scripts.modal_full_training_audit as worker
        with TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / 'checkpoints/chunk8-b4-lr0003-matched2048examples-20261201/final'
            original.mkdir(parents=True)
            for filename in ['model.safetensors', 'trainer_state.pt']:
                (original / filename).write_bytes(filename.encode())
            metadata = {'progress': {'step': 768}, 'training_config': {'fixed': True},
                        'files': {name: file_sha256(original / name) for name in ['model.safetensors', 'trainer_state.pt']}}
            (original / 'training_metadata.json').write_text(json.dumps(metadata))
            digest = file_sha256(original / 'training_metadata.json')
            with patch('scripts.cloud_training.source_fingerprint', return_value='a'*64), patch.object(worker, 'artifacts', MagicMock()):
                receipt = worker.freeze_final.local('a'*64, metadata['files']['model.safetensors'], digest, directory)
                self.assertEqual(receipt['progress']['step'], 768)
                self.assertEqual(file_sha256(original / 'training_metadata.json'), digest)
                self.assertEqual(worker.freeze_final.local('a'*64, metadata['files']['model.safetensors'], digest, directory), receipt)
                with self.assertRaisesRegex(ValueError, 'differs from receipt'):
                    worker.freeze_final.local('a'*64, 'b'*64, digest, directory)

    def test_entire_worker_real256_train32_val_and_serial_overlap(self):
        from unittest.mock import patch, MagicMock
        import scripts.modal_full_training_audit as worker
        from scripts.varied_retrieval import generation
        from scripts.modal_batching_pilots import TimedAudit
        torch.set_num_threads(1)
        tokenizer = tiny_tokenizer()
        tokenizer.backend_tokenizer.decoder = ByteLevel()
        fixture = test_varied_early_audit.EarlyAuditTests()
        fixture.tokenizer = tokenizer
        train, val = fixture.rows('train', 128), fixture.rows('val', 32)
        config = TaalQwen3Config(vocab_size=len(tokenizer), hidden_size=8, intermediate_size=12,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=4,
            working_memory_size=128, max_persistent_kv_tokens=0, memory_dim=4, memory_depth=2,
            memory_chunk_size=8, memory_conv_kernel_size=4, num_persistent_tokens=8,
            memory_pre_rmsnorm=True, memory_max_write_grad_norm=1.0, execution_precision='fp32',
            eos_token_id=tokenizer.eos_token_id)
        config._attn_implementation = 'sdpa'
        model = TaalQwen3ForCausalLM(config).eval()
        with torch.no_grad():
            model.lm_head.weight.zero_()
        with TemporaryDirectory() as directory, chdir(directory):
            checkpoint = Path('step-768-immutable')
            model.save_pretrained(checkpoint)
            tokenizer.save_pretrained(checkpoint)
            weights = file_sha256(checkpoint / 'model.safetensors')
            (checkpoint / 'training_metadata.json').write_text(json.dumps({'progress': {'step': 768},
                'files': {'model.safetensors': weights}}))
            metadata = file_sha256(checkpoint / 'training_metadata.json')
            dataset = Path('dataset')
            dataset.mkdir()
            for name, rows in [('train', train), ('val', val)]:
                (dataset / f'{name}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            manifest = {'files': {name: {'sha256': file_sha256(dataset / f'{name}.jsonl')}
                                  for name in ['train','val']}}
            (dataset / 'manifest.json').write_text(json.dumps(manifest))
            (dataset / 'audit-cohorts.json').write_text(json.dumps({'val32': val}))
            serial = Path('serial')
            provenance = {'checkpoint': str(checkpoint), 'checkpoint_sha256': weights,
                          'tokenizer':str(checkpoint), 'precision':'fp32'}
            for name, rows in [('seen16', train[:16]), ('val32', val)]:
                self.assertTrue(generation(model, tokenizer, provenance, rows, serial/name,
                    TimedAudit(time.time()+120), dataset_manifest=dataset/'manifest.json',
                    max_new_tokens=32))
            request = {'name':'cpu-full-training-coverage', 'dataset_sha256':'a'*64,
                       'source_sha256':'b'*64, 'suite':'varied-answer-eos', 'hours':0.75,'attempts':1}
            with patch.object(worker, 'prepare_workspace') as prepare, \
                 patch.object(worker, 'artifacts', MagicMock()) as volume, \
                 patch.object(worker, 'executions', MagicMock()) as guard, \
                 patch.object(worker.modal, 'current_function_call_id', return_value='cpu-only'):
                guard.put.return_value = True
                result = worker.evaluate.local(request, str(checkpoint), weights, metadata,
                    str(dataset), file_sha256(dataset/'manifest.json'), str(serial), 'cpu')
                self.assertTrue(result['complete'])
                self.assertEqual(result['cohorts']['train256']['completed'],256)
                self.assertEqual(result['cohorts']['val32']['completed'],32)
                for name, n in [('train256',16), ('val32',32)]:
                    overlap=result['cohorts'][name]['serial_comparison']
                    self.assertEqual(overlap['completed_overlap'],n)
                    self.assertEqual(overlap['differences'],[])
                self.assertEqual(len(list((Path('output')/request['name']).rglob('*.gz'))),288)
                prepare.assert_called_once()
                volume.commit.assert_called_once()
                guard.put.return_value=False
                with self.assertRaisesRegex(ValueError,'already exists'):
                    worker.evaluate.local(request,str(checkpoint),weights,metadata,str(dataset),
                        file_sha256(dataset/'manifest.json'),str(serial),'cpu')
                with self.assertRaisesRegex(ValueError,'45-minute'):
                    worker.evaluate.local(dict(request,hours=1),str(checkpoint),weights,metadata,
                        str(dataset),file_sha256(dataset/'manifest.json'),str(serial),'cpu')
