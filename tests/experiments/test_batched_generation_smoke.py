import copy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.modal_batched_generation_smoke import select_rows, measure, compare
from tests import test_equal_length_generation as fixtures


class BatchedGenerationSmokeTests(unittest.TestCase):
    def test_real_model_serial_vs_B4_capture_export_and_comparison(self):
        fixture = fixtures.EqualLengthGenerationTests()
        fixture.setUp()
        class Tokenizer:
            def decode(self, ids, **kwargs):
                return str(ids[0])
        rows = [{'example_id': f'row-{index}', 'prompt_input_ids': prompt}
                for index, prompt in enumerate(fixture.prompts)]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            serial = [measure(fixture.model, Tokenizer(), [row], 1, root / f'b1-{index}', 3)
                      for index, row in enumerate(rows)]
            batched = measure(fixture.model, Tokenizer(), rows, 4, root / 'b4', 3)
            result = compare(serial, batched)
            self.assertTrue(result['passed'], result)
            self.assertEqual(len(list(root.rglob('*.gz'))), 8)
            self.assertGreater(result['speedup'], 0)
            wrong = copy.deepcopy(batched)
            wrong['rows'][0]['generated_token_ids'] = [-1]
            self.assertFalse(compare(serial, wrong)['passed'])
            wrong = copy.deepcopy(batched)
            wrong['rows'][0]['trace']['reads'][0]['injected_norm'] += 1
            self.assertFalse(compare(serial, wrong)['passed'])

    def test_selects_distinct_real_equal_length_rows_without_padding(self):
        rows = [{'example_id': str(i), 'prompt_input_ids': [1, i, 3]} for i in range(8)]
        rows += [{'example_id': 'long', 'prompt_input_ids': [1, 2, 3, 4]}]
        selected = select_rows({'new_keys': rows})
        self.assertEqual(len(selected), 8)
        self.assertTrue(all(len(row['prompt_input_ids']) == 3 for row in selected))
        with self.assertRaisesRegex(ValueError, 'Duplicate prompts'):
            select_rows({'new_keys': [rows[0]] * 4})


    def test_checkpoint_receipt_requires_weights_hash_not_metadata_hash(self):
        from scripts.modal_learned_parity import checkpoint_receipt
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory)
            weights = b"dummy serialized weights for receipt hashing"
            weights_sha = hashlib.sha256(weights).hexdigest()
            (checkpoint / "model.safetensors").write_bytes(weights)
            (checkpoint / "config.json").write_text("{}")
            metadata = json.dumps({"progress": {"step": 16},
                                   "files": {"model.safetensors": weights_sha}}).encode()
            (checkpoint / "training_metadata.json").write_bytes(metadata)
            metadata_sha = hashlib.sha256(metadata).hexdigest()
            receipt = checkpoint_receipt(checkpoint, weights_sha)
            self.assertEqual(receipt["weights_sha256"], weights_sha)
            self.assertEqual(receipt["metadata_sha256"], metadata_sha)
            with self.assertRaisesRegex(ValueError, "Checkpoint weights differ"):
                checkpoint_receipt(checkpoint, metadata_sha)

    def test_entire_modal_entrypoint_real_checkpoint_tokenizer_generation_and_export(self):
        from contextlib import chdir
        from unittest.mock import patch, MagicMock
        import torch
        from architectures.taal.qwen.configuration import TaalQwen3Config
        from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
        from evaluation.storage import file_sha256
        from tests.test_balanced_retrieval import tiny_tokenizer
        import scripts.modal_batched_generation_smoke as worker

        torch.set_num_threads(1)
        tokenizer = tiny_tokenizer()
        config = TaalQwen3Config(vocab_size=len(tokenizer), hidden_size=8, intermediate_size=12,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=4,
            working_memory_size=128, max_persistent_kv_tokens=0, memory_dim=4, memory_depth=2,
            memory_chunk_size=1, memory_conv_kernel_size=4, num_persistent_tokens=8,
            memory_pre_rmsnorm=True, memory_max_write_grad_norm=1.0, execution_precision='fp32',
            eos_token_id=tokenizer.eos_token_id)
        config._attn_implementation = 'sdpa'
        model = TaalQwen3ForCausalLM(config).eval()
        with torch.no_grad():
            model.lm_head.weight.zero_()
        with TemporaryDirectory() as directory, chdir(directory):
            checkpoint = Path('tiny-checkpoint')
            model.save_pretrained(checkpoint)
            tokenizer.save_pretrained(checkpoint)
            weights_sha = file_sha256(checkpoint / 'model.safetensors')
            (checkpoint / 'training_metadata.json').write_text(json.dumps({
                'progress': {'step': 16}, 'files': {'model.safetensors': weights_sha}}))
            cohorts = Path('cohorts.json')
            cohorts.write_text(json.dumps({'new_keys': [
                {'example_id': f'row-{i}', 'prompt_input_ids': [3, i + 4, 2]}
                for i in range(4)]}))
            cohort_sha = file_sha256(cohorts)
            request = {'name': 'cpu-entire-batch-smoke', 'dataset_sha256': 'a' * 64,
                       'source_sha256': 'b' * 64, 'suite': 'varied-answer-eos',
                       'hours': 0.25, 'attempts': 1}
            # Substitute only remote mount/bootstrap and volume durability;
            # all checkpoint, config, tokenizer, cohort, and generation paths are real.
            with patch.object(worker, 'prepare_workspace') as prepare, \
                 patch.object(worker, 'artifacts', MagicMock()) as artifacts, \
                 patch.object(worker, 'PARENT', str(checkpoint)), \
                 patch.object(worker, 'PARENT_SHA', weights_sha), \
                 patch.object(worker, 'COHORTS', str(cohorts)), \
                 patch.object(worker, 'COHORTS_SHA', cohort_sha):
                result = worker.benchmark.local(request, False, 'cpu')
            prepare.assert_called_once()
            self.assertTrue(result['complete'])
            self.assertTrue(result['comparisons']['B4']['passed'], result)
            self.assertEqual(result['checkpoint']['weights_sha256'], weights_sha)
            self.assertEqual(result['cohorts_sha256'], cohort_sha)
            self.assertEqual(len(result['B1_results']), 4)
            self.assertGreaterEqual(artifacts.commit.call_count, 2)
            output = Path('output') / request['name']
            self.assertEqual(len(list(output.rglob('*.gz'))), 8)
            saved = json.loads((output / 'results.json').read_text())
            self.assertEqual(saved['comparisons'], result['comparisons'])
