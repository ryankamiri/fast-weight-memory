"""Real CPU gradients and read-only Adam trials for matched numeric distances."""

import copy
from dataclasses import asdict
from contextlib import chdir
from unittest.mock import MagicMock, patch
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest

from jaxtyping import UInt8
import torch

from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from architectures.taal.qwen.configuration import TaalQwen3Config
from data.dataloader import CausalLMCollator
from evaluation.storage import atomic_json, file_sha256
import scripts.modal_ruler_gradient_distance as worker
from scripts.ruler_gradient_distance import diagnose, distance_rows, verify_optimizer
from training.config import load_config
from training.engine import forward_batch
from training.optimization import build_optimizer
from training.train import configure_trainable_parameters
from test_chunk8_lr_resume import assert_tree_equal
from tests.test_balanced_retrieval import tiny_tokenizer
from tokenizers.decoders import ByteLevel


def fixture():
    tokenizer = tiny_tokenizer()
    tokenizer.backend_tokenizer.decoder = ByteLevel()
    template = 'Read the numbers.\n{context}\nWhat is the number for {query}?'
    manifest = {'prompt_template': template, 'answer_prefix': ' The number is'}
    filler = 'The grass is green. The sky is blue.\n' * 14
    rows = []
    for index, value in enumerate('2048'):
        prompt = (template + manifest['answer_prefix']).format(
            query='albatross', context=f'One of the special magic numbers for albatross is: {value}.\n' + filler)
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        answer = tokenizer.encode(' ' + value, add_special_tokens=False) + [tokenizer.eos_token_id]
        rows.append({'index': str(index), 'example_id': str(index), 'group_id': 'family0',
                     'prompt': prompt, 'input': prompt, 'answer': value, 'outputs': [value],
                     'prompt_input_ids': ids, 'input_ids': ids + answer, 'labels': [-100] * len(ids) + answer,
                     'metadata': {'query_key': 'albatross'}})
    config = load_config('training/configs/taal/varied_retrieval_input_rmsnorm.yaml')
    config.data.batch_size = 4
    config.optimizer.lr = 3e-4
    config.training.gradient_accumulation_steps = 1
    config.training.gradient_checkpointing = False
    config.loss.reduction = 'example_mean'
    config.loss.eos_weight = 1.0
    config.model.memory_chunk_size = 8
    config.model.memory_dim = 4
    config.model.working_memory_size = 128
    config.model.execution_precision = 'fp32'
    fields = asdict(config.model)
    fields.pop('model_id')
    fields.pop('revision')
    architecture = TaalQwen3Config(vocab_size=len(tokenizer), eos_token_id=tokenizer.eos_token_id,
                                   hidden_size=8, intermediate_size=12, num_hidden_layers=1,
                                   num_attention_heads=2, num_key_value_heads=1, head_dim=4, **fields)
    model = TaalQwen3ForCausalLM(architecture)
    with torch.no_grad():
        model.model.layers[0].taal.residual_gate.fill_(0.2)
    configure_trainable_parameters(model, 'taal_only')
    optimizer = build_optimizer(model, config)
    # Establish actual nonzero Adam moments with a real canonical training step.
    short = [{'input_ids': row['input_ids'][-8:], 'labels': [-100] * 5 + row['input_ids'][-3:]} for row in rows]
    output = forward_batch(model, CausalLMCollator(tokenizer.eos_token_id)(short), config.loss)
    output.loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    state = {'optimizer': optimizer.state_dict(), 'trainable_parameters': [name for name, value in model.named_parameters() if value.requires_grad]}
    return model, tokenizer, config, state, rows, manifest


class RulerGradientDistanceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_real_gradient_components_adam_trials_and_exact_source_preservation(self):
        model, tokenizer, config, state, rows, manifest = fixture()
        original_rows = copy.deepcopy(rows)
        conditions = distance_rows(rows, manifest, tokenizer)
        self.assertEqual(rows, original_rows)
        self.assertEqual(distance_rows(rows, manifest, tokenizer, ('just_evicted',)),
                         {'just_evicted': conditions['just_evicted']})
        with self.assertRaisesRegex(ValueError, 'known'):
            distance_rows(rows, manifest, tokenizer, ('unknown',))
        expected_length = len(rows[0]['input_ids'])
        for values in conditions.values():
            self.assertEqual({len(row['input_ids']) for row in values}, {expected_length})
            self.assertEqual([row['answer'] for row in values], list('2048'))
        self.assertLess(conditions['visible'][0]['metadata']['verified_gap_tokens'], 128)
        self.assertGreater(conditions['just_evicted'][0]['metadata']['verified_gap_tokens'], 128)
        self.assertLessEqual(conditions['just_evicted'][0]['metadata']['verified_gap_tokens'], 192)
        self.assertGreaterEqual(conditions['far_evicted'][0]['metadata']['verified_gap_tokens'], 256)
        before_model = copy.deepcopy(model.state_dict())
        before_state = copy.deepcopy(state)
        rng: UInt8[torch.Tensor, "N_rng"] = torch.get_rng_state().clone()
        model.eval()
        with TemporaryDirectory() as directory:
            result = diagnose(model, tokenizer, config, state, conditions, directory)
            self.assertTrue(result['complete'])
            self.assertTrue(result['source_preserved'])
            self.assertEqual(len(list(Path(directory).glob('*.json'))), 4)
        assert_tree_equal(self, before_model, model.state_dict())
        assert_tree_equal(self, before_state, state)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertFalse(model.training)
        self.assertTrue(all(value.grad is None for value in model.parameters()))
        for entry in result['conditions'].values():
            self.assertEqual(set(entry['gradients']), {'digit', 'whitespace', 'eos', 'combined'})
            self.assertEqual(entry['losses']['digit']['tokens'], 4)
            self.assertEqual(set(entry['component_cosines']), {'digit_vs_whitespace', 'digit_vs_eos', 'digit_vs_combined'})
            for value in entry['component_cosines'].values():
                self.assertIsNotNone(value)
                self.assertLessEqual(abs(value), 1.000001)
            for mode in ('fresh_moments', 'saved_moments'):
                trial = entry['optimizer_trials'][mode]
                self.assertGreater(trial['parameter_delta']['total'], 0)
                self.assertLessEqual(trial['clipped_gradient']['total'], 1.00001)
            self.assertIsNotNone(entry['fresh_saved_delta_cosine'])

    def test_rejects_recipe_order_or_family_confounds(self):
        model, tokenizer, config, state, rows, manifest = fixture()
        state['trainable_parameters'] = list(reversed(state['trainable_parameters']))
        with self.assertRaisesRegex(ValueError, 'order'):
            verify_optimizer(model, config, state)
        with self.assertRaisesRegex(ValueError, 'complete'):
            distance_rows(rows[:3], manifest, tokenizer)
        rows[1]['prompt'] = rows[1]['prompt'].replace('grass', 'rock')
        with self.assertRaisesRegex(ValueError, 'filler'):
            distance_rows(rows, manifest, tokenizer)

    def test_deadline_is_partial_not_success(self):
        model, tokenizer, config, state, rows, manifest = fixture()
        with TemporaryDirectory() as directory:
            result = diagnose(model, tokenizer, config, state, distance_rows(rows, manifest, tokenizer),
                              directory, deadline=time.time() - 1)
        self.assertFalse(result['complete'])
        self.assertEqual(result['conditions'], {})
        self.assertTrue(result['source_preserved'])

    def test_actual_cpu_worker_validates_and_preserves_checkpoint_files(self):
        model, tokenizer, config, state, rows, manifest = fixture()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            parent = root / 'word-step1920'
            model.save_pretrained(parent)
            tokenizer.save_pretrained(parent)
            torch.save(state, parent / 'trainer_state.pt')
            metadata = {'progress': {'step': 1920}, 'training_config': config.to_dict(),
                        'files': {path.name: file_sha256(path) for path in parent.iterdir() if path.is_file()}}
            atomic_json(parent / 'training_metadata.json', metadata)
            metadata_sha = file_sha256(parent / 'training_metadata.json')
            dataset = root / 'data'
            dataset.mkdir()
            (dataset / 'train.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
            manifest.update(design_version='ruler-numeric-counterbalanced-v1', digit_width=1,
                            files={'train': {'sha256': file_sha256(dataset / 'train.jsonl')}})
            atomic_json(dataset / 'manifest.json', manifest)
            request = {'name': 'numeric-gradient-distance-test', 'dataset_sha256': 'a' * 64,
                       'source_sha256': 'b' * 64, 'suite': 'varied-answer-eos', 'hours': 1 / 3, 'attempts': 1}
            with chdir(root), patch.object(worker, 'prepare_workspace'), patch.object(worker, 'initial_checkpoint_source', return_value=parent), patch.object(worker, 'artifacts', MagicMock()), patch.object(worker, 'executions', MagicMock()), patch.object(worker.modal, 'current_function_call_id', return_value='cpu-test'):
                result = worker.inspect.local(request, str(parent), metadata_sha, str(dataset),
                                              file_sha256(dataset / 'manifest.json'), device='cpu')
            self.assertTrue(result['complete'])
            self.assertTrue(result['checkpoint_files_preserved'])
            self.assertEqual(result['training_updates'], 0)
            self.assertEqual(result['hard_timeout_seconds'], 1200)
            self.assertEqual(file_sha256(parent / 'training_metadata.json'), metadata_sha)
            self.assertFalse(result['diagnostic']['precision']['matmul_tf32'])
            for name, expected in metadata['files'].items():
                self.assertEqual(file_sha256(parent / name), expected)
