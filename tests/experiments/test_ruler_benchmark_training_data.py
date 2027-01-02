"""CPU-only checks of native placement, partition isolation and supervised tokens."""

import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evaluation.storage import file_sha256
from scripts.ruler_benchmark_training_data import COUNTS, SEEDS, freeze, generator_command
from scripts.external_retrieval_panel_data import MODEL_REVISION, RULER_REVISION
from tests.test_balanced_retrieval import tiny_tokenizer


class NativeRulerDataTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = tiny_tokenizer()
        self.provenance = {'ruler_revision': RULER_REVISION, 'tokenizer_revision': MODEL_REVISION}
        self.counts = {s: 2 for s in COUNTS}
        self.cohorts = {}
        for si, split in enumerate(COUNTS):
            rows = []
            for i in range(2):
                value = str(1000000 + si * 10 + i)
                fact = f'One of the special magic numbers for amber is: {value}.\n'
                filler = 'The grass is green. ' * 20
                context = fact + filler if i == 0 else filler + fact
                rows.append({'index': i, 'input': context + '\nWhat number for amber?',
                             'answer_prefix': ' The number is', 'outputs': [value]})
            self.cohorts[split] = rows

    def test_freeze_preserves_native_rows_labels_lengths_and_positions(self):
        original = copy.deepcopy(self.cohorts)
        with TemporaryDirectory() as root:
            out = Path(root) / 'data'
            manifest = freeze(self.tokenizer, self.cohorts, out, self.provenance, counts=self.counts)
            self.assertEqual(original, self.cohorts)
            self.assertEqual(manifest['config'], {'kv_window': 128})
            self.assertEqual(manifest['tokenizer_backend'], json.loads(self.tokenizer.backend_tokenizer.to_str()))
            self.assertEqual(manifest['special_tokens'], self.tokenizer.special_tokens_map)
            for split in COUNTS:
                rows = [json.loads(x) for x in (out / f'{split}.jsonl').read_text().splitlines()]
                raw = [json.loads(x) for x in (out / f'{split}.official.jsonl').read_text().splitlines()]
                self.assertEqual(raw, original[split])
                self.assertTrue(rows[0]['metadata']['beyond_kv128'])
                self.assertFalse(rows[1]['metadata']['beyond_kv128'])
                for row in rows:
                    self.assertNotIn('answerable', row['metadata'])
                    prompt = row['prompt_input_ids']; answer = self.tokenizer.encode(' ' + row['answer'], add_special_tokens=False) + [self.tokenizer.eos_token_id]
                    self.assertEqual(row['input_ids'], prompt + answer)
                    self.assertEqual(row['labels'], [-100] * len(prompt) + answer)
                    self.assertLessEqual(len(prompt) + 128, 1024)
                self.assertEqual(manifest['files'][f'{split}.jsonl']['sha256'], file_sha256(out / f'{split}.jsonl'))
            with self.assertRaises(FileExistsError):
                freeze(self.tokenizer, self.cohorts, out, self.provenance, counts=self.counts)

    def test_duplicate_assignment_and_prompt_fail_without_output(self):
        for exact in (True, False):
            rows = copy.deepcopy(self.cohorts)
            rows['val'][0] = copy.deepcopy(rows['train'][0])
            if not exact:
                rows['val'][0]['input'] += ' different filler'
            with TemporaryDirectory() as root:
                out = Path(root) / 'data'
                with self.assertRaisesRegex(ValueError, 'Duplicate'):
                    freeze(self.tokenizer, rows, out, self.provenance, counts=self.counts)
                self.assertFalse(out.exists())

    def test_revision_seed_length_and_answer_guards(self):
        with TemporaryDirectory() as root:
            for change in ('revision', 'seed', 'length', 'answer'):
                rows = copy.deepcopy(self.cohorts); provenance = dict(self.provenance); seeds = dict(SEEDS)
                if change == 'revision': provenance['ruler_revision'] = 'unverified'
                if change == 'seed': seeds['val'] = seeds['train']
                if change == 'length': rows['train'][0]['input'] += 'x ' * 1100
                if change == 'answer': rows['train'][0]['outputs'] = ['not a number']
                with self.assertRaises(ValueError):
                    freeze(self.tokenizer, rows, Path(root) / change, provenance, seeds, self.counts)

    def test_generator_uses_official_unmodified_recipe(self):
        commands = [generator_command('upstream', 'model', 'generated', s, 'template') for s in COUNTS]
        for split, cmd in zip(COUNTS, commands):
            args = dict(zip(cmd[2::2], cmd[3::2]))
            self.assertEqual(args['--num_samples'], str(COUNTS[split]))
            self.assertEqual(args['--random_seed'], str(SEEDS[split]))
            self.assertEqual(args['--max_seq_length'], '1024')
            self.assertEqual(args['--type_haystack'], 'noise')
            self.assertEqual(args['--type_needle_k'], 'words')
            self.assertEqual(args['--type_needle_v'], 'numbers')
            self.assertNotIn('--answer_position', args)
