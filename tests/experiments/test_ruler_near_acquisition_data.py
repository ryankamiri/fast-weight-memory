"""Matched-distance dataset invariants, including exact original transfer rows."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tokenizers.decoders import ByteLevel

from evaluation.storage import file_sha256
from scripts.ruler_numeric_data import build as build_original
from scripts.ruler_near_acquisition_data import build
from tests.test_balanced_retrieval import tiny_tokenizer


class RulerNearAcquisitionTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = tiny_tokenizer()
        self.tokenizer.backend_tokenizer.decoder = ByteLevel()

    def source(self, root):
        source = root / 'original'
        build_original(self.tokenizer, 'Read the numbers.\n{context}\nWhat number for {query}?',
                       ' The number is', 'The grass is green. The sky is blue. The sun is yellow.',
                       ['entity' + chr(97 + index) for index in range(24)],
                       [{'index': str(index), 'input': 'Number ' + str(9000000 + index),
                         'outputs': [str(9000000 + index)]} for index in range(16)], source, digit_width=1)
        return source

    def test_all_families_lengths_filler_labels_and_splits_preserved(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.source(root)
            hashes = {path.name: file_sha256(path) for path in source.iterdir()}
            output = root / 'near'
            manifest = build(self.tokenizer, source, output)
            split_keys = {}
            for split, count in (('train', 64), ('val', 32)):
                old = [json.loads(line) for line in (source / f'{split}.jsonl').read_text().splitlines()]
                new = [json.loads(line) for line in (output / f'{split}.jsonl').read_text().splitlines()]
                self.assertEqual(len(new), count)
                split_keys[split] = {row['metadata']['query_key'] for row in new}
                for left, right in zip(old, new, strict=True):
                    for name in ('index', 'example_id', 'group_id', 'answer', 'outputs'):
                        self.assertEqual(left[name], right[name])
                    self.assertEqual(len(left['prompt_input_ids']), len(right['prompt_input_ids']))
                    self.assertEqual(len(left['input_ids']), len(right['input_ids']))
                    self.assertEqual(left['labels'], right['labels'])
                    self.assertEqual(right['input_ids'][-1], self.tokenizer.eos_token_id)
                    self.assertEqual(self.tokenizer.encode(right['prompt'], add_special_tokens=False), right['prompt_input_ids'])
                    gap = right['metadata']['verified_gap_tokens']
                    self.assertTrue(128 < gap <= 192)
                    self.assertTrue(right['metadata']['beyond_kv128'])
                    needle = f"One of the special magic numbers for {left['metadata']['query_key']} is: {left['answer']}.\n"
                    self.assertEqual(left['prompt'].replace(needle, ''), right['prompt'].replace(needle, ''))
                for start in range(0, count, 4):
                    family = new[start:start + 4]
                    self.assertEqual(len({row['group_id'] for row in family}), 1)
                    self.assertEqual(len({row['answer'] for row in family}), 4)
                    self.assertEqual({row['metadata']['assignment'] for row in family}, {0, 1, 2, 3})
                self.assertEqual(manifest['files'][split]['sha256'], file_sha256(output / f'{split}.jsonl'))
            self.assertFalse(split_keys['train'] & split_keys['val'])
            original_val = [json.loads(line) for line in (source / 'val.jsonl').read_text().splitlines()]
            self.assertEqual(json.loads((output / 'far.json').read_text()), original_val)
            self.assertEqual((source / 'official.json').read_bytes(), (output / 'official.json').read_bytes())
            self.assertEqual(manifest['parent_manifest_sha256'], hashes['manifest.json'])
            self.assertEqual(hashes, {path.name: file_sha256(path) for path in source.iterdir()})
            with self.assertRaises(FileExistsError):
                build(self.tokenizer, source, output)

    def test_changed_source_is_rejected_before_destination_created(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.source(root)
            with (source / 'train.jsonl').open('a') as stream:
                stream.write('\n')
            with self.assertRaisesRegex(ValueError, 'Source file changed'):
                build(self.tokenizer, source, root / 'near')
            self.assertFalse((root / 'near').exists())

    def test_semantic_split_overlap_and_incomplete_family_rejected(self):
        for corruption in ('overlap', 'assignment'):
            with self.subTest(corruption=corruption), TemporaryDirectory() as directory:
                root = Path(directory)
                source = self.source(root)
                split = 'val' if corruption == 'overlap' else 'train'
                path = source / f'{split}.jsonl'
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                if corruption == 'overlap':
                    first_train = json.loads((source / 'train.jsonl').read_text().splitlines()[0])
                    for row in rows[:4]:
                        row['metadata']['query_key'] = first_train['metadata']['query_key']
                else:
                    rows[1]['metadata']['assignment'] = 0
                path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
                manifest_path = source / 'manifest.json'
                manifest = json.loads(manifest_path.read_text())
                manifest['files'][split]['sha256'] = file_sha256(path)
                manifest_path.write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, 'disjoint' if corruption == 'overlap' else 'complete'):
                    build(self.tokenizer, source, root / 'near')
                self.assertFalse((root / 'near').exists())
