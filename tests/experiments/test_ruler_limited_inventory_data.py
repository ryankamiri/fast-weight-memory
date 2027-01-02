"""Actual-tokenizer preservation tests for the bounded inventory intervention."""

from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from transformers import AutoTokenizer

from evaluation.storage import file_sha256
from scripts.external_retrieval_panel_data import MODEL_REVISION
from scripts.ruler_limited_inventory_data import build

P = Path(__file__).resolve().parents[2]/'experiment_results/taal/64_multiepoch_retrieval_2026-12-01'


class InventoryTests(unittest.TestCase):
    def test_frozen_actual_tokenizer_intervention(self):
        source = P/'ruler-benchmark-native/prepared-runtime-validated'
        if not source.exists():
            self.skipTest('Local frozen evidence unavailable')
        tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B-Base', revision=MODEL_REVISION,local_files_only=True)
        paths = [source/f'{s}.jsonl' for s in ('train','val')] + [source/'manifest.json']
        before = {str(p):file_sha256(p) for p in paths}
        with TemporaryDirectory() as temp:
            output=Path(temp)/'prepared'
            original_read = Path.read_text
            def guarded_read(path, *args, **kwargs):
                if path.name in ('test.jsonl','test.official.jsonl'):
                    raise AssertionError('Sealed test opened')
                return original_read(path,*args,**kwargs)
            with patch.object(Path,'read_text',guarded_read):
                manifest=build(tokenizer,source,P/'ruler-numeric/prepared',P/'ruler-benchmark-native/parent-training_metadata.json',output)
            self.assertEqual(sorted(manifest['inventory_counts']['train'].values()),[64]*8)
            self.assertEqual(sorted(manifest['inventory_counts']['val'].values()),[16]*8)
            cohorts=json.loads((output/'cohorts.json').read_text())
            self.assertEqual(sorted(Counter(r['answer'] for r in cohorts['known32']).values()),[4]*8)
            for name in ('known32','novel32'):
                families={r['metadata']['family_id'] for r in cohorts[name]}
                self.assertEqual(len(families),8)
                for family in families:
                    members=[r for r in cohorts[name] if r['metadata']['family_id']==family]
                    self.assertEqual(len(members),4)
                    self.assertEqual(len({r['answer'] for r in members}),4)
                    self.assertEqual(len({r['input'].replace(r['answer'],'VALUE') for r in members}),1)
            self.assertEqual(len({r['answer'] for r in cohorts['novel32']}),32)
            self.assertEqual(len(cohorts['train8']),8)
            self.assertEqual(len({r['answer'] for r in cohorts['train8']}),8)
            parent_values={json.loads(line)['answer'] for line in (P/'ruler-numeric/prepared/train.jsonl').read_text().splitlines()}
            self.assertFalse(set(manifest['inventory']) & parent_values)
            train=[json.loads(line) for line in (output/'train.jsonl').read_text().splitlines()]
            val=[json.loads(line) for line in (output/'val.jsonl').read_text().splitlines()]
            train_bindings={(r['metadata']['query_key'],r['answer']) for r in train}
            self.assertFalse(train_bindings & {(r['metadata']['query_key'],r['answer']) for r in val})
            for known,novel in zip(cohorts['known32'],cohorts['novel32'],strict=True):
                self.assertEqual(known['example_id'],novel['example_id'])
                self.assertGreater(known['metadata']['verified_gap_tokens'],128)
                self.assertEqual(known['input'].replace(known['answer'],'VALUE'),novel['input'].replace(novel['answer'],'VALUE'))
                self.assertEqual(known['labels'][-1],tokenizer.eos_token_id)
                self.assertEqual(len(known['input_ids']),len(novel['input_ids']))
            self.assertEqual({p.name for p in output.iterdir()},{'train.jsonl','val.jsonl','manifest.json','cohorts.json'})
            self.assertEqual(before,{str(p):file_sha256(p) for p in paths})
            with self.assertRaises(FileExistsError):
                build(tokenizer,source,P/'ruler-numeric/prepared',P/'ruler-benchmark-native/parent-training_metadata.json',output)
