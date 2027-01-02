"""Real-tokenizer word-template/value intervention and split isolation."""

from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from transformers import AutoTokenizer
from evaluation.storage import file_sha256
from scripts.external_retrieval_panel_data import MODEL_REVISION
from scripts.ruler_words_training_data import build

P=Path(__file__).resolve().parents[2]/'experiment_results/taal/64_multiepoch_retrieval_2026-12-01'


class WordDataTests(unittest.TestCase):
    def test_actual_tokenizer_preservation(self):
        source=P/'ruler-benchmark-native/prepared-runtime-validated'
        tokenizer=AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B-Base',revision=MODEL_REVISION,local_files_only=True)
        before={s:file_sha256(source/(s+'.jsonl'))for s in ('train','val')}
        original_read=Path.read_text
        def safe_read(path,*args,**kwargs):
            if path.name in ('test.jsonl','test.official.jsonl'):raise AssertionError('Sealed test opened')
            return original_read(path,*args,**kwargs)
        with TemporaryDirectory()as temporary,patch.object(Path,'read_text',safe_read):
            fresh=Path(temporary)/'fresh';limited=Path(temporary)/'limited'
            fm,lm=build(tokenizer,source,P/'ruler-benchmark-native/parent-training_metadata.json',P/'broader-components/prepared',fresh,limited,P/'ruler-limited-inventory/prepared-counterbalanced')
            self.assertEqual(fm['counts'],{'train':512,'val':128})
            fresh_rows={s:[json.loads(l)for l in(fresh/(s+'.jsonl')).read_text().splitlines()]for s in ('train','val')}
            self.assertFalse({r['answer']for r in fresh_rows['train']}&{r['answer']for r in fresh_rows['val']})
            for s,items in fresh_rows.items():
                originals=[json.loads(l)for l in(source/(s+'.jsonl')).read_text().splitlines()]
                self.assertEqual(len({r['answer']for r in items}),len(items))
                for old,new in zip(originals,items,strict=True):
                    expected=old['prompt'].replace(old['answer'],'VALUE').replace('special magic numbers','special magic words').replace('special magic number','special magic word').replace('about the number afterwards','about the word afterwards')
                    self.assertEqual(expected,new['prompt'].replace(new['answer'],'VALUE'))
                    self.assertEqual(old['metadata']['query_key'],new['metadata']['query_key'])
                    self.assertLessEqual(len(new['prompt_input_ids'])+128,1024)
                    self.assertEqual(new['labels'][-1],tokenizer.eos_token_id)
                    self.assertEqual(new['labels'][:len(new['prompt_input_ids'])],[-100]*len(new['prompt_input_ids']))
            lr=[json.loads(l)for l in(limited/'train.jsonl').read_text().splitlines()]
            self.assertEqual(sorted(Counter(r['answer']for r in lr).values()),[64]*8)
            c=json.loads((limited/'cohorts.json').read_text())
            self.assertEqual(sorted(Counter(r['answer']for r in c['known32']).values()),[4]*8)
            for k,n in zip(c['known32'],c['novel32'],strict=True):
                self.assertEqual(k['example_id'],n['example_id'])
                self.assertEqual(k['prompt'].replace(k['answer'],'VALUE'),n['prompt'].replace(n['answer'],'VALUE'))
                self.assertLessEqual(k['metadata']['value_token_span'][1],len(k['prompt_input_ids'])-128)
            self.assertEqual(before,{s:file_sha256(source/(s+'.jsonl'))for s in ('train','val')})
