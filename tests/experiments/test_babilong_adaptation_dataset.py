import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from transformers import AutoTokenizer
from data.retrieval import load_retrieval_splits
from evaluation.shared.benchmarks import BabilongBenchmark
from scripts.babilong_adaptation_dataset import build,render_row
from training.config import load_config

class BabilongAdaptationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer=AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B-Base',revision='da87bfb608c14b7cf20ba1ce41287e8de496c0cd',local_files_only=True)

    def test_latest_person_sentence_and_exact_official_prefix(self):
        raw={'input':'Mary went to the garden. John moved to the office. Mary travelled to the kitchen. '+('The flowers were lovely. '*60),
             'question':'Where is Mary?','target':' kitchen'}
        row=render_row(raw,17,'train',self.tokenizer);md=row['metadata']
        self.assertEqual(md['support_sentence'],'Mary travelled to the kitchen.')
        official=BabilongBenchmark('qa1').prepare(dict(raw,example_id=row['example_id']),self.tokenizer)
        self.assertEqual(row['prompt_input_ids'],self.tokenizer.encode(row['prompt'],add_special_tokens=False))
        self.assertTrue(row['prompt'].endswith('\nAnswer:'))
        self.assertGreater(md['verified_gap_tokens'],128)
        a,b=md['fact_token_spans'][0];self.assertEqual(self.tokenizer.decode(row['prompt_input_ids'][a:b]).strip(),'kitchen')
        expected=self.tokenizer.encode(' kitchen',add_special_tokens=False)+[self.tokenizer.eos_token_id]
        self.assertEqual(row['labels'],[-100]*len(row['prompt_input_ids'])+expected)
        with self.assertRaises(ValueError):render_row(raw|{'target':'garden'},17,'train',self.tokenizer)

    def test_disjoint_ids_contexts_and_real_loader(self):
        raw=[{'input':f'Entry number {i}. Mary went to the kitchen. '+('The flowers were lovely. '*80),
              'question':'Where is Mary?','target':' kitchen'}for i in range(100)]
        with TemporaryDirectory()as directory:
            root=Path(directory);source=root/'1k.json';source.write_text(json.dumps(raw));out=root/'prepared'
            manifest=build(self.tokenizer,source,out);co=json.loads((out/'cohorts.json').read_text())
            train=[json.loads(r)for r in (out/'train.jsonl').read_text().splitlines()]
            self.assertEqual([r['metadata']['raw_index']for r in train],list(range(16,48)))
            self.assertEqual([r['metadata']['raw_index']for r in co['dev']],list(range(16)))
            self.assertEqual([r['metadata']['raw_index']for r in co['fresh']],list(range(48,64)))
            cfg=load_config(Path(__file__).resolve().parents[2]/'training/configs/taal/varied_retrieval_input_rmsnorm.yaml')
            cfg.data.manifest_path=str(out/'manifest.json');cfg.data.split_files={s:str(out/f'{s}.jsonl')for s in ('train','val')};cfg.data.seq_len=2048
            from training.legacy.retrieval_validation import RetrievalValidation
            cfg.model.working_memory_size=128
            cfg.model.max_persistent_kv_tokens=0
            cfg.validation.probe_families=1
            cfg.validation.context_access='evicted'
            validator=RetrievalValidation(cfg,self.tokenizer,root/'probes')
            self.assertEqual(len(validator.examples['train']),1)
            splits,_=load_retrieval_splits(cfg.data);self.assertEqual({k:len(v)for k,v in splits.items()},{'train':32,'val':16})
            self.assertTrue(all(r['metadata']['query_person']=='Mary'for r in train))
            self.assertEqual(len({r['metadata']['query_key']for rows in [train,*co.values()]for r in rows}),64)
            self.assertEqual(manifest['source']['rows'],100)
            with self.assertRaises(FileExistsError):build(self.tokenizer,source,out)
            raw[48]=raw[16];source.write_text(json.dumps(raw))
            with self.assertRaises(ValueError):build(self.tokenizer,source,root/'duplicate')
