from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from transformers import AutoTokenizer

from data.retrieval import load_retrieval_splits
from scripts.word_counterbalanced_dataset import build_datasets, write_datasets
from training.config import load_config


class CrossedWordDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B-Base',
            revision='da87bfb608c14b7cf20ba1ce41287e8de496c0cd', local_files_only=True)

    def test_actual_tokenizer_balance_eviction_split_identity_and_loader(self):
        fillers = [text * 100 for text in ('The road continued beside the fields. ',
            'A visitor entered the library. ', 'Several clouds moved across the sky. ',
            'The boat reached the harbor before sunset. ')]
        args = (self.tokenizer, ['KEY0', 'KEY1', 'KEY2', 'KEY3'],
                ['amber anchor', 'silver river', 'golden shell', 'quiet forest'], fillers,
                ['NEWKEY0', 'NEWKEY1'])
        arms, specification = build_datasets(*args)
        self.assertEqual(build_datasets(*args), (arms, specification))
        for condition, splits in arms.items():
            self.assertEqual({k: len(v) for k,v in splits.items()}, {'train':32,'val':32,'held_combinations':32})
            unique = len({tuple(r['prompt_input_ids']) for r in splits['train']})
            self.assertEqual(unique, 32 if condition == 'counterbalanced' else 8)
            self.assertTrue(all(r['metadata']['verified_gap_tokens'] == 192 for rs in splits.values() for r in rs))
            self.assertEqual(Counter(r['answer'] for r in splits['train']), {v:8 for v in args[2]})
        by_cell = defaultdict(set)
        for row in arms['counterbalanced']['train']:
            by_cell[(row['metadata']['query_key'],row['metadata']['filler_index'])].add(row['answer'])
        self.assertTrue(all(len(values)==4 for values in by_cell.values()))
        with TemporaryDirectory() as directory:
            destination = Path(directory)/'data'
            write_datasets(self.tokenizer, arms, specification, destination)
            cfg = load_config(Path(__file__).resolve().parents[2]/'training/configs/taal/varied_retrieval_input_rmsnorm.yaml')
            for condition in arms:
                base = destination/condition
                cfg.data.manifest_path = str(base/'manifest.json')
                cfg.data.split_files = {s:str(base/f'{s}.jsonl') for s in ('train','val')}
                cfg.data.seq_len = 512
                splits,_ = load_retrieval_splits(cfg.data)
                self.assertEqual(len(splits['train']),32)
                self.assertEqual(len(splits['val']),32)
            with self.assertRaises(FileExistsError):
                write_datasets(self.tokenizer,arms,specification,destination)

    def test_rejects_unequal_value_tokens_and_answer_leakage(self):
        values=['amber anchor','silver river','golden shell','quiet forest']
        fillers=['The quiet day continued. '*100]*4
        with self.assertRaises(ValueError):
            build_datasets(self.tokenizer,['A','B','C','D'],values,fillers,['E','F'])
        with self.assertRaises(ValueError):
            build_datasets(self.tokenizer,['A','B','C','D'],values[:3]+['a very long complicated answer'],fillers,['E','F'])
