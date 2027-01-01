from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from transformers import AutoTokenizer
from data.retrieval import load_retrieval_splits
from scripts.word_stage2_dataset import build_stage2,write_stage2
from training.config import load_config

class Stage2DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer=AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B-Base',
            revision='da87bfb608c14b7cf20ba1ce41287e8de496c0cd',local_files_only=True)

    def test_crossed_counts_loader_balance_and_held_axes(self):
        values=['amber anchor','silver river','golden shell','quiet forest','bronze candle','coral star','green castle','cedar maple']
        new_values=['winter apple','summer cloud','lunar island','violet lake']
        texts=[f'The visitor discussed topic {i} beside the library before returning home. '*100 for i in range(12)]
        spec={'keys':[f'KEY{i}' for i in range(4)],'new_keys':[f'FRESH{i}' for i in range(4)],
              'values':values,'new_values':new_values,'filler_sources':texts[:8],'new_filler_sources':texts[8:]}
        splits,spec=build_stage2(self.tokenizer,spec)
        self.assertEqual(len(splits['train']),128)
        self.assertEqual(len(splits['held_combinations']),128)
        self.assertTrue(all(len(rows)==32 for rows in splits['cohorts'].values()))
        self.assertTrue(all(len(rows)==8 for rows in splits['pretraining'].values()))
        self.assertEqual(Counter(r['answer'] for r in splits['train']),{v:16 for v in values})
        for i in range(0,128,8):
            block=splits['train'][i:i+8]
            self.assertEqual(len({r['group_id'] for r in block}),1)
            self.assertEqual({r['answer'] for r in block},set(values))
        self.assertEqual({r['answer'] for r in splits['cohorts']['new_values']},set(new_values))
        self.assertTrue(set(spec['fillers']).isdisjoint(spec['new_fillers']))
        with TemporaryDirectory() as directory:
            output=Path(directory)/'dataset';write_stage2(self.tokenizer,splits,spec,output)
            cfg=load_config(Path(__file__).resolve().parents[1]/'training/configs/taal/varied_retrieval_input_rmsnorm.yaml')
            cfg.data.manifest_path=str(output/'manifest.json');cfg.data.split_files={s:str(output/f'{s}.jsonl') for s in ('train','val')}
            cfg.data.seq_len=512
            loaded,_=load_retrieval_splits(cfg.data)
            self.assertEqual([len(loaded[s]) for s in ('train','val')],[128,32])
            with self.assertRaises(FileExistsError):write_stage2(self.tokenizer,splits,spec,output)
