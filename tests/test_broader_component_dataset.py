import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from transformers import AutoTokenizer
from data.retrieval import load_retrieval_splits
from evaluation.storage import atomic_json
from scripts.broader_component_dataset import build,value_graph,FIRST,SECOND
from scripts.modal_word_recombination import RECOMBINATIONS,build_recombination
from scripts.word_stage2_dataset import build_stage2,write_stage2
from training.config import load_config

class BroaderDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer=AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B-Base',revision='da87bfb608c14b7cf20ba1ce41287e8de496c0cd',local_files_only=True)

    def test_balanced_graph_excludes_ancestry_and_old_holdout(self):
        train,held=value_graph(set(RECOMBINATIONS),set(RECOMBINATIONS.values()))
        self.assertEqual(Counter(v.split()[0]for v in train),dict.fromkeys(FIRST,4))
        self.assertEqual(Counter(v.split()[1]for v in train),dict.fromkeys(SECOND,4))
        self.assertEqual(len(set(train)),48);self.assertEqual(len(set(held)),32)
        self.assertFalse(set(held)&(set(train)|set(RECOMBINATIONS)|set(RECOMBINATIONS.values())))
        self.assertEqual({v.split()[0]for v in held},set(FIRST))
        self.assertEqual({v.split()[1]for v in held},set(SECOND))

    def test_actual_tokenizer_build_loader_and_manifest(self):
        texts=[f'The visitor discussed topic {i} beside the library before returning home. '*100 for i in range(12)]
        spec={'keys':[f'KEY{i}'for i in range(4)],'new_keys':[f'FRESH{i}'for i in range(4)],'values':list(RECOMBINATIONS),
              'new_values':['summer ocean','snowy leaf','snowy eagle','snowy shell'],'filler_sources':texts[:8],'new_filler_sources':texts[8:]}
        splits,spec=build_stage2(self.tokenizer,spec)
        with TemporaryDirectory()as directory:
            root=Path(directory);stage2=root/'stage2';write_stage2(self.tokenizer,splits,spec,stage2)
            recomb=root/'recomb';recomb.mkdir()
            atomic_json(recomb/'ancestry.json',{'sources':[],'unique_task_answers':spec['values']})
            atomic_json(recomb/'cohorts.json',build_recombination(self.tokenizer,splits['train'],set(spec['values'])))
            output=root/'broader';manifest=build(self.tokenizer,stage2,recomb,output)
            self.assertEqual(manifest['files']['train']['rows'],256)
            cfg=load_config(Path(__file__).resolve().parents[1]/'training/configs/taal/varied_retrieval_input_rmsnorm.yaml')
            cfg.data.manifest_path=str(output/'manifest.json');cfg.data.split_files={s:str(output/f'{s}.jsonl')for s in ('train','val')};cfg.data.seq_len=512
            loaded,_=load_retrieval_splits(cfg.data);self.assertEqual([len(loaded[s])for s in ('train','val')],[256,16])
            rows=[json.loads(line)for line in (output/'train.jsonl').read_text().splitlines()]
            for i in range(0,256,4):
                batch=rows[i:i+4];self.assertEqual(len({r['group_id']for r in batch}),1);self.assertEqual(len({r['answer']for r in batch}),4)
            cohorts=json.loads((output/'cohorts.json').read_text());self.assertEqual(sum(map(len,cohorts.values())),160)
            self.assertEqual(cohorts['old_recombinations'],json.loads((recomb/'cohorts.json').read_text())['recombined_values'])
            self.assertEqual(Counter(r['answer']for r in cohorts['regression']),dict.fromkeys(spec['values'],2))
            with self.assertRaises(FileExistsError):build(self.tokenizer,stage2,recomb,output)
