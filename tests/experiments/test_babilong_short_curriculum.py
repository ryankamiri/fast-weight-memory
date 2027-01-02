import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from transformers import AutoTokenizer
from scripts.babilong_adaptation_dataset import build as build_full
from scripts.babilong_short_curriculum_data import build,shorten_context,latest_locations,MOTION
from data.retrieval import load_retrieval_splits
from training.config import load_config
from training.legacy.retrieval_validation import RetrievalValidation

class ShortCurriculumTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t=AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B-Base',revision='da87bfb608c14b7cf20ba1ce41287e8de496c0cd',local_files_only=True)

    def test_preserves_every_person_and_order_without_gold_input(self):
        text='Mary went to the garden. John travelled to the office. Mary moved to the kitchen. '+('The blue clouds drifted above the quiet hills. '*90)
        short,check=shorten_context(text,'Where is Mary?',self.t)
        self.assertEqual([m[0]for m in MOTION.finditer(text)],[m[0]for m in MOTION.finditer(short)])
        self.assertEqual(latest_locations(short),{'Mary':'kitchen','John':'office'})
        self.assertGreater(check['last_fact_to_prompt_tokens'],128)
        self.assertTrue(384<=check['short_prompt_tokens']<=448)
        with self.assertRaises(ValueError):shorten_context(text,'Where is Mary?',self.t,minimum=64,maximum=128)

    def test_actual_loader_validator_and_unchanged_full_evaluations(self):
        raw=[{'input':f'Mary went to the garden. John moved to the office. Mary moved to the kitchen. Entry number {i}. '+('The blue clouds drifted above the quiet hills. '*90),'question':'Where is Mary?','target':' kitchen'}for i in range(100)]
        with TemporaryDirectory()as directory:
            p=Path(directory);source=p/'source.json';source.write_text(json.dumps(raw));full=p/'full';build_full(self.t,source,full)
            out=p/'short';manifest=build(self.t,full,out);co=json.loads((out/'cohorts.json').read_text());original=json.loads((full/'cohorts.json').read_text())
            self.assertEqual(co['dev'],original['dev']);self.assertEqual(co['fresh'],original['fresh']);self.assertEqual(len(co['short_dev']),16)
            cfg=load_config(Path(__file__).resolve().parents[2]/'training/configs/taal/varied_retrieval_input_rmsnorm.yaml');cfg.data.manifest_path=str(out/'manifest.json');cfg.data.split_files={s:str(out/f'{s}.jsonl')for s in ('train','val')};cfg.data.seq_len=512;cfg.model.working_memory_size=128;cfg.model.max_persistent_kv_tokens=0;cfg.validation.context_access='evicted';cfg.validation.probe_families=1
            loaded,_=load_retrieval_splits(cfg.data);self.assertEqual({s:len(v)for s,v in loaded.items()},{'train':32,'val':16})
            validator=RetrievalValidation(cfg,self.t,p/'probes');self.assertEqual(len(validator.examples['train']),1)
            for row in loaded['train']+loaded['val']:
                self.assertEqual(self.t.encode(row['prompt'],add_special_tokens=False),row['prompt_input_ids'])
                self.assertGreater(row['metadata']['verified_gap_tokens'],128)
            with self.assertRaises(FileExistsError):build(self.t,full,out)
