from contextlib import chdir
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import torch

from architectures.taal.qwen.configuration import TaalQwen3Config
from architectures.ttcd.qwen.causal_lm import TTCDQwen3ForCausalLM
from evaluation.storage import atomic_json, file_sha256
from evaluation.shared.__main__ import source_fingerprint
from scripts.babilong_adaptation_dataset import render_row
from scripts.retrieval_parallel_audit import baseline_config
import scripts.modal_curriculum_baselines as worker
from test_acquisition32 import fixture


class CurriculumBaselinesTests(unittest.TestCase):
    def test_actual192_generations_and_prompt_parity(self):
        self.run_panels(['babilong','ruler-seven-digit','ruler-one-digit'])

    def test_single_panel_uses_only64_generations(self):
        self.run_panels(['babilong'])

    def test_native_panel_uses128_rows_and128_generation_budget(self):
        self.run_panels(['ruler-native'])

    def test_native_partial_resume_reuses211_and_generates45(self):
        self.run_panels(['ruler-native'], resume=True)

    def test_limited_known_novel_match128_generations_and_hash_guard(self):
        self.run_panels(['ruler-limited-known','ruler-limited-novel'])

    def test_word_evicted_panel_uses64_matched_generations(self):
        self.run_panels(['ruler-native-words-evicted32'])

    def test_limited_word_known_novel_panels(self):
        self.run_panels(['ruler-limited-words-known', 'ruler-limited-words-novel'])

    def test_recovery_shards_cover128_once_per_host(self):
        self.run_panels(['ruler-word-recovery-shard0', 'ruler-word-recovery-shard1'])

    def run_panels(self, names, resume=False):
        torch.set_num_threads(1)
        with TemporaryDirectory() as directory:
            root=Path(directory)
            parent,_,_,tokenizer=fixture(root)
            datasets={}
            for name in names:
                source=root/name;source.mkdir()
                rows=[]
                count = 128 if name in ('ruler-native', 'ruler-native-words-evicted32') or name.startswith('ruler-word-recovery-') else 32
                for index in range(count):
                    if name=='babilong':
                        row=render_row({'input':'Mary went to the kitchen.','question':'Where is Mary?','target':'kitchen'},index,'val',tokenizer)
                    else:
                        text='The number is 7. Which number? The number is'
                        row={'index':str(index),'example_id':str(index),'input':text,'outputs':['7'],'prompt_input_ids':tokenizer.encode(text,add_special_tokens=False)}
                    if name == 'ruler-native-words-evicted32':
                        row['input'] = '7 ' + 'filler ' * 140 + text
                        row['prompt_input_ids'] = tokenizer.encode(row['input'], add_special_tokens=False)
                        row['metadata'] = {'verified_gap_tokens':len(row['prompt_input_ids'])-1, 'value_token_span':[0,1]}
                    if name.startswith('ruler-word-recovery-'):
                        row={'example_id':str(index),'prompt':text,'answer':'7','prompt_input_ids':tokenizer.encode(text,add_special_tokens=False),'metadata':{}}
                    rows.append(row)
                (source/'val.jsonl').write_text(''.join(json.dumps(row)+'\n'for row in rows))
                atomic_json(source/'manifest.json',{'generator_version':'ruler-benchmark-native-v1','design_version':'ruler-benchmark-native-words-v1' if name == 'ruler-native-words-evicted32' else 'ruler-benchmark-native-v1','files':{'val':{'rows':count,'sha256':file_sha256(source/'val.jsonl')}}})
                if name.startswith('ruler-limited-'):
                    atomic_json(source/'cohorts.json',{'known32':rows,'novel32':rows})
                    atomic_json(source/'manifest.json',{'generator_version':'ruler-benchmark-native-v1','design_version':'ruler-native-limited-word-inventory-v1' if '-words-' in name else 'ruler-native-limited-inventory-v1','cohorts_sha256':file_sha256(source/'cohorts.json')})
                if name.startswith('ruler-word-recovery-'):
                    atomic_json(source/'manifest.json',{'generator_version':'binding-learnability-v1','design_version':'ruler-word-recovery-v1','files':{'val':{'rows':count,'sha256':file_sha256(source/'val.jsonl')}}})
                datasets[name]={'path':str(source),'manifest_sha256':file_sha256(source/'manifest.json')}

            def baseline(name,device,output,row,precision):
                cfg=baseline_config(TaalQwen3Config.from_pretrained(parent),4096 if name=='u_full'else 128)
                torch.manual_seed(123)
                return TTCDQwen3ForCausalLM(cfg).eval(),tokenizer,{'checkpoint':'tiny','tokenizer':'tiny','precision':'fp32','source_sha256':source_fingerprint(),'attention_window':4096 if name=='u_full' else 128,'trainable_parameters':0,'fast_weight_layers':[]}
            request={'name':'cpu-baselines','dataset_sha256':'a'*64,'source_sha256':'b'*64,'suite':'varied-answer-eos','hours':.25,'attempts':1}
            with chdir(root),patch.object(worker,'prepare_workspace'),patch.object(worker,'artifacts',MagicMock()),patch.object(worker,'cache',MagicMock()),patch.object(worker,'executions',MagicMock()),patch.object(worker.modal,'current_function_call_id',return_value='cpu'),patch.object(worker,'load_baseline',side_effect=baseline):
                result=worker.evaluate.local(request,datasets,'cpu')
            self.assertTrue(result['complete'])
            self.assertEqual(sum(x['completed']for x in result['conditions'].values()),sum(256 if n == 'ruler-native' else 128 if n.startswith('ruler-word-recovery-') else 64 for n in names))
            self.assertEqual(len(list((root/'output/cpu-baselines').glob('*/*/token_traces/*.json'))),sum(256 if n == 'ruler-native' else 128 if n.startswith('ruler-word-recovery-') else 64 for n in names))

            if any(name.startswith('ruler-native') for name in names):
                for mode in ('full-attention','sliding-window'):
                    manifest=json.loads((root/f'output/cpu-baselines/{mode}/{names[0]}/manifest.json').read_text())
                    self.assertEqual(manifest['dataset']['max_new_tokens'],128)
                    self.assertTrue(manifest['save_traces'])
            if names == ['ruler-native-words-evicted32']:
                for mode in ('full-attention', 'sliding-window'):
                    chosen=json.loads((root/f'output/cpu-baselines/{mode}/{names[0]}/examples.json').read_text())
                    self.assertEqual([r['example_id'] for r in chosen], [str(i) for i in range(32)])
                source=Path(datasets[names[0]]['path'])
                changed=[json.loads(line) for line in (source/'val.jsonl').read_text().splitlines()]
                changed[0]['metadata']['value_token_span']=[len(changed[0]['prompt_input_ids'])-1,len(changed[0]['prompt_input_ids'])]
                (source/'val.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in changed))
                manifest=json.loads((source/'manifest.json').read_text())
                manifest['files']['val']['sha256']=file_sha256(source/'val.jsonl')
                atomic_json(source/'manifest.json',manifest)
                datasets[names[0]]['manifest_sha256']=file_sha256(source/'manifest.json')
                request['name']='cpu-visible-word-guard'
                with chdir(root),patch.object(worker,'prepare_workspace'),patch.object(worker,'artifacts',MagicMock()),patch.object(worker,'cache',MagicMock()),patch.object(worker,'executions',MagicMock()),patch.object(worker.modal,'current_function_call_id',return_value='cpu-guard'),patch.object(worker,'load_baseline',side_effect=AssertionError('No model should load with visible value')),self.assertRaisesRegex(ValueError,'not fully evicted'):
                    worker.evaluate.local(request,datasets,'cpu')
            if names[0].startswith('ruler-word-recovery-'):
                for mode in ('full-attention','sliding-window'):
                    identities=[]
                    for name in names:
                        path=root/f'output/cpu-baselines/{mode}/{name}'
                        manifest=json.loads((path/'manifest.json').read_text())
                        self.assertEqual(manifest['dataset']['max_new_tokens'],128)
                        self.assertTrue(manifest['save_traces'])
                        identities.extend(row['example_id'] for row in json.loads((path/'examples.json').read_text()))
                    self.assertEqual(identities,[str(i) for i in range(128)])
            if resume:
                previous = root/'output/cpu-baselines'
                path = previous/'sliding-window/ruler-native/predictions.jsonl'
                path.write_text('\n'.join(path.read_text().splitlines()[:83])+'\n')
                before = {str(p.relative_to(previous)):file_sha256(p) for p in previous.rglob('*') if p.is_file()}
                request['name'] = 'cpu-resumed'
                loaded = []
                def resumed_baseline(*args):
                    loaded.append(args[0])
                    return baseline(*args)
                with chdir(root),patch.object(worker,'prepare_workspace'),patch.object(worker,'artifacts',MagicMock()),patch.object(worker,'cache',MagicMock()),patch.object(worker,'executions',MagicMock()),patch.object(worker.modal,'current_function_call_id',return_value='cpu2'),patch.object(worker,'load_baseline',side_effect=resumed_baseline):
                    result=worker.evaluate.local(request,datasets,'cpu',resume_from='output/cpu-baselines')
                self.assertTrue(result['complete'], result)
                self.assertEqual(loaded,['u_sw128'])
                self.assertEqual((result['reused_generations'],result['new_generations']),(211,45))
                self.assertEqual(before,{str(p.relative_to(previous)):file_sha256(p) for p in previous.rglob('*') if p.is_file()})
                self.assertEqual(len(list((root/'output/cpu-resumed').glob('*/*/token_traces/*.json'))),256)
                request_path=previous/'request.json'
                original=request_path.read_text()
                changed=json.loads(original);changed['precision']='bf16'
                atomic_json(request_path,changed)
                with chdir(root),self.assertRaisesRegex(ValueError,'execution settings changed'):
                    worker.restore_native_results('output/cpu-baselines',Path('output/rejected'),datasets,{'ruler-native':rows})
                request_path.write_text(original)
            if names[0].startswith('ruler-limited-'):
                for mode in ('full-attention','sliding-window'):
                    for name in names:
                        manifest=json.loads((root/f'output/cpu-baselines/{mode}/{name}/manifest.json').read_text())
                        self.assertEqual(manifest['dataset']['max_new_tokens'],128)
                        self.assertTrue(manifest['save_traces'])
                (Path(datasets[names[0]]['path'])/'cohorts.json').write_text('{}')
                request['name']='cpu-tampered-cohorts'
                with chdir(root),patch.object(worker,'prepare_workspace'),patch.object(worker,'artifacts',MagicMock()),patch.object(worker,'cache',MagicMock()),patch.object(worker,'executions',MagicMock()),patch.object(worker.modal,'current_function_call_id',return_value='cpu3'),patch.object(worker,'load_baseline',side_effect=AssertionError('No model should load for corrupt cohorts')),self.assertRaisesRegex(ValueError,'cohorts changed'):
                    worker.evaluate.local(request,datasets,'cpu')
