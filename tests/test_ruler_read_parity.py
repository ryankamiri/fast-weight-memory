from contextlib import chdir
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch
import torch
from evaluation.storage import atomic_json, file_sha256
from scripts.external_retrieval_panel_data import evidence_distance
import scripts.modal_ruler_read_parity as worker
from test_acquisition32 import fixture


class RulerReadParityTests(unittest.TestCase):
    def test_actual_checkpoint_generation_paths_and_traces(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as directory:
            root=Path(directory); old,_,_,tokenizer=fixture(root)
            parent=root/'checkpoints/fixture/step1920';parent.parent.mkdir(parents=True);old.rename(parent)
            config=json.loads((parent/'config.json').read_text());config.update(working_memory_size=128,memory_chunk_size=8,execution_precision='fp32')
            atomic_json(parent/'config.json',config)
            metadata=json.loads((parent/'training_metadata.json').read_text());metadata['progress']['step']=1920
            metadata['files']['config.json']=file_sha256(parent/'config.json');atomic_json(parent/'training_metadata.json',metadata)
            source=root/'panel';source.mkdir()
            rows=[{'index':i,'input':'Magic number for KEY is 123. '+('neutral filler. '*15 if i%2 else '')+'Question: KEY?',
                   'answer_prefix':' Answer:', 'outputs':['123'],'length':1024} for i in range(16)]
            evidence=[evidence_distance(row,tokenizer,'ruler')for row in rows]
            self.assertEqual([r['index']for r,e in worker.select_examples(rows,evidence)],[0,2,1,3])
            path=source/'ruler.jsonl';path.write_text(''.join(json.dumps(r)+'\n'for r in rows))
            manifest={'schema':'external-retrieval-panel-v1','ruler_max_seq_length':1024,'ruler_seed':43,
                'files':{'ruler':{'rows':16,'sha256':file_sha256(path)}},
                'panels':{'ruler':{'task':'niah_single_1','max_new_tokens':128,'revision':'fixture','evidence':evidence}}}
            atomic_json(source/'manifest.json',manifest)
            request={'name':'cpu-ruler-parity','dataset_sha256':'a'*64,'source_sha256':'b'*64,
                     'suite':'varied-answer-eos','hours':.25,'attempts':1}
            args=(request,'checkpoints/fixture/step1920',file_sha256(parent/'training_metadata.json'),str(source),file_sha256(source/'manifest.json'),'cpu')
            with chdir(root),patch.object(worker,'prepare_workspace'),patch.object(worker,'executions',MagicMock()),patch.object(worker,'artifacts',MagicMock()),patch.object(worker,'cache',MagicMock()),patch.object(worker.modal,'current_function_call_id',return_value='cpu'):
                bad=list(args);bad[2]='0'*64
                with self.assertRaisesRegex(ValueError,'metadata SHA256'):worker.evaluate.local(*bad)
                bad=list(args);bad[4]='0'*64
                with self.assertRaisesRegex(ValueError,'manifest hash'):worker.evaluate.local(*bad)
                result=worker.evaluate.local(*args)
            self.assertTrue(result['complete'],result)
            output=root/'output/cpu-ruler-parity'
            self.assertEqual(len(list(output.glob('*/first-logits-*.pt'))),8)
            self.assertEqual(len(list(output.glob('*/token_traces/*.json'))),8)
            self.assertEqual(len(list(output.glob('*/memory_traces/episodes/*.gz'))),8)
            for mode in ['reads-on','reads-off']:
                probes=json.loads((output/mode/'first-logits-parity.json').read_text());self.assertEqual(len(probes),4)
                for probe in probes:
                    self.assertEqual(probe['status'],'completed');self.assertIn('probability',probe['cached']['eos'])
                    self.assertEqual(probe['memory_read_scale'],float(mode=='reads-on'))
                    self.assertLess(probe['max_abs'],.001)
                    self.assertEqual(probe['cached']['top1'],probe['full']['top1'])
