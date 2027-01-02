from contextlib import chdir
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock,patch
import torch
from evaluation.storage import atomic_json,file_sha256
import scripts.modal_babilong_eos_parity as worker
from test_acquisition32 import fixture

class FixedEOSParityTests(unittest.TestCase):
    def test_actual_worker_entrypoint_four_paths_with_padding(self):
        torch.set_num_threads(1)
        with TemporaryDirectory()as directory:
            root=Path(directory);parent,_,_,tokenizer=fixture(root)
            metadata=json.loads((parent/'training_metadata.json').read_text());metadata['progress']['step']=2048;atomic_json(parent/'training_metadata.json',metadata)
            rows=[]
            for i in range(8):
                prompt='Remember amber. '+'Text. '*i+'Answer:';ids=tokenizer.encode(prompt,add_special_tokens=False);answer=tokenizer.encode(' amber',add_special_tokens=False);targets=answer+[tokenizer.eos_token_id]
                rows.append({'example_id':str(i),'prompt':prompt,'prompt_input_ids':ids,'input_ids':ids+targets,'labels':[-100]*len(ids)+targets})
            data=root/'parity-data';data.mkdir();(data/'train.jsonl').write_text(''.join(json.dumps(r)+'\n'for r in rows));atomic_json(data/'manifest.json',{'files':{'train':{'sha256':file_sha256(data/'train.jsonl')}}})
            request={'name':'cpu-eos-parity','dataset_sha256':'a'*64,'source_sha256':'b'*64,'suite':'varied-answer-eos','hours':.25,'attempts':1}
            with chdir(root),patch.object(worker,'prepare_workspace'),patch.object(worker,'initial_checkpoint_source',return_value=parent),patch.object(worker,'artifacts',MagicMock()),patch.object(worker,'executions',MagicMock()),patch.object(worker.modal,'current_function_call_id',return_value='cpu'):
                result=worker.evaluate.local(request,str(parent),file_sha256(parent/'training_metadata.json'),str(data),file_sha256(data/'manifest.json'),'cpu')
            self.assertTrue(result['complete']);self.assertTrue(result['parameters_unchanged']);self.assertEqual(result['optimizer_updates'],0)
            records=json.loads((root/'output/cpu-eos-parity/records.json').read_text());self.assertEqual(len(records),32)
            self.assertEqual({r['mode']for r in records},{'train-b4','eval-b1','eval-b4','cached-gold-b1'});self.assertTrue(any(r['padding']>0 for r in records))
            self.assertTrue(all(r['finite']for r in records));self.assertTrue(all(r['expected_token_ids'][-1]==tokenizer.eos_token_id for r in records))
            for r in records:
                if 'batch_model_loss'in r:self.assertAlmostEqual(r['batch_model_loss'],r['batch_explicit_loss'],places=4)
