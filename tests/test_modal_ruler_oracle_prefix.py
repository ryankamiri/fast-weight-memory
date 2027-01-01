"""Actual CPU oracle worker startup, generation, and immutable source checks."""
from contextlib import chdir
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock,patch
import torch
from evaluation.storage import atomic_json,file_sha256
import scripts.modal_ruler_oracle_prefix as worker
import test_modal_ruler_digit_credit as digit_fixture
from test_ruler_gradient_distance import fixture

class OracleWorkerTests(unittest.TestCase):
    def test_actual_worker_all72_generations(self):
        torch.set_num_threads(1)
        model,tokenizer,config,state,_,_=fixture()
        with TemporaryDirectory() as directory:
            root=Path(directory);parent=root/'native-step128';model.save_pretrained(parent);tokenizer.save_pretrained(parent)
            torch.save(state,parent/'trainer_state.pt')
            metadata={'progress':{'step':128,'examples_seen':512},'training_config':config.to_dict(),'files':{p.name:file_sha256(p) for p in parent.iterdir() if p.is_file()}}
            atomic_json(parent/'training_metadata.json',metadata)
            before={p.name:file_sha256(p) for p in parent.iterdir() if p.is_file()}
            rows=digit_fixture.DigitWorkerTests().rows(tokenizer,'val',128)
            for i in (2,3):
                prompt=' x '*80+rows[i]['prompt'].replace(' x '*80,'')
                rows[i]['prompt']=prompt;rows[i]['prompt_input_ids']=tokenizer.encode(prompt,add_special_tokens=False)
            dataset=root/'dataset';dataset.mkdir();path=dataset/'val.jsonl';path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            atomic_json(dataset/'manifest.json',{'files':{'val':{'sha256':file_sha256(path)}}})
            request=dict(name='cpu-oracle-prefix',dataset_sha256='a'*64,source_sha256='b'*64,suite='varied-answer-eos',hours=.25,attempts=1)
            with chdir(root),patch.object(worker,'prepare_workspace'),patch.object(worker,'initial_checkpoint_source',return_value=parent),patch.object(worker,'artifacts',MagicMock()),patch.object(worker,'executions',MagicMock()),patch.object(worker.modal,'current_function_call_id',return_value='cpu'):
                result=worker.evaluate.local(request,str(parent),file_sha256(parent/'training_metadata.json'),str(dataset),file_sha256(dataset/'manifest.json'),'cpu')
            self.assertTrue(result['complete'],result)
            self.assertTrue(result['audit']['complete_optional'])
            self.assertEqual(sum(c['completed'] for c in result['audit']['conditions'].values()),72)
            self.assertEqual(len(list((root/'output/cpu-oracle-prefix/audit').glob('*/memory_traces/episodes/*.gz'))),72)
            self.assertEqual(before,{p.name:file_sha256(p) for p in parent.iterdir() if p.is_file()})
