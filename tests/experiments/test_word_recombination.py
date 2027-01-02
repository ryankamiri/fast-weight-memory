from contextlib import chdir
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock,patch
import torch
from scripts import modal_word_recombination as worker
from scripts.word_counterbalanced_dataset import normalized_filler,render_cell
from evaluation.storage import atomic_json,file_sha256
from training.train import load_initial_checkpoint
from test_chunk8_lr_resume import make_parent
import test_varied_early_audit

class RecombinationTests(unittest.TestCase):
    def test_real_entrypoint64generations_likelihood_and_traces(self):
        torch.set_num_threads(1)
        test_varied_early_audit.EarlyAuditTests.setUpClass()
        tokenizer=test_varied_early_audit.EarlyAuditTests.tokenizer
        words=['alpha','bravo','cedar','delta','eagle','flame','green','heart']
        replacements={f'{w} {w}':f'{w} {words[(i+1)%8]}' for i,w in enumerate(words)}
        rows=[]
        for k in range(4):
            key=f'KEY{k}';filler=normalized_filler(tokenizer,'The road continued. '*100,key,next(iter(replacements)))
            for v,value in enumerate(replacements):
                row=render_cell(tokenizer,key,value,filler,f'known{k}',f'assignment{v}','train','fixture')
                row['metadata'].update(key_index=k,filler_index=k)
                rows.append(row)
        cohorts=worker.build_recombination(tokenizer,rows,set(replacements),replacements)
        self.assertEqual({name:len(rs) for name,rs in cohorts.items()}, {'familiar_controls':32,'recombined_values':32})
        with self.assertRaises(ValueError):
            worker.build_recombination(tokenizer,rows,set(replacements)|{next(iter(replacements.values()))},replacements)
        with TemporaryDirectory() as directory:
            root=Path(directory);cfg,parent=make_parent(root,1152,len(tokenizer),tokenizer.eos_token_id)
            model=load_initial_checkpoint(cfg,parent)
            with torch.no_grad():model.lm_head.weight.zero_()
            model.save_pretrained(parent);tokenizer.save_pretrained(parent)
            metadata=json.loads((parent/'training_metadata.json').read_text())
            metadata['files'].update({p.name:file_sha256(p) for p in parent.iterdir() if p.name!='training_metadata.json'})
            atomic_json(parent/'training_metadata.json',metadata)
            immutable=parent.parent/'step1152';parent.rename(immutable)
            dataset=root/'dataset';dataset.mkdir();atomic_json(dataset/'cohorts.json',cohorts)
            atomic_json(dataset/'manifest.json',{'design_version':'word-recombination-v1','checkpoint_metadata_sha256':file_sha256(immutable/'training_metadata.json'),'files':{'cohorts.json':file_sha256(dataset/'cohorts.json')}})
            request={'name':'cpu-recombination-eval','dataset_sha256':'a'*64,'source_sha256':'b'*64,'suite':'varied-answer-eos','hours':.25,'attempts':1}
            with chdir(root),patch.object(worker,'prepare_workspace'),patch.object(worker,'artifacts',MagicMock()),patch.object(worker,'executions',MagicMock()),patch.object(worker.modal,'current_function_call_id',return_value='cpu'):
                result=worker.evaluate.local(request,str(immutable.relative_to(root)),file_sha256(immutable/'training_metadata.json'),str(dataset),file_sha256(dataset/'manifest.json'),'cpu')
            self.assertTrue(result['complete'])
            output=root/'output/cpu-recombination-eval/audit'
            self.assertEqual(len(list(output.glob('*/memory_traces/episodes/*.gz'))),64)
            for name in cohorts:
                self.assertEqual(result['cohorts'][name]['likelihood']['questions'],32)
