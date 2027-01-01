"""Real CPU worker, bare-baseline signatures, and 28-layer unused-gradient guard."""
from contextlib import chdir
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import torch

from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from architectures.ttcd.qwen.causal_lm import TTCDQwen3ForCausalLM
from data.dataloader import CausalLMCollator
from evaluation.storage import atomic_json,file_sha256
import scripts.modal_ruler_digit_credit as worker
from scripts.retrieval_parallel_audit import baseline_config
from scripts.ruler_digit_credit import inspect_model
from training.engine import forward_batch
from training.optimization import build_optimizer
from training.train import configure_trainable_parameters
from test_ruler_gradient_distance import fixture


class DigitWorkerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def rows(self, tokenizer, split, count):
        rows=[]
        for i in range(count):
            answer=str(1234567+i)
            fact=f'One of the special magic numbers for amber is: {answer}. '
            filler=' x '*80
            prompt=(filler+fact if split=='val' and i<2 else fact+filler)+'What is the number? The number is'
            ids=tokenizer.encode(prompt,add_special_tokens=False)
            targets=tokenizer.encode(' '+answer,add_special_tokens=False)+[tokenizer.eos_token_id]
            rows.append(dict(example_id=f'{split}-{i}',answer=answer,prompt=prompt,prompt_input_ids=ids,input_ids=ids+targets))
        return rows

    def test_actual_worker_three_models_and_checkpoint_preservation(self):
        model,tokenizer,config,state,_,_=fixture()
        with TemporaryDirectory() as directory:
            root=Path(directory);parent=root/'native-step128';model.save_pretrained(parent);tokenizer.save_pretrained(parent)
            torch.save(state,parent/'trainer_state.pt')
            metadata={'progress':{'step':128,'examples_seen':512},'training_config':config.to_dict(),
                      'files':{p.name:file_sha256(p) for p in parent.iterdir() if p.is_file()}}
            atomic_json(parent/'training_metadata.json',metadata)
            before={p.name:file_sha256(p) for p in parent.iterdir() if p.is_file()}
            dataset=root/'dataset';dataset.mkdir();manifest={'design_version':'ruler-native-limited-inventory-v1','generator_version':'ruler-benchmark-native-v1','inventory':[str(1234567+i) for i in range(8)],'files':{}}
            for split,n in [('train',512),('val',128)]:
                rows=self.rows(tokenizer,split,n)
                for i,row in enumerate(rows):
                    old=row['answer'];row['answer']=str(1234567+i%8);row['prompt']=row['prompt'].replace(old,row['answer'])
                    row['prompt_input_ids']=tokenizer.encode(row['prompt'],add_special_tokens=False)
                    row['input_ids']=row['prompt_input_ids']+tokenizer.encode(' '+row['answer'],add_special_tokens=False)+[tokenizer.eos_token_id]
                path=dataset/(split+'.jsonl');path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
                manifest['files'][split]={'sha256':file_sha256(path)}
            atomic_json(dataset/'manifest.json',manifest)
            called=[]
            def baseline(name,device,output,parity_row=None,precision='bf16'):
                self.assertIsNotNone(parity_row)
                self.assertEqual(precision,'fp32')
                called.append(name)
                cfg=baseline_config(model.config,4096 if name=='u_full' else 128)
                return TTCDQwen3ForCausalLM(cfg).requires_grad_(False).eval(),tokenizer,{}
            request=dict(name='cpu-digit-credit',dataset_sha256='a'*64,source_sha256='b'*64,suite='varied-answer-eos',hours=.25,attempts=1)
            with chdir(root),patch.object(worker,'prepare_workspace'),patch.object(worker,'initial_checkpoint_source',return_value=parent),patch.object(worker,'artifacts',MagicMock()),patch.object(worker,'executions',MagicMock()),patch.object(worker.modal,'current_function_call_id',return_value='cpu'),patch.object(worker,'load_baseline',side_effect=baseline):
                result=worker.inspect.local(request,str(parent),file_sha256(parent/'training_metadata.json'),str(dataset),file_sha256(dataset/'manifest.json'),'cpu')
            self.assertTrue(result['complete'],result)
            self.assertEqual(called,['u_full','u_sw128'])
            self.assertEqual([len(v['examples']) for v in result['conditions'].values()],[10,10,10])
            self.assertEqual(sum('digit_gradient'in r for r in result['conditions']['trained']['examples']),2)
            self.assertEqual(before,{p.name:file_sha256(p) for p in parent.iterdir() if p.is_file()})

    def test_28_layers_all504_trainable_tensors_have_digit_gradients(self):
        _,tokenizer,config,_,rows,_=fixture()
        from dataclasses import asdict
        from architectures.taal.qwen.configuration import TaalQwen3Config
        fields=asdict(config.model);fields.pop('model_id');fields.pop('revision')
        arch=TaalQwen3Config(vocab_size=len(tokenizer),eos_token_id=tokenizer.eos_token_id,hidden_size=8,intermediate_size=12,num_hidden_layers=28,num_attention_heads=2,num_key_value_heads=1,head_dim=4,**fields)
        model=TaalQwen3ForCausalLM(arch);configure_trainable_parameters(model,'taal_only')
        optimizer=build_optimizer(model,config)
        batch=CausalLMCollator()([{'input_ids':r['input_ids'][-16:],'labels':[-100]*13+r['input_ids'][-3:]}for r in rows])
        forward_batch(model,batch,config.loss).loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();optimizer.zero_grad(set_to_none=True)
        state={'optimizer':optimizer.state_dict(),'trainable_parameters':[n for n,p in model.named_parameters()if p.requires_grad]}
        self.assertEqual(len(state['trainable_parameters']),504)
        selected=[]
        for i,r in enumerate(self.rows(tokenizer,'train',2)):
            r['prompt_input_ids']=r['prompt_input_ids'][-32:]
            r['input_ids']=r['prompt_input_ids']+tokenizer.encode(' '+r['answer'],add_special_tokens=False)+[tokenizer.eos_token_id]
            selected.append({'split':'train','visibility':'evicted','row':r})
        report=inspect_model(model,tokenizer,selected,config,state)
        self.assertTrue(report['complete'])
        self.assertTrue(report['model_preserved'] and report['optimizer_preserved'])
