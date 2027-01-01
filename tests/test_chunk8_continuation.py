"""Actual C8 warm-start/training contract and fixed-data continuation setup."""

from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import time
import io
from contextlib import redirect_stdout
import unittest

import torch
import yaml

from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from data.retrieval import load_retrieval_splits
from evaluation.storage import file_sha256
from scripts.cloud_training import CloudRun
from scripts.modal_batching_smoke import measure_update
from scripts.modal_chunk8_continuation import derive_chunk8_initialization, prepare_stage_data, stage_recipe, audit_stage
from training.config import load_config
from training.optimization import build_optimizer
from training.train import load_initial_checkpoint, configure_trainable_parameters
import test_taal_qwen_causal_lm
import test_varied_early_audit


class Chunk8ContinuationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_dataset_has_original256_and_matched48audit(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory)
            manifest = prepare_stage_data('data/varied_retrieval', destination)
            self.assertEqual(manifest['files']['train']['rows'],256)
            self.assertEqual(manifest['files']['val']['rows'],32)
            rows=[json.loads(line) for line in (destination/'train.jsonl').read_text().splitlines()]
            self.assertTrue(all('-pass' not in row['example_id'] for row in rows))
            self.assertEqual(len({row['example_id'] for row in rows}),256)
            cohorts=json.loads((destination/'audit-cohorts.json').read_text())
            self.assertEqual({k:len(v) for k,v in cohorts.items()},{'seen16':16,'val32':32})
            self.assertTrue({r['example_id'] for r in cohorts['seen16']} <= {r['example_id'] for r in rows})
            prepare_stage_data('data/varied_retrieval', destination)
            config=load_config('training/configs/taal/varied_retrieval_input_rmsnorm.yaml')
            config.data.manifest_path=str(destination/'manifest.json')
            config.data.split_files={s:str(destination/f'{s}.jsonl') for s in ('train','val')}
            config.data.seq_len=512
            load_retrieval_splits(config.data)

    def test_derived_initializer_loads_C8_and_actual_B16_update(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);parent=root/'parent';init=root/'init'
            saved=test_taal_qwen_causal_lm.TaalQwen3CausalLMTests().config(
                num_hidden_layers=2,memory_chunk_size=1,memory_pre_rmsnorm=True,
                memory_max_write_grad_norm=1.0,execution_precision='fp32',working_memory_size=128,
                max_persistent_kv_tokens=0)
            model=TaalQwen3ForCausalLM(saved)
            with torch.no_grad():
                for layer in model.model.layers:layer.taal.residual_gate.fill_(.1)
            model.save_pretrained(parent)
            torch.save({},parent/'trainer_state.pt')
            base=load_config('training/configs/taal/varied_retrieval_input_rmsnorm.yaml')
            for name in asdict(base.model):
                if name not in ('model_id','revision'):setattr(base.model,name,getattr(saved,name))
            base.loss.eos_weight=1.0
            metadata={'training_config':base.to_dict(),'files':{p.name:file_sha256(p) for p in parent.iterdir() if p.is_file()},'progress':{'step':64}}
            (parent/'training_metadata.json').write_text(json.dumps(metadata))
            parent_config=(parent/'config.json').read_bytes()
            identity=derive_chunk8_initialization(parent,init)
            self.assertEqual(file_sha256(init/'model.safetensors'),file_sha256(parent/'model.safetensors'))
            self.assertEqual((parent/'config.json').read_bytes(),parent_config)
            self.assertFalse((init/'trainer_state.pt').exists())
            self.assertEqual(derive_chunk8_initialization(parent,init),identity)
            settings=stage_recipe(metadata,init,root/'dataset')
            path=root/'recipe.yaml';path.write_text(yaml.safe_dump(settings));config=load_config(path)
            self.assertEqual(config.training.max_steps,256)
            self.assertEqual(config.training.gradient_accumulation_steps,1)
            self.assertEqual(config.scheduler.final_lr,config.optimizer.lr)
            self.assertEqual(config.scheduler.warmup_steps,0)
            self.assertEqual(config.model.memory_chunk_size,8)
            loaded=load_initial_checkpoint(config)
            self.assertTrue(all(not layer.taal.neural_memory.precompute_controls for layer in loaded.model.layers))
            configure_trainable_parameters(loaded,'taal_only');loaded.train()
            optimizer=build_optimizer(loaded,config)
            self.assertFalse(optimizer.state)
            rows=[{'example_id':str(i),'input_ids':[2]*(15+i%3)+[11,39],
                   'labels':[-100]*(15+i%3)+[11,39]} for i in range(16)]
            result=measure_update(loaded,rows,config,39,optimizer,capture=False)
            self.assertGreater(result['nonzero_gradient_tensors'],0)
            self.assertTrue(torch.isfinite(torch.tensor(result['loss'])))
            with self.assertRaises(ValueError):
                config.training.initialize_from_checkpoint=str(parent)
                load_initial_checkpoint(config)

    def test_request_validates_two_hours(self):
        request=CloudRun(name='chunk8-b16-optimization-pressure-256updates',dataset_sha256='a'*64,
                         source_sha256='b'*64,suite='varied-answer-eos',hours=2,attempts=1)
        self.assertEqual(request.hours,2)

    def test_actual_audit_backend_traces_and_likelihood_on_CPU(self):
        fixture=test_varied_early_audit.EarlyAuditTests()
        fixture.setUpClass()
        tokenizer=fixture.tokenizer
        cohorts={'seen16':fixture.rows('train',1),'val32':fixture.rows('val',1)}
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root=Path(directory);checkpoint=root/'checkpoint'
            config=test_taal_qwen_causal_lm.TaalQwen3CausalLMTests().config(
                vocab_size=len(tokenizer),eos_token_id=tokenizer.eos_token_id,
                memory_chunk_size=8,memory_pre_rmsnorm=True,memory_max_write_grad_norm=1.0,
                execution_precision='fp32',max_persistent_kv_tokens=0,working_memory_size=128)
            model=TaalQwen3ForCausalLM(config).eval()
            model.save_pretrained(checkpoint);tokenizer.save_pretrained(checkpoint)
            (root/'dataset').mkdir();(root/'dataset'/'manifest.json').write_text('{}')
            result=audit_stage(checkpoint,cohorts,root/'step0',time.time()+60,'f'*64,device='cpu')
            self.assertTrue(result['complete'])
            self.assertEqual(len(list((root/'step0').glob('*/memory_traces/episodes/*.json.gz'))),3)
            self.assertEqual(len(list((root/'step0').glob('*/token_traces/*.json'))),3)
            for name,count in [('seen16',2),('val32',1)]:
                self.assertEqual(result['cohorts'][name]['likelihood']['questions'],count)
                self.assertIn('answer_token_nll',result['cohorts'][name]['likelihood'])
                self.assertIn('eos_nll',result['cohorts'][name]['likelihood'])
                self.assertEqual(result['cohorts'][name]['accuracy']['strata']['all']['total'],count)
