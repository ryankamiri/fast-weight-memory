from contextlib import chdir
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch
import torch
from architectures.taal.qwen.configuration import TaalQwen3Config
from architectures.ttcd.qwen.causal_lm import TTCDQwen3ForCausalLM
from data.dataloader import create_dataloader
from evaluation.storage import atomic_json,file_sha256
from scripts.babilong_adaptation_dataset import build
import scripts.modal_babilong_adaptation as worker
from scripts.retrieval_parallel_audit import baseline_config
from training.checkpoint_storage import copy_checkpoint
from training.checkpoints import ModelCheckpoints
from training.config import load_config
from training.engine import Progress,build_scheduler,train
from training.optimization import build_optimizer
from training.resume import TrainingState
from training.train import configure_trainable_parameters,load_initial_checkpoint
from test_acquisition32 import fixture
from test_chunk8_lr_resume import assert_tree_equal

class BabilongWorkerTests(unittest.TestCase):
 def test_actual_training_and120_traced_generations(self):
  self.run_worker()

 def run_worker(self, worker=worker, parent_step=1408, target_step=1472, short=False, counterbalanced=False, ruler=False, digit_width=7, answer_style=False, history_mode=None, mixed_families=False, initialization=None, acquisition="original"):
  torch.set_num_threads(1)
  with TemporaryDirectory() as directory:
   root=Path(directory);parent,_,_,tokenizer=fixture(root)
   state=torch.load(parent/'trainer_state.pt',weights_only=False);state['progress']['step']=parent_step
   torch.save(state,parent/'trainer_state.pt')
   metadata=json.loads((parent/'training_metadata.json').read_text());metadata['progress']=state['progress'];metadata['files']['trainer_state.pt']=file_sha256(parent/'trainer_state.pt');atomic_json(parent/'training_metadata.json',metadata)
   raw=[{'input':f'Entry {i}. Mary went to the garden. '+('Flowers grow. '*(120+i%4 if short else i%4))+'Mary went to the kitchen.','question':'Where is Mary?','target':' kitchen'} for i in range(100)]
   if short and acquisition not in ('near', 'near-seven'):
    from tokenizers.trainers import BpeTrainer
    from evaluation.shared.benchmarks import BabilongBenchmark
    benchmark=BabilongBenchmark('qa1')
    texts=[benchmark.prompts.get_formatted_input(r['input'],r['question'],**benchmark.prompts.DEFAULT_PROMPTS['qa1'])+'\nAnswer:' for r in raw]
    if counterbalanced:
     texts += ['Mary John Sandra Daniel Julie Bill bathroom bedroom garden hallway kitchen office went journeyed travelled moved Where is?'] * 100
    tokenizer.backend_tokenizer.train_from_iterator(texts, BpeTrainer(vocab_size=len(tokenizer), special_tokens=['<eos>']))
    from transformers import PreTrainedTokenizerFast
    tokenizer=PreTrainedTokenizerFast(tokenizer_object=tokenizer.backend_tokenizer,eos_token='<eos>',pad_token='<eos>')
    tokenizer.save_pretrained(parent)
    metadata=json.loads((parent/'training_metadata.json').read_text())
    for file in parent.iterdir():
     if file.name!='training_metadata.json':metadata['files'][file.name]=file_sha256(file)
    atomic_json(parent/'training_metadata.json',metadata)
   source=root/'raw.json';source.write_text(json.dumps(raw));dataset=root/'dataset'
   if not ruler:
    build(tokenizer,source,dataset)
   if short and not ruler:
    from scripts.babilong_short_curriculum_data import build as build_short
    short_dataset=root/'short-dataset';build_short(tokenizer,dataset,short_dataset);dataset=short_dataset
   if counterbalanced:
    from scripts.babilong_counterbalanced_data import build as build_counterbalanced
    old_cohorts=json.loads((dataset/'cohorts.json').read_text())
    pools={split:[('Flowers grow in bright sunlight. '*40)+f' Text {split} {i}.' for i in range(2)]for split in ['train','val','test']}
    if history_mode:
     pools={split:[f'Text {split} {i}. '+text for i,text in enumerate(texts)] for split,texts in pools.items()}
    generated=root/'counterbalanced';manifest=build_counterbalanced(tokenizer,pools,generated,counts={'train':72,'val':32,'test':8})
    val=[json.loads(line)for line in (generated/'val.jsonl').read_text().splitlines()]
    atomic_json(generated/'cohorts.json',{'counterbalanced_dev':val,**{k:old_cohorts[k]for k in ['dev','fresh']}})
    manifest['files']['cohorts']={'sha256':file_sha256(generated/'cohorts.json')};atomic_json(generated/'manifest.json',manifest)
    dataset=generated
   if ruler:
    from scripts.ruler_numeric_data import build as build_numeric
    generated=root/'numeric'
    keys=['entity'+chr(97+i) for i in range(24)]
    official=[{'index':str(i),'input':'Number '+str(9000000+i)+'. What number?', 'outputs':[str(9000000+i)]}for i in range(16)]
    template = 'Read the numbers.\n{context}\nWhat number for {query}?' if acquisition in ('near', 'near-seven') else 'Read the numbers. {context} What number for {query}?'
    noise = 'The grass is green. The sky is blue. The sun is yellow.' if acquisition in ('near', 'near-seven') else 'Flowers grow in bright sunlight. The sky is blue. The sun is yellow. '
    build_numeric(tokenizer,template,' The number is',noise,keys,official,generated,digit_width=digit_width)
    dataset=generated
   if answer_style:
    from scripts.ruler_answer_style_data import build as build_style
    styled=root/'answer-style';build_style(tokenizer,dataset,styled)
    for split in ['train','val']:
     old=[json.loads(s)for s in (dataset/f'{split}.jsonl').read_text().splitlines()]
     new=[json.loads(s)for s in (styled/f'{split}.jsonl').read_text().splitlines()]
     for a,b in zip(old,new):
      for key in ['prompt','prompt_input_ids','answer','outputs','example_id','group_id']:
       self.assertEqual(a[key],b[key])
      self.assertEqual(b['labels'][:len(b['prompt_input_ids'])],[-100]*len(b['prompt_input_ids']))
    dataset=styled
   if history_mode:
    from scripts.babilong_history_curriculum_data import build as build_single_event
    reduced=root/'single-event';build_single_event(tokenizer,dataset,reduced,history_mode,'mixed' if mixed_families else 'family')
    for split in ['train','val']:
     old=[json.loads(s) for s in (dataset/f'{split}.jsonl').read_text().splitlines()]
     new=[json.loads(s) for s in (reduced/f'{split}.jsonl').read_text().splitlines()]
     if mixed_families and split == 'train':
      self.assertEqual(old[:8], [next(a for a in old if a['example_id']==b['example_id']) for b in new[:8]])
      self.assertEqual({a['example_id'] for a in old}, {b['example_id'] for b in new})
      old=sorted(old,key=lambda r:r['example_id']);new=sorted(new,key=lambda r:r['example_id'])
     for a,b in zip(old,new):
      self.assertEqual((a['answer'],a['question'],a['example_id']),(b['answer'],b['question'],b['example_id']))
      self.assertEqual(b['metadata']['all_motion_sentences'],{'single-event':1,'queried-history':2,'final-locations':3,'two-person':2}[history_mode])
      self.assertTrue(b['metadata']['beyond_kv128'])
    if history_mode == 'two-person':
     three=root/'three-person';build_single_event(tokenizer,dataset,three,'final-locations')
     cohorts=json.loads((reduced/'cohorts.json').read_text())
     cohorts['three_person_transfer']=json.loads((three/'cohorts.json').read_text())['counterbalanced_dev']
     atomic_json(reduced/'cohorts.json',cohorts)
     m=json.loads((reduced/'manifest.json').read_text())
     m['files']['cohorts']['sha256']=file_sha256(reduced/'cohorts.json');atomic_json(reduced/'manifest.json',m)
    dataset=reduced
   if acquisition in ('near', 'near-seven'):
    from scripts.ruler_near_acquisition_data import build as build_near
    near = root/'near-dataset';build_near(tokenizer,dataset,near,digit_width);dataset=near
   if initialization:
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from safetensors.torch import load_file
    original=TaalQwen3Config.from_pretrained(parent).to_dict()
    bare=Qwen3ForCausalLM(Qwen3Config.from_dict(original))
    host={k:v for k,v in load_file(parent/'model.safetensors').items() if '.taal.' not in k}
    if 'lm_head.weight' not in host and bare.config.tie_word_embeddings:
     host['lm_head.weight']=host['model.embed_tokens.weight']
    bare.load_state_dict(host,strict=True)
    base=root/'bare-qwen';bare.save_pretrained(base);tokenizer.save_pretrained(base)
    metadata=json.loads((parent/'training_metadata.json').read_text())
    metadata['training_config']['model'].update(model_id=str(base),revision='local-fixture')
    atomic_json(parent/'training_metadata.json',metadata)
    del bare
   def cpu_train(recipe,name,output,deadline,attempt,initial_checkpoint=None,probe_policy='recipe'):

    cfg=load_config(recipe);self.assertEqual(cfg.training.max_steps,target_step);self.assertEqual(cfg.data.seq_len,512 if short else 1024)
    if counterbalanced or ruler:
     loader=create_dataloader(cfg.data,cfg.data.train,cfg.loss,True,cfg.training.seed)
     rows=list(iter(loader.dataset))
     self.assertFalse(loader.dataset.shuffle)
     if mixed_families:
      self.assertGreater(sum(len({r['metadata']['family_id'] for r in rows[i:i+4]})>1 for i in range(8,len(rows),4)),12)
     for offset in range(0,8 if mixed_families else len(rows),4):
      family=rows[offset:offset+4]
      self.assertEqual(len({r['metadata']['family_id']for r in family}),1)
      if counterbalanced:
       self.assertEqual({(r['metadata']['assignment'],r['metadata']['query_index'])for r in family},{(0,0),(0,1),(1,0),(1,1)})
      else:
       self.assertEqual({r['metadata']['assignment']for r in family},{0,1,2,3})
    branched=torch.load(initial_checkpoint/'trainer_state.pt',weights_only=False)
    if initialization:
     self.assertEqual(branched['optimizer']['state'],{})
     self.assertEqual(branched['progress']['step'],0)
    else:
     for key in ['optimizer','scheduler','rng']:assert_tree_equal(self,state[key],branched[key])
    self.assertEqual(branched['data']['cursor'],0)
    import sys
    import types
    import training.train as cli
    cuda=types.SimpleNamespace(is_available=lambda:True,set_device=lambda device:None,is_bf16_supported=lambda:True,get_device_name=lambda device:'CPU test boundary')
    class CpuTorch:
     def __getattr__(self,key):
      if key=='cuda':return cuda
      if key=='device':return lambda *args,**kwargs:torch.device('cpu')
      return getattr(torch,key)
    original_validator=cli.RetrievalValidation
    validations=[]
    def validate_startup(*args):
     actual=original_validator(*args);validations.append(actual);return actual
    fake_run=MagicMock();fake_run.id=name
    with patch.object(sys,'argv',['training.train','--config',str(recipe),'--resume',str(initial_checkpoint),'--probe-policy',probe_policy,'--checkpoint-retention','rolling']),patch.object(cli,'torch',CpuTorch()),patch.object(cli.wandb,'init',return_value=MagicMock(__enter__=lambda _:fake_run,__exit__=lambda *args:False)),patch.object(cli.AutoTokenizer,'from_pretrained',return_value=tokenizer),patch.object(cli,'RetrievalValidation',side_effect=validate_startup),patch.dict('os.environ',{'CHECKPOINT_RUN_ID':name}):
     cli.main()
    self.assertEqual(len(validations),1)
    return {'returncode':0}
   def baseline(name,device,output,row,precision):
    config=baseline_config(TaalQwen3Config.from_pretrained(parent),4096 if name=='u_full' else 128)
    return TTCDQwen3ForCausalLM(config).eval(),tokenizer,{'checkpoint':'tiny','tokenizer':'tiny','precision':'fp32'}
   request={'name':'cpu-babi','dataset_sha256':'a'*64,'source_sha256':'b'*64,'suite':'varied-answer-eos','hours':1.25 if acquisition=='near-seven' else 1 if acquisition=='near' else 1.5 if initialization else 1 if counterbalanced or ruler else (1.5 if short else 1.25),'attempts':1}
   with chdir(root),patch.object(worker,'prepare_workspace'),patch.object(worker,'initial_checkpoint_source',return_value=parent),patch.object(worker,'artifacts',MagicMock()),patch.object(worker,'cache',MagicMock()),patch.object(worker,'executions',MagicMock()),patch.object(worker.modal,'current_function_call_id',return_value='cpu'),patch.object(worker,'train_until_deadline',side_effect=cpu_train),patch('scripts.modal_babilong_adaptation.artifacts',MagicMock()),patch('scripts.modal_babilong_adaptation.load_baseline',side_effect=baseline),patch.object(worker,'copy_checkpoint',side_effect=lambda a,b,**kw:copy_checkpoint(a,b)),patch('scripts.modal_ruler_numeric.artifacts',MagicMock()):
    result=worker.learn.local(request,str(parent),file_sha256(parent/'training_metadata.json'),str(dataset),file_sha256(dataset/'manifest.json'),**({'initialization':initialization,'device':'cpu','acquisition':acquisition} if initialization else {'device':'cpu',**({'parent_step':parent_step}if counterbalanced or ruler else {})}))
   if short:
    self.assertEqual(sum(x['records'] for x in result['audit']['likelihood'].values()),16 if counterbalanced or ruler else 24)
   self.assertTrue(result['complete'],result);self.assertEqual(result['progress']['step'],target_step)
   expected_generations=120 if acquisition=='near-seven' else 136 if acquisition=='near' else 104 if initialization else 168 if history_mode=='two-person' else 136 if history_mode in ('queried-history','final-locations') else (72 if short else 120)
   self.assertEqual(sum(x['completed'] for x in result['audit']['conditions'].values()),expected_generations)
   output=root/f'output/cpu-babi/audit-step{target_step}'
   self.assertEqual(len(list(output.glob('*/*/token_traces/*.json'))),expected_generations)
   self.assertEqual(len(list(output.glob('*/*/memory_traces/episodes/*.gz'))),120 if acquisition=='near-seven' else 136 if acquisition=='near' else 104 if initialization or history_mode=='two-person' else 72 if short else 56)
