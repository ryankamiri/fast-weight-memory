from contextlib import chdir
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import types
import unittest
from unittest.mock import MagicMock, patch

import torch

from evaluation.storage import atomic_json, file_sha256
import scripts.modal_ruler_limited_inventory as worker
from scripts.ruler_benchmark_training_data import freeze, COUNTS
from scripts.external_retrieval_panel_data import MODEL_REVISION, RULER_REVISION
from training.config import load_config
from test_acquisition32 import fixture


def inventory_dataset(root, tokenizer, parent, words=False, native=False):
    cohorts = {}
    for si, (split, count) in enumerate(COUNTS.items()):
        cohorts[split] = [
            {'index': i, 'input': f'One of the special magic numbers for key{si*1000+i} is: {1000000 + si * 1000 + i}.\n'+(' x '*80)+f'What number for key{si*1000+i}?' ,
             'answer_prefix': ' The number is', 'outputs': [str(1000000 + si * 1000 + i)]}
            for i in range(count)]
    path = root / 'native'
    freeze(tokenizer, cohorts, path, {'ruler_revision': RULER_REVISION, 'tokenizer_revision': MODEL_REVISION})
    manifest=json.loads((path/'manifest.json').read_text())
    inventory=['amber','bright-anchor','coral','delicate-diamond','echo','forest','green-garden','harbor'] if words else [str(2000000+i) for i in range(8)]
    original={split:[json.loads(l) for l in (path/f'{split}.jsonl').read_text().splitlines()] for split in ['train','val']}
    import copy
    if words:
        for split, items in original.items():
            for i,row in enumerate(items):
                value='novel-'+chr(97+i%26)*(1+i//26)+('-garden' if split=='val' else '-forest')
                row['input']=row['input'].replace(row['answer'],value);row['prompt']=row['prompt'].replace(row['answer'],value)
                row['answer']=value;row['outputs']=[value];row['metadata']['bindings'][row['metadata']['query_key']]=value
                ids=tokenizer.encode(row['prompt'],add_special_tokens=False);ans=tokenizer.encode(' '+value,add_special_tokens=False)+[tokenizer.eos_token_id]
                row.update(prompt_input_ids=ids,input_ids=ids+ans,labels=[-100]*len(ids)+ans)
    transformed={}
    for split, rows in original.items():
        transformed[split]=[]
        for i, old in enumerate(rows):
            row=copy.deepcopy(old); value=old['answer'] if native else inventory[i%8]; key=row['metadata']['query_key']
            row['input']=row['input'].replace(row['answer'],value);row['prompt']=row['prompt'].replace(row['answer'],value)
            row['answer']=value;row['outputs']=[value];row['metadata']['bindings'][key]=value
            ids=tokenizer.encode(row['prompt'],add_special_tokens=False); ans=tokenizer.encode(' '+value,add_special_tokens=False)+[tokenizer.eos_token_id]
            row.update(prompt_input_ids=ids,input_ids=ids+ans,labels=[-100]*len(ids)+ans)
            transformed[split].append(row)
        f=path/f'{split}.jsonl';f.write_text(''.join(json.dumps(r)+'\n' for r in transformed[split]))
        manifest['files'][split]={'sha256':file_sha256(f),'rows':len(rows)}
    cohorts={'train8':transformed['train'][:8],'known32':transformed['val'][:32],'novel32':original['val'][:32]}
    atomic_json(path/'cohorts.json',cohorts)
    state=torch.load(parent/'trainer_state.pt',weights_only=False)
    manifest.update(design_version='ruler-native-limited-inventory-v1',inventory=inventory,cohorts_sha256=file_sha256(path/'cohorts.json'),parent_metadata_sha256=file_sha256(parent/'training_metadata.json'),parent_manifest_sha256=state['data']['identity']['manifest_sha256'])
    if words:
        manifest['design_version']='ruler-benchmark-native-words-v1' if native else 'ruler-native-limited-word-inventory-v1'
        manifest.pop('parent_manifest_sha256')
        assert len({len(r['input_ids'])-len(r['prompt_input_ids']) for r in transformed['train']}) > 1
    atomic_json(path/'manifest.json',manifest)
    return path


class InventoryWorkerTests(unittest.TestCase):
    def test_actual128_updates_and168_traced_generations(self):
        self.run_worker()

    def run_worker(self, words=False, native=False, control_audit=False):
        if native:
            import scripts.modal_ruler_benchmark_training as active_worker
        else:
            active_worker=worker
        torch.set_num_threads(1)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            parent, _, _, tokenizer = fixture(root)
            metadata=json.loads((parent/'training_metadata.json').read_text())
            metadata['progress']['step']=256
            state=torch.load(parent/'trainer_state.pt',weights_only=False)
            state['progress']['step']=256
            state['data']['identity']['manifest_sha256']=file_sha256(Path(metadata['training_config']['data']['manifest_path']))
            torch.save(state,parent/'trainer_state.pt')
            metadata['files']['trainer_state.pt']=file_sha256(parent/'trainer_state.pt')
            atomic_json(parent/'training_metadata.json',metadata)
            import shutil
            control=root/'native-control';shutil.copytree(parent,control)
            control_metadata=json.loads((control/'training_metadata.json').read_text());control_metadata['progress']['step']=128
            atomic_json(control/'training_metadata.json',control_metadata)
            dataset = inventory_dataset(root, tokenizer, parent, words, native)
            # A poisoned sealed file must not be opened, validated, or copied by this worker.
            (dataset/'test.jsonl').write_text('SEALED: not valid JSON')
            (dataset/'test.official.jsonl').write_text('SEALED: not valid JSON')
            def cpu_train(recipe, name, output, deadline, attempt, initial_checkpoint=None, probe_policy='recipe'):
                cfg = load_config(recipe)
                self.assertEqual((cfg.data.seq_len, cfg.data.batch_size), (1024,4))
                state = torch.load(initial_checkpoint/'trainer_state.pt', weights_only=False)
                if cfg.training.max_steps == 128:
                    self.assertEqual(state['optimizer']['state'], {})
                    self.assertEqual(state['progress']['step'], 0)
                else:
                    self.assertEqual(state['progress']['step'], 128)
                    self.assertEqual((state['data']['epoch'], state['data']['cursor']), (0,512))
                    self.assertTrue(state['optimizer']['state'])
                    self.assertTrue(all(int(v['step']) == 128 for v in state['optimizer']['state'].values()))
                from training.resume import TrainingState
                original_restore = TrainingState.restore
                def verify_restore(restored, source, config, model, progress, checkpoints):
                    original_restore(restored, source, config, model, progress, checkpoints)
                    self.assertEqual(restored.scheduler.state_dict(), state['scheduler'])
                    self.assertEqual(restored.loader.dataset.state_dict(), state['data'])
                    self.assertTrue(torch.equal(restored.loader.generator.get_state(), state['loader_rng']))
                    self.assertTrue(torch.equal(torch.get_rng_state(), state['rng']['torch']))
                    actual = restored.optimizer.state_dict()
                    self.assertEqual(actual['param_groups'], state['optimizer']['param_groups'])
                    for index, values in state['optimizer']['state'].items():
                        for key, value in values.items():
                            if torch.is_tensor(value):
                                self.assertTrue(torch.equal(actual['state'][index][key], value))
                            else:
                                self.assertEqual(actual['state'][index][key], value)
                import training.train as cli
                cuda = types.SimpleNamespace(is_available=lambda:True, set_device=lambda device:None, is_bf16_supported=lambda:True, get_device_name=lambda device:'CPU test boundary')
                class CpuTorch:
                    def __getattr__(self, key):
                        if key == 'cuda': return cuda
                        if key == 'device': return lambda *args, **kwargs: torch.device('cpu')
                        return getattr(torch, key)
                fake_run = MagicMock(); fake_run.id = name
                with patch.object(TrainingState, 'restore', verify_restore), patch.object(sys, 'argv', ['training.train','--config',str(recipe),'--resume',str(initial_checkpoint),'--probe-policy',probe_policy,'--checkpoint-retention','rolling','--recovery-every-steps','50','--recovery-every-seconds','300']), patch.object(cli,'torch',CpuTorch()), patch.object(cli.wandb,'init',return_value=MagicMock(__enter__=lambda _:fake_run,__exit__=lambda *args:False)), patch.object(cli.AutoTokenizer,'from_pretrained',return_value=tokenizer), patch.dict('os.environ',{'CHECKPOINT_RUN_ID':name}):
                    cli.main()
                return {'returncode':0}
            request = {'name':'cpu-native','dataset_sha256':'a'*64,'source_sha256':'b'*64,'suite':'varied-answer-eos','hours':2,'attempts':1}
            with chdir(root), patch.object(active_worker,'prepare_workspace'), patch.object(active_worker,'initial_checkpoint_source',side_effect=[parent] if words else [parent,control]), patch.object(active_worker,'artifacts',MagicMock()), patch.object(active_worker,'cache',MagicMock()), patch.object(active_worker,'executions',MagicMock()), patch.object(active_worker.modal,'current_function_call_id',return_value='cpu'), patch.object(active_worker,'train_until_deadline',side_effect=cpu_train), patch('scripts.modal_ruler_numeric.artifacts',MagicMock()):
                args=(request,str(parent),file_sha256(parent/'training_metadata.json'),str(dataset),file_sha256(dataset/'manifest.json'))
                result = active_worker.learn.local(*args,device='cpu') if words else active_worker.learn.local(*args,str(control),file_sha256(control/'training_metadata.json'),device='cpu')
            if control_audit:
                import shutil
                immutable=root/'checkpoints/cpu-native/step-128-immutable'
                shutil.copytree(root/'checkpoints/cpu-native/final',immutable)
                limited_root=root/'limited';limited_root.mkdir()
                limited=inventory_dataset(limited_root,tokenizer,parent,words=True)
                audit_request=dict(request,name='cpu-matched-word-control',hours=.25)
                before={p.name:file_sha256(p) for p in immutable.iterdir() if p.is_file()}
                with chdir(root),patch.object(worker,'prepare_workspace'),patch.object(worker,'initial_checkpoint_source',return_value=immutable),patch.object(worker,'artifacts',MagicMock()),patch.object(worker,'cache',MagicMock()),patch.object(worker,'executions',MagicMock()),patch.object(worker.modal,'current_function_call_id',return_value='cpu'),patch('scripts.modal_ruler_numeric.artifacts',MagicMock()):
                    audited=worker.audit_control.local(audit_request,str(immutable),file_sha256(immutable/'training_metadata.json'),str(limited),file_sha256(limited/'manifest.json'),device='cpu')
                    self.assertTrue(audited['complete'],audited)
                    self.assertEqual(sum(c['completed']for c in audited['audit']['conditions'].values()),64)
                    self.assertEqual(len(list((root/'output/cpu-matched-word-control/audit-step128').glob('*/*/memory_traces/episodes/*.gz'))),64)
                    self.assertEqual(before,{p.name:file_sha256(p) for p in immutable.iterdir() if p.is_file()})
                    with self.assertRaisesRegex(ValueError,'immutable'):
                        worker.word_control_provenance(root/'checkpoints/cpu-native/final',json.loads((immutable/'training_metadata.json').read_text()),json.loads((limited/'manifest.json').read_text()))
                    wrong=json.loads((limited/'manifest.json').read_text());wrong['parent_metadata_sha256']='0'*64
                    with self.assertRaisesRegex(ValueError,'same exact parent'):
                        worker.word_control_provenance(immutable,json.loads((immutable/'training_metadata.json').read_text()),wrong)
            self.assertTrue(result['complete'], result)
            self.assertEqual(result['progress']['step'],128)
            output = root/'output/cpu-native'
            self.assertEqual({p.name for p in (output/'dataset').iterdir()}, ({'manifest.json','train.jsonl','val.jsonl'} if native else {'manifest.json','train.jsonl','val.jsonl','cohorts.json'}))
            self.assertFalse((output/'initial').exists())
            slots = root/'checkpoints/cpu-native'
            self.assertEqual({p.name for p in slots.iterdir() if (p/'model.safetensors').exists()}, ({'current','best','final','step-128-immutable'} if control_audit else {'current','best','final'}))
            self.assertNotEqual(file_sha256(slots/'final/model.safetensors'), file_sha256(parent/'model.safetensors'))
            self.assertEqual(sum(c['completed'] for c in result['audit']['conditions'].values()),136 if native else 104)
            self.assertEqual(len(list((output/'audit-step128').glob('*/*/token_traces/*.json'))),136 if native else 104)
            self.assertEqual(len(list((output/'audit-step128').glob('*/*/memory_traces/episodes/*.gz'))),136 if native else 104)
            if native:
                self.assertTrue(result['reads_off_audit']['complete'])
                self.assertEqual(sum(c['completed']for c in result['reads_off_audit']['conditions'].values()),32)
                self.assertEqual(len(list((output/'reads-off-step128').glob('*/*/memory_traces/episodes/*.gz'))),32)
            elif words:
                self.assertFalse(result['control_audit']['planned'])
            else:
                self.assertEqual(sum(c['completed'] for c in result['control_audit']['conditions'].values()),64)
                self.assertEqual(len(list((output/'control-native-step128').glob('*/*/memory_traces/episodes/*.gz'))),64)
