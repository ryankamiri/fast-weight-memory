import json
from pathlib import Path
from contextlib import chdir
from unittest.mock import patch
import torch
import yaml
from transformers import AutoTokenizer
from scripts.two_fact_acquisition_data import validate_families
import scripts.modal_two_fact_acquisition as worker
from data.retrieval import load_retrieval_splits
from data.dataloader import create_dataloader
from training.config import load_config
from training.checkpoint_storage import checkpoint_metadata, resume_checkpoint
from evaluation.storage import atomic_json, file_sha256
from test_acquisition32 import fixture
from tests.experiments.cpu_workers import run_training_cli_on_cpu

DATA=Path(__file__).resolve().parents[2]/'experiment_results/taal/75_b16_two_fact_acquisition_2026-12-10/dataset'
META=Path(__file__).resolve().parents[2]/'experiment_results/taal/74_b16_matched_lora_2026-12-07/parent-metadata.json'


def test_real_tokenizer_eviction_counterbalance_and_family_batching(tmp_path):
    t=AutoTokenizer.from_pretrained(DATA/'tokenizer',local_files_only=True)
    settings=worker.settings_for(json.loads(META.read_text()),Path('protected-parent'),DATA,'local-data-test')
    recipe=tmp_path/'recipe.yaml';recipe.write_text(yaml.safe_dump(settings))
    config=load_config(recipe)
    rows,_=load_retrieval_splits(config.data)
    for split in rows:validate_families(rows[split],t)
    loader=create_dataloader(config.data,config.data.train,config.loss,True,42)
    assert not loader.dataset.shuffle
    batches=list(loader)
    assert len(batches)==8
    assert config.training.gradient_accumulation_steps==2
    assert config.optimizer.lr==config.scheduler.final_lr==1e-4
    assert config.model.lora_rank==0
    for i in range(0,8,2):
        actual=torch.cat([batches[i]['input_ids'],batches[i+1]['input_ids']])
        assert actual.tolist()==[r['input_ids'] for r in rows['train'][i*4:i*4+8]]


def test_strict_scoring_rejects_candidate_listing():
    rows=[{'example_id':'a','group_id':'g','answer':'bronze'}, {'example_id':'b','group_id':'g','answer':'star'}]
    result=worker.strict_scores([{'example_id':'a','hypothesis':'bronze star'}, {'example_id':'b','hypothesis':'star'}],rows)
    assert result['correct']==1 and result['complete_families']==0


def test_real_tiny_training_fresh_optimizer_accumulation_resume_and_probes(tmp_path):
    torch.set_num_threads(1)
    parent,data,_,tokenizer=fixture(tmp_path)
    parent_hash=file_sha256(parent/'model.safetensors')
    manifest=json.loads((data/'manifest.json').read_text())
    manifest['tokenizer_backend']=json.loads(tokenizer.backend_tokenizer.to_str())
    manifest['special_tokens']=tokenizer.special_tokens_map
    for split in ('train','val'):
        rows=[json.loads(line) for line in (data/f'{split}.jsonl').read_text().splitlines()][:32]
        for i,r in enumerate(rows):
            r['group_id']=r['metadata']['family_id']=f'{split}-family-{i//8}'
        path=data/f'{split}.jsonl';path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        manifest['files'][split]={'rows':32,'sha256':file_sha256(path)}
    atomic_json(data/'manifest.json',manifest)
    output=tmp_path/'result';output.mkdir()
    settings=worker.settings_for(checkpoint_metadata(parent),parent,data,'two-fact-cpu')
    settings['training'].update(max_steps=4,eval_every_steps=2)
    settings['checkpoints']['save_steps']=[2,4]
    recipe=output/'recipe.yaml';recipe.write_text(yaml.safe_dump(settings))
    with chdir(tmp_path), patch.object(worker.AutoTokenizer,'from_pretrained',return_value=tokenizer):
        initial,receipt=worker.initialize(recipe,'two-fact-cpu',output,tokenizer,'cpu')
        assert receipt['fresh_optimizer']
        state=torch.load(initial/'trainer_state.pt',weights_only=False)
        assert state['data']['cursor']==0
        run_training_cli_on_cpu(tokenizer,recipe,'two-fact-cpu',output,1e20,0,initial,stop_after_step=2)
        saved=resume_checkpoint(Path('checkpoints/two-fact-cpu'))
        assert checkpoint_metadata(saved)['progress']['examples_seen']==16
        run_training_cli_on_cpu(tokenizer,recipe,'two-fact-cpu',output,1e20,1,initial)
        saved=resume_checkpoint(Path('checkpoints/two-fact-cpu'))
        assert checkpoint_metadata(saved)['progress']['step']==4
        assert checkpoint_metadata(saved)['progress']['examples_seen']==32
        assert Path('checkpoints/two-fact-cpu/probes/step-4/train/predictions.jsonl').exists()
        assert file_sha256(parent/'model.safetensors')==parent_hash
        cohorts={s:[json.loads(line) for line in (data/f'{s}.jsonl').read_text().splitlines()] for s in ('train','val')}
        with patch.object(worker.artifacts,'commit'):
            result=worker.audit(saved,cohorts,output/'audit',1e20,'cpu-test',device='cpu')
        assert result['complete']
        assert result['conditions']['train']['completed']==32
        assert result['likelihood']['val']['rows']==32


def test_deadline_terminates_training_without_extension(tmp_path):
    from unittest.mock import MagicMock
    process=MagicMock()
    process.poll.side_effect=[None,0]
    process.returncode=0
    with patch.object(worker.subprocess,'Popen',return_value=process), patch.object(worker,'resume_checkpoint',return_value=None):
        result=worker.train_segment(tmp_path/'recipe.yaml','bounded-test',tmp_path,0,0,tmp_path/'initial')
    assert result['time_limited']
    process.send_signal.assert_called_once_with(worker.signal.SIGTERM)
    process.wait.assert_called_once_with(timeout=30)
