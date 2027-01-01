"""Bounded binding visibility diagnostic and matched B16 plus LoRA overfit."""
import gc
import json
from pathlib import Path
import time

import modal
from safetensors import safe_open
import torch
import yaml
from transformers import AutoTokenizer
from architectures.taal.qwen.configuration import TaalQwen3Config
from evaluation.models import load_model as load_eval_model
from evaluation.shared.backends import QwenBackend
from evaluation.shared.benchmarks import ControlledBenchmark
from evaluation.shared.runner import run as evaluate_examples
from evaluation.storage import atomic_json, file_sha256, read_results
from scripts.modal_training import volumes, artifacts
from scripts.modal_selection_loss import image, DATA, pilot_settings, recipe_dict, training_update, save_checkpoint
from scripts.modal_matched_memory import claim, persist_summary
from scripts.modal_batching_pilots import initial_checkpoint_source
from scripts.modal_two_fact_acquisition import audit, strict_scores
from scripts.two_fact_acquisition_data import validate_families
from scripts.modal_b16_matched_lora import parity
from training.checkpoint_storage import checkpoint_metadata
from training.config import load_config
from training.train import load_model, configure_trainable_parameters
from training.optimization import build_optimizer
from utils.seed import seed_everything

app = modal.App('taal-binding-diagnostic-dec11-tracefix', include_source=False)


def lora_settings(metadata, parent, data, name):
    settings = pilot_settings(metadata, parent, data, name)
    settings['model'].update(lora_rank=8, lora_alpha=16.)
    settings['training'].update(max_steps=128, trainable_parameters='taal_lora')
    settings['scheduler']['schedule_steps'] = 128
    settings['checkpoints']['save_steps'] = [2, 64, 128]
    settings['optimizer']['lora_lr_multiplier'] = 1.
    return settings


def cohorts_for(parent, digest):
    data = Path('/pilot-data')
    if file_sha256(data/'manifest.json') != digest:
        raise ValueError('Dataset changed')
    tokenizer = AutoTokenizer.from_pretrained(parent, local_files_only=True)
    manifest = json.loads((data/'manifest.json').read_text())
    if manifest['tokenizer_backend'] != json.loads(tokenizer.backend_tokenizer.to_str()):
        raise ValueError('Tokenizer changed')
    cohorts = {}
    for split in ('train', 'val'):
        path = data/f'{split}.jsonl'
        if file_sha256(path) != manifest['files'][split]['sha256']:
            raise ValueError('Split changed')
        cohorts[split] = [json.loads(s) for s in path.read_text().splitlines()]
        validate_families(cohorts[split], tokenizer)
    if file_sha256(data/'regression.json') != manifest['regression_sha256']:
        raise ValueError('Regression changed')
    cohorts['single-fact-regression'] = json.loads((data/'regression.json').read_text())
    return tokenizer, cohorts


def verify_parent_tensors(model, parent, frozen_only=False):
    state = model.state_dict()
    trainable = {n for n,p in model.named_parameters() if p.requires_grad}
    checked = 0
    with safe_open(parent/'model.safetensors', framework='pt', device='cpu') as saved:
        for name in saved.keys():
            if frozen_only and name in trainable:
                continue
            if not torch.equal(state[name].detach().cpu(), saved.get_tensor(name)):
                raise ValueError('Parent tensor changed: '+name)
            checked += 1
    return checked


def lora_magnitude(model):
    return sum(float(p.detach().abs().sum()) for n,p in model.named_parameters() if n.endswith('lora_B'))


@app.function(image=image, gpu='A100-40GB', cpu=2, memory=32768, volumes=volumes,
              timeout=4500, retries=0, max_containers=1, single_use_containers=True)
def overfit(request, parent_path, parent_digest, dataset_digest):
    started = time.time()
    allocation, output = claim(request, 'binding-lora-overfit', 1.25)
    summary = {'complete': False, 'max_steps': 128, 'max_gpu_seconds': 4500}
    try:
        parent = initial_checkpoint_source(parent_path, parent_digest, allocation.name)
        parent_hash = file_sha256(parent/'model.safetensors')
        tokenizer, cohorts = cohorts_for(parent, dataset_digest)
        settings = lora_settings(checkpoint_metadata(parent), parent, Path('/pilot-data'), allocation.name)
        recipe = output/'recipe.yaml'
        recipe.write_text(yaml.safe_dump(settings))
        config = load_config(recipe)
        seed_everything(42)
        model = load_model(config)
        parameters = configure_trainable_parameters(model, 'taal_lora')
        summary['identical_parent_tensors'] = verify_parent_tensors(model, parent)
        assert lora_magnitude(model) == 0
        summary['trainable_parameters'] = sum(p.numel() for p in parameters)
        summary['lora_parameters'] = sum(p.numel() for n,p in model.named_parameters() if '.lora_' in n)
        optimizer = build_optimizer(model, config)
        recipe.write_text(yaml.safe_dump(recipe_dict(config)))
        load_config(recipe)
        model.cuda().eval()
        ids = torch.tensor([r['prompt_input_ids'] for r in cohorts['train'][:2]],device='cuda')
        summary['initial_parity'] = parity(model, ids)
        atomic_json(output/'design.json', {'parent_sha256': parent_digest, 'dataset_sha256': dataset_digest,
            'source_sha256': allocation.source_sha256, 'steps':128, 'batch':8, 'lr':1e-4,
            'lora_rank':8, 'lora_alpha':16, 'lora_lr_multiplier':1., 'window':128,
            'objective':'answer+EOS mean NLL', 'save_traces':True,
            'training_cutoff_seconds':3540, 'evaluation_cutoff_seconds':4440})
        step = 0
        with (output/'training.jsonl').open('w') as log:
            while step < 128 and time.time() < started+3540:
                tick = time.time()
                metrics = training_update(model, optimizer, parameters, cohorts['train'][(step%4)*8:(step%4+1)*8], 0., 'cuda')
                step += 1
                metrics['lora_B_abs_sum'] = lora_magnitude(model)
                if metrics['lora_B_abs_sum'] <= 0:
                    raise ValueError('LoRA not updating')
                log.write(json.dumps({'step':step,'examples_seen':step*8,'update_seconds':time.time()-tick,**metrics})+'\n')
                log.flush()
                if step in (2,64):
                    checkpoint = Path('checkpoints')/allocation.name/f'step-{step}'
                    save_checkpoint(model,tokenizer,optimizer,config,checkpoint,step)
                    artifacts.commit()
                    if step == 2:
                        summary['smoke_parity'] = parity(model,ids)
                        summary['frozen_tensors_verified'] = verify_parent_tensors(model,parent,True)
                    else:
                        summary['step64_evaluation'] = audit(checkpoint,cohorts,output/'step64-evaluation',min(time.time()+600,started+3540),allocation.source_sha256)
                        if not summary['step64_evaluation']['complete']:
                            raise RuntimeError('Step64 audit incomplete, stopping continuation')
                        model.train()
                if step in (2,4) or step%8 == 0:
                    progress = {'status':'training','step':step,'examples_seen':step*8,'elapsed_seconds':time.time()-started,
                        'initial_parity':summary['initial_parity'],**metrics}
                    atomic_json(output/'live-progress.json',progress)
                    artifacts.commit()
                    print(json.dumps(progress),flush=True)
        final = Path('checkpoints')/allocation.name/'final'
        summary['final_parity'] = parity(model,ids)
        summary['frozen_tensors_verified_final'] = verify_parent_tensors(model,parent,True)
        save_checkpoint(model,tokenizer,optimizer,config,final,step)
        del model,optimizer,parameters
        gc.collect();torch.cuda.empty_cache();artifacts.commit()
        summary.update(steps=step, checkpoint=str(final), training_target_reached=step==128)
        summary['evaluation'] = audit(final,cohorts,output/'final-evaluation',started+4440,allocation.source_sha256)
        assert file_sha256(parent/'model.safetensors') == parent_hash
        assert file_sha256(parent/'training_metadata.json') == parent_digest
        summary.update(parent_unchanged=True, complete=summary['evaluation']['complete'])
        return summary
    except Exception as error:
        summary['error'] = repr(error)
        raise
    finally:
        persist_summary(output,summary,started)


def diagnostic_config(parent, window):
    if window not in (128,512):
        raise ValueError('Unplanned window')
    config = TaalQwen3Config.from_pretrained(parent,local_files_only=True)
    config.working_memory_size = window
    return config


def evaluate_diagnostic_condition(model, tokenizer, parent, source_digest, window, split, rows, destination, deadline):
    """Shared CPU smoke and remote path, including real trace serialization."""
    benchmark = ControlledBenchmark()
    provenance = {
        'checkpoint': str(parent), 'tokenizer': str(parent),
        'checkpoint_sha256': file_sha256(Path(parent)/'model.safetensors'),
        'source_sha256': source_digest, 'working_memory_size': window,
        'precision': 'fp32',
    }
    backend = QwenBackend(model, tokenizer, provenance, {'max_new_tokens':16, 'do_sample':False})
    receipt = evaluate_examples(
        backend, benchmark, [benchmark.prepare(r,tokenizer) for r in rows], destination,
        dataset_identity={'split':split,'protocol':'two-fact-counterbalanced-v1','window':window},
        seed=42, save_traces=True, should_stop=lambda:time.time()>deadline, generation_batch_size=4)
    predictions = read_results(destination/'predictions.jsonl', 'example_id')
    return strict_scores(predictions.values(), rows) | {'complete': receipt is not None}


@app.function(image=image,gpu='A100-40GB',cpu=2,memory=32768,volumes=volumes,
              timeout=840,retries=0,max_containers=1,single_use_containers=True)
def diagnose(request,parent_path,parent_digest,dataset_digest):
    started = time.time()
    allocation,output = claim(request,'binding-visibility-diagnostic',.25)
    summary = {'complete':False,'conditions':{},'max_gpu_seconds':840}
    try:
        parent = Path(parent_path)
        if parent.is_absolute() or '..' in parent.parts or parent.parts[0] != 'checkpoints' or parent.name in {'final','best','current','recovery'}:
            raise ValueError('Diagnostic requires an immutable named snapshot')
        verify_inference_checkpoint(parent,parent_digest)
        parent_hash = file_sha256(parent/'model.safetensors')
        tokenizer,cohorts = cohorts_for(parent,dataset_digest)
        benchmark = ControlledBenchmark()
        for window in (512,128):
            model = load_eval_model(str(parent),diagnostic_config(parent,window),dtype=torch.float32).cuda().eval()
            assert model.model.config.working_memory_size == window
            summary.setdefault('parity',{})[str(window)] = parity(model,torch.tensor([r['prompt_input_ids'] for r in cohorts['train'][:2]],device='cuda'))
            for split in ('train','val'):
                name=f'window-{window}-{split}'
                summary['conditions'][name] = evaluate_diagnostic_condition(
                    model, tokenizer, parent, allocation.source_sha256, window,
                    split, cohorts[split], output/name, started+780)
                receipt = summary['conditions'][name]['complete']
                atomic_json(output/'live-progress.json',summary)
                artifacts.commit()
                if not receipt: raise TimeoutError('Diagnostic budget reached')
            del model
            gc.collect();torch.cuda.empty_cache()
        assert file_sha256(parent/'model.safetensors')==parent_hash
        assert file_sha256(parent/'training_metadata.json')==parent_digest
        summary.update(complete=True,parent_unchanged=True)
        return summary
    except Exception as error:
        summary['error']=repr(error)
        raise
    finally:
        persist_summary(output,summary,started)


def verify_inference_checkpoint(path, expected_digest):
    path=Path(path)
    if file_sha256(path/'training_metadata.json') != expected_digest:
        raise ValueError('Inference metadata changed')
    metadata=json.loads((path/'training_metadata.json').read_text())
    files=metadata.get('files',{})
    if not {'model.safetensors','config.json'}.issubset(files):
        raise ValueError('Missing inference integrity manifest')
    for name,digest in files.items():
        if Path(name).name != name or name in {'.','..'}:
            raise ValueError('Invalid artifact name')
        if file_sha256(path/name) != digest:
            raise ValueError('Inference artifact changed: '+name)
    return metadata


@app.function(image=image,cpu=1,memory=4096,volumes=volumes,timeout=300,retries=0)
def freeze_visible_checkpoint(expected_digest):
    import shutil
    source=Path('/artifacts/checkpoints/b16-nll-visible-dec10-repair1/final')
    target=source.parent/'step-64-immutable'
    source_metadata=verify_inference_checkpoint(source,expected_digest)
    if not target.exists():
        temporary=source.parent/'step-64-immutable-copying'
        if temporary.exists():raise FileExistsError('Inspect incomplete snapshot first')
        shutil.copytree(source,temporary)
        verify_inference_checkpoint(temporary,expected_digest)
        temporary.rename(target)
    target_metadata=verify_inference_checkpoint(target,expected_digest)
    if target_metadata != source_metadata:
        raise ValueError('Existing immutable snapshot differs')
    artifacts.commit()
    return {'checkpoint':'checkpoints/b16-nll-visible-dec10-repair1/step-64-immutable',
        'metadata_sha256':file_sha256(target/'training_metadata.json'),'step':target_metadata['progress']['step'],
        'model_sha256':file_sha256(target/'model.safetensors')}
