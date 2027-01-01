"""Bounded eight-value acquisition diagnostic, with matched novel-value evaluation."""

import json
import os
from pathlib import Path
import shutil
import time

import modal
import torch
from transformers import AutoTokenizer

from evaluation.storage import atomic_json, file_sha256
from scripts.cloud_training import CloudRun
from scripts.modal_batching_pilots import initial_checkpoint_source, train_until_deadline
from scripts.modal_ruler_initialization import initialize_arm
from scripts.modal_ruler_numeric import audit
from scripts.modal_training import artifacts, cache, executions, image, prepare_workspace, volumes
from training.checkpoint_storage import checkpoint_metadata

app = modal.App(os.environ.get('FWM_MODAL_APP_NAME', 'taal-ruler-limited-inventory'), include_source=False)


def prepare_data(source, manifest_sha256, destination, tokenizer, metadata_sha256):
    source = Path(source)
    if file_sha256(source/'manifest.json') != manifest_sha256:
        raise ValueError('Inventory manifest changed')
    manifest = json.loads((source/'manifest.json').read_text())
    if (manifest['generator_version'] != 'ruler-benchmark-native-v1'
            or manifest['design_version'] not in ('ruler-native-limited-inventory-v1', 'ruler-native-limited-word-inventory-v1')
            or manifest['parent_metadata_sha256'] != metadata_sha256
            or manifest['config']['kv_window'] != 128 or len(set(manifest['inventory'])) != 8
            or json.loads(tokenizer.backend_tokenizer.to_str()) != manifest['tokenizer_backend']
            or tokenizer.special_tokens_map != manifest['special_tokens']):
        raise ValueError('Inventory design, parent or tokenizer differs')
    rows = {}
    for split, count in [('train',512),('val',128)]:
        path = source/(split+'.jsonl')
        if file_sha256(path) != manifest['files'][split]['sha256']:
            raise ValueError('Inventory split changed')
        rows[split] = [json.loads(line) for line in path.read_text().splitlines()]
        if len(rows[split]) != count:
            raise ValueError('Inventory split count differs')
    if file_sha256(source/'cohorts.json') != manifest['cohorts_sha256']:
        raise ValueError('Inventory cohorts changed')
    cohorts = json.loads((source/'cohorts.json').read_text())
    if {k:len(v) for k,v in cohorts.items()} != {'train8':8,'known32':32,'novel32':32}:
        raise ValueError('Inventory audit coverage differs')
    for row in rows['train'] + rows['val'] + sum(cohorts.values(),[]):
        prompt = tokenizer.encode(row['prompt'],add_special_tokens=False)
        answer = tokenizer.encode(' '+row['answer'],add_special_tokens=False)+[tokenizer.eos_token_id]
        if (row['prompt_input_ids'] != prompt or row['input_ids'] != prompt+answer
                or row['labels'] != [-100]*len(prompt)+answer or len(prompt)+128>1024):
            raise ValueError('Inventory prompt/answer tokens differ')
    if cohorts['train8'] != rows['train'][:8]:
        raise ValueError('Training audit must use consumed first eight rows')
    for known,novel in zip(cohorts['known32'],cohorts['novel32'],strict=True):
        if (known['example_id'] != novel['example_id'] or known['metadata']['verified_gap_tokens'] <= 128
                or known['answer'] not in manifest['inventory'] or novel['answer'] in manifest['inventory']):
            raise ValueError('Matched known/novel cohort differs')
    destination.mkdir(parents=True)
    for name in ['manifest.json','train.jsonl','val.jsonl','cohorts.json']:
        shutil.copyfile(source/name,destination/name)
    return cohorts


@app.function(image=image,gpu='A100-40GB',cpu=2,memory=32768,volumes=volumes,
              env={'WANDB_MODE':'offline'},secrets=[modal.Secret.from_name('taal-wandb')],
              timeout=7200,retries=0,single_use_containers=True,max_containers=1)
def learn(request,checkpoint,metadata_sha256,dataset,manifest_sha256,control_checkpoint=None,control_metadata_sha256=None,device='cuda'):
    run = CloudRun(**request)
    if run.hours != 2 or run.attempts != 1:
        raise ValueError('One bounded two-hour inventory diagnostic only')
    if not executions.put('ruler-inventory:'+run.name,modal.current_function_call_id(),skip_if_exists=True):
        raise ValueError('Already attempted')
    started=time.time(); output=Path('output')/run.name
    summary={'complete':False,'automatic_extension':False,'sealed_test_opened':False}
    try:
        prepare_workspace(run)
        parent=initial_checkpoint_source(checkpoint,metadata_sha256,run.name)
        parent_metadata=checkpoint_metadata(parent)
        if parent_metadata['progress']['step'] != 256:
            raise ValueError('Inventory acquisition requires the declared step256 parent')
        data_manifest=json.loads((Path(dataset)/'manifest.json').read_text())
        words=data_manifest['design_version']=='ruler-native-limited-word-inventory-v1'
        if not words:
            parent_state=torch.load(parent/'trainer_state.pt',map_location='cpu',weights_only=False)
            if parent_state['data']['identity']['manifest_sha256'] != data_manifest['parent_manifest_sha256']:
                raise ValueError('Parent training dataset differs from frozen inventory exclusions')
            del parent_state
        if words and (control_checkpoint is not None or control_metadata_sha256 is not None):
            raise ValueError('Fresh-word matched control is deferred; do not substitute a numeric checkpoint')
        if not words and (not control_checkpoint or not control_metadata_sha256):
            raise ValueError('Numeric inventory requires its matched native checkpoint control')
        control=None if words else initial_checkpoint_source(control_checkpoint,control_metadata_sha256,run.name)
        if control is not None and checkpoint_metadata(control)['progress']['step'] != 128:
            raise ValueError('Matched native control must have128 updates')
        tokenizer=AutoTokenizer.from_pretrained(parent,local_files_only=True)
        cohorts=prepare_data(dataset,manifest_sha256,output/'dataset',tokenizer,metadata_sha256)
        atomic_json(output/'cohorts.json',cohorts)
        atomic_json(output/'request.json',dict(run=request,parent=str(parent),parent_metadata_sha256=metadata_sha256,dataset_manifest_sha256=manifest_sha256,
            updates=128,training_rows=512,epochs=1,optimizer='fresh Adam',probe_steps=[64,128],probe_questions_per_split=16,
            final_generations=104 if words else 168,design_version=data_manifest['design_version'],control_checkpoint=str(control) if control is not None else None,control_metadata_sha256=control_metadata_sha256,max_new_tokens=128,save_traces=True,training_cutoff_seconds=5400,audit_cutoff_seconds=7140,
            reservation_usd=6,interpretation='Modified eight-value native diagnostic, not standard benchmark accuracy'))
        recipe,initial=initialize_arm(parent,output/'dataset',output,run.name,'inherited',128,512,1024,16,128)
        summary['initialization_seconds']=time.time()-started; artifacts.commit()
        if time.time() >= started+5400:
            summary['stop_reason']='Initialization exceeded training cutoff'
            return summary
        training_started=time.time()
        summary['training']=train_until_deadline(recipe,run.name,output,started+5400,0,initial_checkpoint=initial,probe_policy='recipe')
        summary['training_wall_seconds']=time.time()-training_started
        final=Path('checkpoints')/run.name/'final'; metadata=checkpoint_metadata(final);progress=metadata['progress']
        bad=any(progress[k] for k in ['skipped_updates','nan_losses','nan_gradients','infinite_losses','infinite_gradients'])
        summary.update(progress=progress,checkpoint=str(final),checkpoint_sha256=metadata['files']['model.safetensors'],new_nonfinite_or_skipped_updates=bad)
        shutil.rmtree(output/'initial');artifacts.commit()
        audit_started=time.time()
        summary['audit']=audit(final,cohorts,output/f'audit-step{progress["step"]}',started+7140,run.source_sha256,device,
                               [('trained',name,1.,128) for name in ['known32','novel32','train8']]+[('reads-off','known32',0.,128)],())
        if control is None:
            summary['control_audit']={'planned':False,'complete':False,'conditions':{},'stop_reason':'Fresh-word control deferred until its checkpoint exists'}
        elif time.time() < started+7140:
            summary['control_audit']=audit(control,cohorts,output/'control-native-step128',started+7140,run.source_sha256,device,
                                           [('native-control',name,1.,128) for name in ['known32','novel32']],())
        else:
            summary['control_audit']={'complete':False,'conditions':{},'stop_reason':'Audit cutoff reached before control'}
        summary['audit_wall_seconds']=time.time()-audit_started
        summary['complete']=progress['step']==128 and summary['audit']['complete'] and (control is None or summary['control_audit']['complete']) and not bad
        return summary
    finally:
        summary['wall_seconds']=time.time()-started
        output.mkdir(parents=True,exist_ok=True);atomic_json(output/'summary.json',summary)
        artifacts.commit();cache.commit()


def word_control_provenance(source, metadata, inventory_manifest):
    if 'immutable' not in source.name:
        raise ValueError('Matched control requires an immutable checkpoint snapshot')
    progress=metadata['progress']; recipe=metadata['training_config']
    if (progress['step'] != 128 or progress['examples_seen'] != 512
            or any(progress.get(k,0) for k in ('skipped_updates','nan_losses','nan_gradients','infinite_losses','infinite_gradients'))):
        raise ValueError('Matched word control requires healthy128 updates /512 examples')
    if (recipe['model']['execution_precision'] != 'fp32' or recipe['model']['memory_chunk_size'] != 8
            or recipe['model']['working_memory_size'] != 128 or recipe['data']['batch_size'] != 4
            or recipe['training']['gradient_accumulation_steps'] != 1 or recipe['optimizer']['lr'] != .0003
            or recipe['training']['trainable_parameters'] != 'taal_only'):
        raise ValueError('Matched word control recipe differs')
    path=Path(recipe['data']['manifest_path']); digest=file_sha256(path)
    manifest=json.loads(path.read_text())
    if (manifest['design_version'] != 'ruler-benchmark-native-words-v1'
            or inventory_manifest['design_version'] != 'ruler-native-limited-word-inventory-v1'
            or manifest['parent_metadata_sha256'] != inventory_manifest['parent_metadata_sha256']):
        raise ValueError('Control must be fresh-word training from the same exact parent')
    state=torch.load(source/'trainer_state.pt',map_location='cpu',weights_only=False)
    steps=[float(v['step']) for v in state['optimizer']['state'].values()]
    if (state['data']['identity']['manifest_sha256'] != digest or state['progress'] != progress
            or not steps or min(steps) != 128 or max(steps) != 128):
        raise ValueError('Control optimizer or dataset receipt differs')
    initial_path=path.parent.parent/'initialization.json'
    initial=json.loads(initial_path.read_text())
    if (initial['initialization'] != 'inherited' or initial['starting_step'] != 0
            or initial['optimizer_state_entries'] != 0 or not initial['backbone']['verified_equal']):
        raise ValueError('Matched control must start with fresh Adam and inherited backbone')
    return {'training_manifest_sha256':digest,'initialization_sha256':file_sha256(initial_path),
            'parent_metadata_sha256':manifest['parent_metadata_sha256'],'optimizer_steps':128}


@app.function(image=image,gpu='A100-40GB',cpu=2,memory=32768,volumes=volumes,
              timeout=900,retries=0,single_use_containers=True,max_containers=1)
def audit_control(request,checkpoint,metadata_sha256,dataset,manifest_sha256,device='cuda'):
    run=CloudRun(**request)
    if run.hours != .25 or run.attempts != 1:
        raise ValueError('Matched word control permits one15-minute allocation')
    if not executions.put('ruler-word-control:'+run.name,modal.current_function_call_id(),skip_if_exists=True):
        raise ValueError('Already attempted')
    started=time.time(); output=Path('output')/run.name
    summary={'complete':False,'training_updates':0,'automatic_extension':False,'reservation_usd':1}
    try:
        prepare_workspace(run)
        source=initial_checkpoint_source(checkpoint,metadata_sha256,run.name)
        metadata=checkpoint_metadata(source)
        if file_sha256(Path(dataset)/'manifest.json') != manifest_sha256:
            raise ValueError('Inventory manifest changed')
        manifest=json.loads((Path(dataset)/'manifest.json').read_text())
        provenance=word_control_provenance(source,metadata,manifest)
        tokenizer=AutoTokenizer.from_pretrained(source,local_files_only=True)
        cohorts=prepare_data(dataset,manifest_sha256,output/'dataset',tokenizer,manifest['parent_metadata_sha256'])
        selected={key:cohorts[key] for key in ('known32','novel32')}
        atomic_json(output/'cohorts.json',selected)
        atomic_json(output/'request.json',{'run':request,'checkpoint':str(source),'metadata_sha256':metadata_sha256,
            'weights_sha256':metadata['files']['model.safetensors'],'dataset_manifest_sha256':manifest_sha256,
            'provenance':provenance,'planned_generations':64,'max_new_tokens':128,'save_traces':True,
            'training_updates':0,'hard_seconds':900,'audit_cutoff_seconds':840})
        artifacts.commit()
        summary['audit']=audit(source,selected,output/'audit-step128',started+840,run.source_sha256,device,
                              [('fresh-word-control',name,1.,128) for name in selected],())
        if checkpoint_metadata(source) != metadata or file_sha256(source/'training_metadata.json') != metadata_sha256:
            raise ValueError('Immutable control changed during evaluation')
        summary.update(source_preserved=True,complete=summary['audit']['complete'])
        return summary
    finally:
        summary['wall_seconds']=time.time()-started
        output.mkdir(parents=True,exist_ok=True);atomic_json(output/'summary.json',summary)
        artifacts.commit();cache.commit()
