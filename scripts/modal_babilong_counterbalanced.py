"""Counterbalanced person/location acquisition with matched benchmark holdouts."""
import json
from pathlib import Path
import shutil
import time
import modal
from evaluation.storage import atomic_json,ensure_manifest,file_sha256
from scripts.cloud_training import CloudRun
from scripts.modal_babilong_adaptation import initialize_stage,audit
from scripts.modal_batching_pilots import initial_checkpoint_source,train_until_deadline
from scripts.modal_training import artifacts,cache,executions,image,prepare_workspace,volumes
from training.checkpoint_storage import checkpoint_metadata,copy_checkpoint

app=modal.App('taal-babilong-counterbalanced-acquisition',include_source=False)

@app.function(image=image,gpu='A100-40GB',cpu=2,memory=32768,volumes=volumes,
              env={'WANDB_MODE':'offline'},secrets=[modal.Secret.from_name('taal-wandb')],
              timeout=3600,retries=0,single_use_containers=True,max_containers=2)
def learn(request,checkpoint,metadata_sha256,dataset,manifest_sha256,device='cuda',parent_step=2048):
    if parent_step not in (2048,2176):raise ValueError('Unplanned parent step')
    target_step=parent_step+128
    run=CloudRun(**request)
    if run.hours!=1 or run.attempts!=1:raise ValueError('One60-minute allocation only')
    if not executions.put('babilong-counterbalanced:'+run.name,modal.current_function_call_id(),skip_if_exists=True):raise ValueError('Already attempted')
    started=time.time();output=Path('output')/run.name;summary={'complete':False,'automatic_extension':False}
    try:
        prepare_workspace(run);parent=initial_checkpoint_source(checkpoint,metadata_sha256,run.name);source=Path(dataset)
        if file_sha256(source/'manifest.json')!=manifest_sha256:raise ValueError('Dataset receipt differs')
        manifest=json.loads((source/'manifest.json').read_text())
        if manifest['design_version'] not in ('babilong-counterbalanced-v1','babilong-single-event-v1','babilong-queried-history-v1','babilong-final-locations-v1','babilong-two-person-v1'):raise ValueError('Wrong dataset')
        factor_stage=manifest.get('curriculum_mode') in ('queried-history','final-locations','two-person')
        for name,item in manifest['files'].items():
            path=source/(name+('.jsonl' if name in ['train','val','test','expansion'] else '.json'))
            if file_sha256(path)!=item['sha256']:raise ValueError('Changed dataset file '+name)
        output.mkdir(parents=True,exist_ok=True);shutil.copytree(source,output/'dataset')
        cohorts=json.loads((output/'dataset/cohorts.json').read_text())
        transfer = 'three_person_transfer' in cohorts
        if transfer != (manifest.get('curriculum_mode') == 'two-person'):
            raise ValueError('Two-person curriculum requires the matched three-person transfer panel')
        expected = {'counterbalanced_dev':32,'dev':16,'fresh':16}
        if transfer:
            expected['three_person_transfer'] = 32
        if {k:len(v) for k,v in cohorts.items()} != expected:
            raise ValueError('Unexpected cohort counts')
        cohorts['train8']=[json.loads(x)for x in (output/'dataset/train.jsonl').read_text().splitlines()][:8]
        cohorts['counterbalanced_dev8']=cohorts['counterbalanced_dev'][:8]
        recipe,initial=initialize_stage(parent,output/'dataset',output,run.name,parent_step,target_step,512,72)
        ensure_manifest(output/'request.json',{'run':request,'checkpoint':str(parent),'metadata_sha256':metadata_sha256,
            'dataset_manifest_sha256':manifest_sha256,'design_version':manifest['design_version'],'parent_step':parent_step,'target_step':target_step,'updates':128,'training_rows':72,
            'training_cutoff_seconds':2400,'audit_cutoff_seconds':3540,'hard_seconds':3600,'reservation_usd':4,
            'save_traces':True,'planned_generations':(136 if factor_stage else 72) + (32 if transfer else 0),'planned_likelihoods':16,
            'baseline_reuse':'Original canonical-v2 dev/fresh references reused. Matched full/SW custom-panel references are included.' if factor_stage else 'Original canonical-v2 references reused; custom-panel references are separate audits.',
            'confounds':'History transformation is defined by the dataset manifest; original benchmark panels are unchanged.' if manifest['design_version']!='babilong-counterbalanced-v1' else 'Initial stage changes data; legacy same-dataset continuation adds128 updates.'})
        artifacts.commit()
        if time.time()>=started+2400:
            summary['stop_reason']='Startup exceeded training cutoff';return summary
        training=train_until_deadline(recipe,run.name,output,started+2400,0,initial_checkpoint=initial,probe_policy='end-only')
        final=Path('checkpoints')/run.name/'final';progress=checkpoint_metadata(final)['progress'];snapshot=final.parent/f'babilong-counterbalanced-step{progress["step"]}'
        copy_checkpoint(final,snapshot,sync_directory='/artifacts',modal_volume='taal-runs')
        before=checkpoint_metadata(parent)['progress'];bad=any(progress[k]>before[k]for k in ['skipped_updates','nan_losses','nan_gradients','infinite_losses','infinite_gradients'])
        summary.update(training=training,progress=progress,checkpoint=str(snapshot),new_nonfinite_or_skipped_updates=bad)
        conditions={'trained':['train8','counterbalanced_dev','dev','fresh']}
        if transfer:
            conditions['trained'].append('three_person_transfer')
        if factor_stage:
            conditions.update({'full-attention':['counterbalanced_dev'],'sliding-window':['counterbalanced_dev']})
        summary['audit']=audit(snapshot,cohorts,output/f'audit-step{progress["step"]}',started+3540,run.source_sha256,device,
            conditions,('train8','counterbalanced_dev8'))
        summary['complete']=progress['step']==target_step and summary['audit']['complete'] and not bad
        return summary
    finally:
        summary['wall_seconds']=time.time()-started;output.mkdir(parents=True,exist_ok=True);atomic_json(output/'summary.json',summary);artifacts.commit();cache.commit()
