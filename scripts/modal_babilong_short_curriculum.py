"""Bounded short-context latest-location acquisition with original-context transfer."""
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

app=modal.App('taal-babilong-short-curriculum',include_source=False)

@app.function(image=image,gpu='A100-40GB',cpu=2,memory=32768,volumes=volumes,
              env={'WANDB_MODE':'offline'},secrets=[modal.Secret.from_name('taal-wandb')],
              timeout=5400,retries=0,single_use_containers=True,max_containers=1)
def learn(request,checkpoint,metadata_sha256,dataset,manifest_sha256,device='cuda'):
    run=CloudRun(**request)
    if run.hours!=1.5 or run.attempts!=1:raise ValueError('One90-minute allocation only')
    if not executions.put('babilong-short:'+run.name,modal.current_function_call_id(),skip_if_exists=True):raise ValueError('Already attempted')
    started=time.time();output=Path('output')/run.name;summary={'complete':False,'automatic_extension':False}
    try:
        prepare_workspace(run);parent=initial_checkpoint_source(checkpoint,metadata_sha256,run.name);source=Path(dataset)
        if file_sha256(source/'manifest.json')!=manifest_sha256:raise ValueError('Dataset receipt differs')
        manifest=json.loads((source/'manifest.json').read_text())
        if manifest['design_version']!='babilong-short-curriculum-v1':raise ValueError('Wrong dataset')
        for name,item in manifest['files'].items():
            path=source/(name+('.jsonl' if name in ['train','val'] else '.json'))
            if file_sha256(path)!=item['sha256']:raise ValueError('Changed dataset file '+name)
        output.mkdir(parents=True,exist_ok=True);shutil.copytree(source,output/'dataset')
        cohorts=json.loads((output/'dataset/cohorts.json').read_text())
        if set(cohorts)!={'short_dev','dev','fresh'} or any(len(rows)!=16 for rows in cohorts.values()):raise ValueError('Expected three16-row panels')
        cohorts['train8']=[json.loads(x)for x in (output/'dataset/train.jsonl').read_text().splitlines()][:8]
        recipe,initial=initialize_stage(parent,output/'dataset',output,run.name,1920,2048,512)
        ensure_manifest(output/'request.json',{'run':request,'checkpoint':str(parent),'metadata_sha256':metadata_sha256,
            'dataset_manifest_sha256':manifest_sha256,'target_step':2048,'updates':128,'training_rows':32,
            'training_cutoff_seconds':3900,'audit_cutoff_seconds':5340,'hard_seconds':5400,'reservation_usd':5.5,
            'save_traces':True,'planned_generations':72,'planned_likelihoods':24,
            'baseline_reuse':'Original canonical-v2 dev/fresh rows unchanged; reuse completed bare full/SW from babilong-qa1-adaptation-canonical-v2-b4-64updates-20261201. No bare short-dev baseline.',
            'confounds':'Parent1920 differs from prior1408, facts repositioned and fillers shortened,128updates versus64; not isolated length intervention.'})
        artifacts.commit()
        if time.time()>=started+3900:
            summary['stop_reason']='Startup exceeded training cutoff';return summary
        training=train_until_deadline(recipe,run.name,output,started+3900,0,initial_checkpoint=initial,probe_policy='end-only')
        final=Path('checkpoints')/run.name/'final';progress=checkpoint_metadata(final)['progress'];snapshot=final.parent/f'babilong-short-step{progress["step"]}'
        copy_checkpoint(final,snapshot,sync_directory='/artifacts',modal_volume='taal-runs')
        before=checkpoint_metadata(parent)['progress'];bad=any(progress[k]>before[k]for k in ['skipped_updates','nan_losses','nan_gradients','infinite_losses','infinite_gradients'])
        summary.update(training=training,progress=progress,checkpoint=str(snapshot),new_nonfinite_or_skipped_updates=bad)
        summary['audit']=audit(snapshot,cohorts,output/f'audit-step{progress["step"]}',started+5340,run.source_sha256,device,
            {'trained':['train8','short_dev','dev','fresh'],'reads-off':['dev']},('train8','dev'))
        summary['complete']=progress['step']==2048 and summary['audit']['complete'] and not bad
        return summary
    finally:
        summary['wall_seconds']=time.time()-started;output.mkdir(parents=True,exist_ok=True);atomic_json(output/'summary.json',summary);artifacts.commit();cache.commit()
