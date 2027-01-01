"""Bounded C8 storage and query/readout diagnostics, no optimizer or training."""
import gc
import json
import shutil
from pathlib import Path
import time
import modal
import torch
from evaluation.storage import atomic_json,file_sha256
from evaluation.models import load_model
from evaluation.legacy.taal.chunk_binding_probe import run_pair
from scripts.modal_binding_lora import image,cohorts_for,verify_inference_checkpoint,diagnostic_config
from scripts.modal_matched_memory import claim,persist_summary
from scripts.modal_training import artifacts,volumes

app=modal.App('taal-storage-readout-dec11',include_source=False)
SOURCES={'evicted-trained':'b16-nll-evicted-dec10-repair1','visible-trained':'b16-nll-visible-dec10-repair1'}


@app.function(image=image,cpu=1,memory=4096,volumes=volumes,timeout=180,retries=0)
def freeze_sources(expected):
    result={}
    for label,name in SOURCES.items():
        source=Path('/artifacts/checkpoints')/name/'final'
        metadata=verify_inference_checkpoint(source,expected[label])
        if metadata['progress']['step']!=64:raise ValueError('Wrong parent step')
        target=source.parent/'step-64-immutable'
        if not target.exists():
            temp=source.parent/'step-64-immutable-copying'
            if temp.exists():raise FileExistsError('Inspect partial copy')
            shutil.copytree(source,temp)
            verify_inference_checkpoint(temp,expected[label])
            temp.rename(target)
        verify_inference_checkpoint(target,expected[label])
        result[label]={'path':str(Path('checkpoints')/name/target.name),'sha256':expected[label],
                       'weights_sha256':metadata['files']['model.safetensors']}
    artifacts.commit()
    return result


@app.function(image=image,gpu='A100-40GB',cpu=2,memory=32768,volumes=volumes,
              timeout=1800,retries=0,max_containers=1,single_use_containers=True)
def diagnose(request,parents,dataset_digest):
    started=time.time()
    allocation,output=claim(request,'storage-query-readout',.5)
    summary={'complete':False,'conditions':{},'max_gpu_seconds':1800}
    try:
        for label,window in [('evicted-trained',128),('visible-trained',128),('visible-trained',512)]:
            parent=Path(parents[label]['path'])
            if parent.name!='step-64-immutable':raise ValueError('Immutable source required')
            verify_inference_checkpoint(parent,parents[label]['sha256'])
            tokenizer,cohorts=cohorts_for(parent,dataset_digest)
            rows=cohorts['train'][:16]
            if len({r['group_id'] for r in rows})!=2:raise ValueError('Need two complete families')
            model=load_model(str(parent),diagnostic_config(parent,window),dtype=torch.float32).cuda().eval()
            if model.config.memory_chunk_size!=8 or model.config.num_persistent_tokens!=8:
                raise ValueError('Changed chunk or persistent-token count')
            condition=f'{label}-window{window}'
            summary['conditions'][condition]={'pairs_complete':0,'planned_pairs':8,'correct':{},'both_correct':{}}
            atomic_json(output/'design.json',{'parents':parents,'dataset_sha256':dataset_digest,
                'source_sha256':allocation.source_sha256,'selected_ids':[r['example_id'] for r in rows],
                'chunk_size':8,'persistent_tokens':8,'score':'first answer-token argmax',
                'scope':'two complete training families, no generalization claim',
                'writer_policy':'native writer replay during query, verify weights/momentum/pending accumulation',
                'max_gpu_seconds':1800,'no_training':True})
            atomic_json(output/'live-progress.json',summary);artifacts.commit()
            modes=None if window==128 else ('native','self')
            for index in range(0,len(rows),2):
                result=run_pair(model,tokenizer,rows[index:index+2],started+1700,modes)
                result['provenance']={'checkpoint':str(parent),'checkpoint_metadata_sha256':parents[label]['sha256'],
                    'tokenizer':str(parent),'window':window,'source_sha256':allocation.source_sha256}
                path=output/condition/f'pair-{index//2}.json'
                atomic_json(path,result)
                scores=summary['conditions'][condition]
                scores['pairs_complete']+=1
                for mode,record in result['conditions'].items():
                    scores['correct'][mode]=scores['correct'].get(mode,0)+sum(record['correct'])
                    scores['both_correct'][mode]=scores['both_correct'].get(mode,0)+int(all(record['correct']))
                atomic_json(output/'live-progress.json',summary);artifacts.commit()
                print(json.dumps({'condition':condition,'pair':index//2,'scores':scores,'elapsed':time.time()-started}),flush=True)
            verify_inference_checkpoint(parent,parents[label]['sha256'])
            del model
            gc.collect();torch.cuda.empty_cache()
        summary.update(complete=True,parent_unchanged=True)
        return summary
    except Exception as error:
        summary['error']=repr(error)
        raise
    finally:persist_summary(output,summary,started)
