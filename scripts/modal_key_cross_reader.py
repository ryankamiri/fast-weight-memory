"""Bounded independent reader of frozen pre-question fast weights."""
import json
import math
from pathlib import Path
import time
import modal
import torch
from evaluation.storage import atomic_json,file_sha256
from evaluation.models import load_model
from evaluation.legacy.taal.key_cross_reader import validate_crossed
from scripts.modal_independent_reader import run_probe,checked_data
from scripts.modal_binding_lora import verify_inference_checkpoint,diagnostic_config
from scripts.modal_training import image as base_image,ROOT,artifacts,volumes
from scripts.modal_matched_memory import claim,persist_summary

DATA=ROOT/'experiment_results/taal/80_crossed_key_reader_2026-12-11/dataset'
image=base_image.add_local_dir(DATA,'/reader-data')
app=modal.App('taal-crossed-key-reader-dec11',include_source=False)


@app.function(image=image,gpu='A100-40GB',cpu=2,memory=32768,volumes=volumes,
              timeout=900,retries=0,max_containers=1,single_use_containers=True)
def diagnose(request,parent,dataset_digest):
    started=time.time()
    allocation,output=claim(request,'crossed-key-reader',.25)
    summary={'complete':False,'max_gpu_seconds':900,'no_model_training':True}
    try:
        path=Path(parent['path'])
        verify_inference_checkpoint(path,parent['sha256'])
        contexts=checked_data(path,dataset_digest,validator=validate_crossed)
        atomic_json(output/'design.json',{'parent':parent,'source_sha256':allocation.source_sha256,
            'dataset_manifest_sha256':dataset_digest,'reader':'kernel ridge, validation-selected linear or RBF',
            'features':'committed fast MLP weights only, no query, KV, convolution or momentum',
            'split':'disjoint value pairs, fully crossed key sets, same-key and new-key tests, counterbalanced assignment and order',
            'query':'privileged A/B semantic selector','scoring':'first answer-token argmax'})
        model=load_model(str(path),diagnostic_config(path,128),dtype=torch.float32).cuda().eval()
        def progress(record):
            summary.update(record)
            atomic_json(output/'live-progress.json',summary)
            artifacts.commit()
            print(json.dumps(record),flush=True)
        result=run_probe(model,contexts,output,progress,started+840)
        verify_inference_checkpoint(path,parent['sha256'])
        summary.update(complete=True,parent_unchanged=True,native=result['native'],
                       reader_test={s:r['splits']['test'] for s,r in result['readers'].items()})
        atomic_json(output/'artifact-manifest.json',{p.name:file_sha256(p) for p in output.iterdir() if p.is_file()})
        return summary
    except Exception as error:
        summary['error']=repr(error)
        raise
    finally:persist_summary(output,summary,started)
