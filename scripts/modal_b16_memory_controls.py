"""Batched B16 causal controls with one shared prefix and durable family results."""
import json
import os
import time
from pathlib import Path

import modal
import torch
from transformers import AutoTokenizer

from architectures.taal.qwen.configuration import TaalQwen3Config
from evaluation.models import load_model
from evaluation.shared.batched_generation import capture_equal_length_generation
from evaluation.storage import atomic_json, file_sha256
from evaluation.legacy.taal.batched_controls import capture_controls
from evaluation.taal.trace_export import TaalTraceExporter
from scripts.modal_staged_pressure import begin, finish
from scripts.modal_training import image, volumes, artifacts
from utils.precision import precision_context

app = modal.App(os.environ.get('TAAL_CONTROLS_APP', 'taal-b16-memory-controls-dec04'), include_source=False)
CHECKPOINT = '/artifacts/checkpoints/hillclimb-hard-replay-dec03-train/step-16-immutable'
CHECKPOINT_DIGEST = '77b2092ddf7a8d9112cadd7eb43b16890fb0ff0a8481d54e219486655fb6efb8'
DATASET = '/artifacts/matched-memory-confirmation-dec03'
DATASET_DIGEST = 'b5b0752edbafd5102d3d1479eb49b580ebe11ecb2a53013af1bacecd21a5c225'


@app.function(image=image, gpu='A100-40GB', cpu=2, memory=32768, volumes=volumes,
              timeout=1800, retries=0, max_containers=4, single_use_containers=True)
def evaluate(request, shard=0, smoke=False, start_family=0):
    started = time.time()
    run, output = begin(request, 'b16-controls', .5)
    summary = {'complete':False,'shard':shard,'smoke':smoke,'save_traces':True,'records':0}
    try:
        parent = Path(CHECKPOINT)
        if file_sha256(parent/'training_metadata.json') != CHECKPOINT_DIGEST:
            raise ValueError('Protected B16 metadata changed')
        root = Path(DATASET)
        if file_sha256(root/'manifest.json') != DATASET_DIGEST:
            raise ValueError('Confirmation manifest changed')
        manifest = json.loads((root/'manifest.json').read_text())
        if file_sha256(root/'test.jsonl') != manifest['files']['test']['sha256']:
            raise ValueError('Frozen test changed')
        rows = [json.loads(line) for line in (root/'test.jsonl').read_text().splitlines()]
        if len(rows)!=512 or shard not in range(8):
            raise ValueError('Invalid panel/shard')
        selected = sum([rows[i:i+4] for i in [0,128,256,384]],[]) if smoke else rows[shard*64:(shard+1)*64]
        if start_family not in range(16) or (smoke and start_family):
            raise ValueError('Invalid recovery family boundary')
        selected = selected[start_family*4:]
        summary['start_family'] = start_family
        atomic_json(output/'request.json',{'request':request,'checkpoint':CHECKPOINT,
            'checkpoint_digest':CHECKPOINT_DIGEST,'dataset_digest':DATASET_DIGEST,
            'rows':selected,'donor_permutation':[1,2,3,0],'max_new_tokens':16,
            'query_off_scope':'question and generation; normal prefix',
            'swap_scope':'all recurrent state at query boundary; own KV retained'})
        config=TaalQwen3Config.from_pretrained(parent,local_files_only=True)
        if (config.memory_chunk_size,config.working_memory_size,config.execution_precision)!=(8,128,'fp32'):
            raise ValueError('Wrong checkpoint recipe')
        tokenizer=AutoTokenizer.from_pretrained(parent,local_files_only=True)
        model=load_model(str(parent),config,dtype=torch.float32).to('cuda').eval()
        exporters={name:TaalTraceExporter(output/name/'memory_traces',run_metadata={
            'checkpoint':CHECKPOINT,'tokenizer':str(parent),'layers':list(range(config.num_hidden_layers)),
            'condition':name}) for name in ['normal','query_off','swapped','whole_off']}
        timings=[]
        with precision_context(torch.device('cuda'),'fp32'):
            for offset in range(0,len(selected),4):
                if timings:
                    next_family_seconds = max(item['seconds'] for item in timings) * 1.25
                    if time.time() - started + next_family_seconds + 60 >= 1800:
                        return summary
                family=selected[offset:offset+4]
                if any(tokenizer.encode(r['prompt'],add_special_tokens=False)!=r['prompt_input_ids'] for r in family):
                    raise ValueError('Tokenization changed')
                tick=time.time()
                reference=None
                if smoke:
                    reference=capture_equal_length_generation(model,[r['prompt_input_ids'] for r in family],
                        16,execution_block_size=128,trace_memory=False)
                for name,captured in capture_controls(model,family):
                    if name=='normal' and reference is not None and captured.token_ids!=reference.token_ids:
                        raise ValueError('Split-prefix normal generation differs from native B4')
                    result=[]
                    for lane,row in enumerate(family):
                        text=tokenizer.decode(captured.token_ids[lane],skip_special_tokens=True)
                        donor=family[(lane+1)%4]
                        outcome={'hypothesis':text,'expected':row['answer'],'expected_answer':row['answer'],'donor_answer':donor['answer'],
                            'vocabulary_top_token':tokenizer.decode(captured.token_ids[lane][:1],skip_special_tokens=False),
                            'vocabulary_top_token_id':captured.token_ids[lane][0] if captured.token_ids[lane] else None,
                            'generated_token_ids':captured.token_ids[lane],'stop_reason':captured.stop_reasons[lane],
                            'exact':text.strip().casefold()==row['answer'].casefold(),
                            'donor_exact':text.strip().casefold()==donor['answer'].casefold()}
                        path=exporters[name].export_generation(row['example_id'],row['prompt_input_ids'],
                            captured.token_ids[lane],tokenizer,captured.recorders[lane],outcome,
                            {'condition':name,'query_start_token':row['metadata']['query_start_token'],
                             'donor_id':donor['example_id'] if name=='swapped' else None,
                             'recipient_KV_preserved':name!='whole_off','prefix_read_scale':0 if name=='whole_off' else 1,
                             'query_read_scale':0 if name in ('query_off','whole_off') else 1})
                        result.append({'example_id':row['example_id'],'group_id':row['group_id'],
                            'condition':name,'stratum':row['metadata']['condition'],**outcome,
                            'trace_path':str(path.relative_to(output)),'trace_sha256':file_sha256(path)})
                    atomic_json(output/name/f'family-{offset//4:03d}.json',result)
                    summary['records']+=4
                timings.append({'family':family[0]['group_id'],'seconds':time.time()-tick})
                atomic_json(output/'timings.json',timings)
                finish(output,summary,started)
                if time.time()-started>1680:
                    return summary
        summary['complete']=summary['records']==len(selected)*4
        summary['native_B4_parity_verified']=smoke
        summary['parent_unchanged']=file_sha256(parent/'training_metadata.json')==CHECKPOINT_DIGEST
        return summary
    finally:
        finish(output,summary,started)
