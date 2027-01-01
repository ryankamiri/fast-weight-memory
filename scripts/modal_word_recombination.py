"""Known-component value recombination audit; no training or automatic launch."""
import copy
import json
from pathlib import Path
import time

import modal
from evaluation.storage import atomic_json, ensure_manifest, file_sha256
from scripts.cloud_training import CloudRun
from scripts.modal_batching_pilots import initial_checkpoint_source
from scripts.modal_chunk8_continuation import audit_stage
from scripts.modal_training import artifacts, executions, image, prepare_workspace, volumes
from scripts.word_counterbalanced_dataset import render_cell
from training.checkpoint_storage import checkpoint_metadata

RECOMBINATIONS = {'bronze candle':'bronze maple', 'coral star':'coral castle',
    'green castle':'green bell', 'cedar maple':'cedar basket',
    'distant basket':'distant lantern', 'ancient bell':'ancient candle',
    'ancient lantern':'cedar stone', 'crimson stone':'crimson star'}
app=modal.App('taal-word-component-recombination',include_source=False)


def build_recombination(tokenizer, training_rows, ancestor_answers, replacements=RECOMBINATIONS):
    known=list(replacements)
    if len(known)!=8 or len(set(replacements.values()))!=8 or not set(known)<=set(ancestor_answers):
        raise ValueError('Expected8distinct familiar controls and8distinct recombinations')
    components={word for value in known for word in value.split()}
    token_components={}
    for value in known:
        first,second=value.split()
        first_ids=tokenizer.encode(' '+first,add_special_tokens=False)
        second_ids=tokenizer.encode(' '+second,add_special_tokens=False)
        if tokenizer.encode(' '+value,add_special_tokens=False)!=first_ids+second_ids:
            raise ValueError('Training value token boundaries are not independently compositional')
        token_components[first]=first_ids;token_components[second]=second_ids
    for familiar,value in replacements.items():
        if value in ancestor_answers or not set(value.split())<=components:
            raise ValueError('Recombined answer was trained or contains an unfamiliar component')
        first,second=value.split()
        ids=tokenizer.encode(' '+value,add_special_tokens=False)
        if (ids!=token_components[first]+token_components[second]
                or len(ids)!=len(tokenizer.encode(' '+familiar,add_special_tokens=False))):
            raise ValueError('Recombination changes trained component IDs or answer length')
    selected=[r for r in training_rows if r['metadata']['key_index']==r['metadata']['filler_index']
              and r['metadata']['key_index']<4]
    selected=sorted(selected,key=lambda r:(r['metadata']['key_index'],known.index(r['answer'])))
    if len(selected)!=32 or any({r['answer'] for r in selected if r['metadata']['key_index']==k}!=set(known) for k in range(4)):
        raise ValueError('Need4predeclared diagonal training contexts with all8familiar values')
    controls=[];changed=[];training_prompts={tuple(r['prompt_input_ids']) for r in training_rows}
    for row in selected:
        controls.append(copy.deepcopy(row))
        md=row['metadata'];value=replacements[row['answer']]
        new=render_cell(tokenizer,md['query_key'],value,md['filler_text'],
                        row['group_id']+'-recombined',md['variant'],'recombination','known-components')
        new['metadata'].update(control_example_id=row['example_id'],control_answer=row['answer'],
                               value_exposure='task-unseen-combination-known-components')
        a,b=md['fact_token_spans'][0]
        if (new['metadata']['fact_token_spans']!=md['fact_token_spans']
                or new['metadata']['query_start_token']!=md['query_start_token']
                or new['metadata']['verified_gap_tokens']!=192 or md['verified_gap_tokens']!=192
                or len(new['prompt_input_ids'])!=len(row['prompt_input_ids'])
                or new['prompt_input_ids'][:a]!=row['prompt_input_ids'][:a]
                or new['prompt_input_ids'][b:]!=row['prompt_input_ids'][b:]
                or tuple(new['prompt_input_ids']) in training_prompts):
            raise ValueError('Fact-only recombination changed positions/context or duplicates training')
        changed.append(new)
    return {'familiar_controls':controls,'recombined_values':changed}


@app.function(image=image,gpu='A100-40GB',cpu=2,memory=32768,volumes=volumes,
              timeout=900,retries=0,single_use_containers=True,max_containers=1)
def evaluate(request,checkpoint,metadata_sha256,dataset_source,manifest_sha256,device='cuda'):
    run=CloudRun(**request)
    if run.hours!=.25 or run.attempts!=1:raise ValueError('One15-minute evaluation only')
    if not executions.put(f'word-recombination:{run.name}',modal.current_function_call_id(),skip_if_exists=True):
        raise ValueError('No duplicate evaluation')
    started=time.time();prepare_workspace(run)
    parent=initial_checkpoint_source(checkpoint,metadata_sha256,run.name)
    if checkpoint_metadata(parent)['progress']['step']!=1152:
        raise ValueError('Expected immutable stage2final atstep1152')
    source=Path(dataset_source)
    if file_sha256(source/'manifest.json')!=manifest_sha256:raise ValueError('Dataset receipt changed')
    manifest=json.loads((source/'manifest.json').read_text())
    if manifest.get('design_version')!='word-recombination-v1':raise ValueError('Wrong audit design')
    if manifest.get('checkpoint_metadata_sha256') != metadata_sha256:
        raise ValueError('Audit checkpoint differs from frozen dataset receipt')
    for filename,digest in manifest['files'].items():
        if Path(filename).name!=filename or file_sha256(source/filename)!=digest:
            raise ValueError('Audit input hash mismatch')
    cohorts=json.loads((source/'cohorts.json').read_text())
    if set(cohorts)!={'familiar_controls','recombined_values'} or any(len(r)!=32 for r in cohorts.values()):
        raise ValueError('Expected32+32cases')
    output=Path('output')/run.name;output.mkdir(parents=True,exist_ok=True)
    (output/'dataset').symlink_to(source.resolve(),target_is_directory=True)
    ensure_manifest(output/'request.json',{'run':request,'checkpoint':str(parent),'metadata_sha256':metadata_sha256,
        'dataset_manifest_sha256':manifest_sha256,'planned_generations':64,'save_traces':True,'training':False})
    try:
        result=audit_stage(parent,cohorts,output/'audit',started+850,run.source_sha256,device)
        atomic_json(output/'summary.json',result)
        return result
    finally:artifacts.commit()
