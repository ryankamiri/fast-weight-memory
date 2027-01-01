"""Fixed disjoint BABILongqa1 adaptation splits using the official completion prompt."""
import hashlib
import json
from pathlib import Path
import re

from evaluation.shared.benchmarks import BabilongBenchmark
from evaluation.storage import atomic_json,file_sha256
from scripts.external_retrieval_panel_data import BABILONG_REVISION,MODEL_REVISION


def render_row(raw,index,split,tokenizer):
    row=dict(raw,example_id=f'babilong-qa1-1k-{index:03d}')
    benchmark=BabilongBenchmark('qa1');original=benchmark.prepare(row,tokenizer)
    text=benchmark.prompts.get_formatted_input(raw['input'],raw['question'],**benchmark.prompts.DEFAULT_PROMPTS['qa1'])
    encoded=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
    if tuple(encoded['input_ids'])!=original.prompt.token_ids:raise ValueError('Official prompt tokenization differs')
    prompt_text=text+'\nAnswer:'
    prompt=tokenizer.encode(prompt_text,add_special_tokens=False)
    answer=raw['target'].strip();answer_ids=tokenizer.encode(' '+answer,add_special_tokens=False)
    if answer=='no answer':raise ValueError('Gold conflicts with abstention response')
    person=re.fullmatch(r'Where is (\w+)\?\s*',raw['question'])
    if person is None:raise ValueError('Expected qa1 queried person')
    moves=list(re.finditer(r'\b'+re.escape(person[1])+r' (?:went|journeyed|travelled|traveled|moved) (?:back )?to the (bathroom|bedroom|garden|hallway|kitchen|office)\.',raw['input']))
    if not moves or moves[-1][1]!=answer:raise ValueError('Latest person movement does not verify gold')
    last=moves[-1];offset=text.index(raw['input'].strip())-(len(raw['input'])-len(raw['input'].lstrip()))
    char_start,char_end=offset+last.start(),offset+last.end()
    support=[i for i,(a,b) in enumerate(encoded['offset_mapping'])if b>char_start and a<char_end]
    if not support or support!=list(range(support[0],support[-1]+1)):raise ValueError('Support span is not contiguous')
    value_start,value_end=offset+last.start(1),offset+last.end(1)
    value=[i for i,(a,b)in enumerate(encoded['offset_mapping'])if b>value_start and a<value_end]
    context_sha=hashlib.sha256(raw['input'].strip().encode()).hexdigest();query_key=f"{row['example_id']}:{person[1]}"
    query_start=text.rfind(raw['question'].strip());query_tokens=[i for i,(a,b)in enumerate(encoded['offset_mapping'])if b>query_start]
    end=support[-1]+1
    if prompt[:end]!=list(original.prompt.token_ids[:end]):raise ValueError('Cue retokenization changes evidence prefix')
    gap=len(prompt)-end
    metadata={'split':split,'family_id':context_sha,'query_key':query_key,'query_person':person[1],
        'bindings':{query_key:answer},'raw_index':index,'task':'qa1','answer_kind':'location',
        'answerable':True,'abstention_response':'no answer','support_sentence':last[0],'support_token_span':[support[0],end],
        'fact_token_spans':[[value[0],value[-1]+1]],'query_start_token':query_tokens[0],
        'verified_gap_tokens':gap,'evidence_end_to_prompt_tokens':gap,'beyond_kv128':gap>128,
        'answer_token_count':len(answer_ids),'official_prompt_token_count':len(original.prompt.token_ids),
        'prompt_adaptation':'Canonical full-text encoding of official text plus newline Answer:; boundary BPE may merge',
        'identity_note':'query_key is episode-namespaced bookkeeping; actual person and prompt text unchanged',
        'target_format':'Leading-space gold location only, then EOS; official rubric also permits sentence responses'}
    ids=prompt+answer_ids+[tokenizer.eos_token_id]
    return row|{'prompt':prompt_text,'group_id':context_sha,'answer':answer,'prompt_input_ids':prompt,'input_ids':ids,
        'labels':[-100]*len(prompt)+answer_ids+[tokenizer.eos_token_id],'metadata':metadata}


def build(tokenizer,raw_path,output):
    raw_path,output=Path(raw_path),Path(output)
    if output.exists():raise FileExistsError('Refusing to overwrite frozen benchmark training data')
    rows=json.loads(raw_path.read_text())
    if len(rows)!=100:raise ValueError('Expected pinned100-row qa1/1k source')
    splits={name:[render_row(rows[i],i,split,tokenizer)for i in indices]
            for name,split,indices in [('train','train',range(16,48)),('dev','val',range(16)),('fresh','fresh',range(48,64))]}
    seen_ids=set();seen_contexts=set()
    for name,records in splits.items():
        ids={r['example_id']for r in records};contexts={r['metadata']['family_id']for r in records}
        if len(ids)!=len(records)or len(contexts)!=len(records)or ids&seen_ids or contexts&seen_contexts:
            raise ValueError('Split IDs or raw context families overlap')
        seen_ids|=ids;seen_contexts|=contexts
    output.mkdir(parents=True)
    manifest={'generator_version':'binding-learnability-v1','design_version':'babilong-qa1-adaptation-v2',
        'generator_sha256':file_sha256(Path(__file__)),'config':{'kv_window':128},'files':{},
        'tokenizer_backend':json.loads(tokenizer.backend_tokenizer.to_str()),'special_tokens':tokenizer.special_tokens_map,
        'source':{'dataset':'RMT-team/babilong','revision':BABILONG_REVISION,'file':'data/qa1/1k.json','sha256':file_sha256(raw_path),'rows':100},
        'tokenizer_revision':MODEL_REVISION,'split_indices':{'train':[16,48],'dev':[0,16],'fresh':[48,64]},
        'evaluation_scope':'Previously inspected dev; fresh held-out IDs not selected by outcome; benchmark adaptation not zero-shot transfer'}
    for name,records in [('train',splits['train']),('val',splits['dev'])]:
        path=output/f'{name}.jsonl';path.write_text(''.join(json.dumps(r)+'\n'for r in records));manifest['files'][name]={'rows':len(records),'sha256':file_sha256(path)}
    cohorts={'dev':splits['dev'],'fresh':splits['fresh']};atomic_json(output/'cohorts.json',cohorts)
    manifest['files']['cohorts']={'rows':32,'sha256':file_sha256(output/'cohorts.json')}
    atomic_json(output/'manifest.json',manifest)
    return manifest
