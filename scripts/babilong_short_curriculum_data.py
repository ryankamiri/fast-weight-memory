"""Gold-independent shortened BABILong contexts, with original full-context holdouts."""
import copy
import json
from pathlib import Path
import re

from evaluation.shared.benchmarks import BabilongBenchmark
from evaluation.storage import atomic_json,file_sha256
from scripts.babilong_adaptation_dataset import render_row

MOTION=re.compile(r'\b(?P<person>[A-Z][a-z]+) (?:went|journeyed|travelled|traveled|moved) (?:back )?to the (?P<location>bathroom|bedroom|garden|hallway|kitchen|office)\.')
LOCATIONS={'bathroom','bedroom','garden','hallway','kitchen','office'}


def latest_locations(text):
    return {m['person']:m['location']for m in MOTION.finditer(text)}


def shorten_context(context,question,tokenizer,minimum=384,maximum=448,minimum_gap=128):
    moves=list(MOTION.finditer(context))
    if not moves:raise ValueError('No explicit person-location facts')
    facts=' '.join(m[0]for m in moves)
    names={m['person'].lower()for m in moves}
    without=MOTION.sub(' ',context)
    sentences=re.split(r'(?<=[.!?])\s+',re.sub(r'\s+',' ',without).strip())
    neutral=[s for s in sentences if s and not (set(re.findall(r'\b\w+\b',s.lower()))&(names|LOCATIONS))]
    words=' '.join(neutral).split()
    if not words:raise ValueError('No gold-independent neutral filler available')
    benchmark=BabilongBenchmark('qa1')
    for count in range(1,513):
        filler=' '.join(words[i%len(words)]for i in range(count))
        shortened=facts+'\n'+filler
        text=benchmark.prompts.get_formatted_input(shortened,question,**benchmark.prompts.DEFAULT_PROMPTS['qa1'])+'\nAnswer:'
        encoded=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
        if len(encoded['input_ids'])>maximum:break
        end=text.index(shortened)+len(facts)
        support_end=max(i+1 for i,(a,b)in enumerate(encoded['offset_mapping'])if b>0 and a<end)
        gap=len(encoded['input_ids'])-support_end
        if len(encoded['input_ids'])>=minimum and gap>minimum_gap:
            if [m[0]for m in MOTION.finditer(shortened)]!=[m[0]for m in moves]:
                raise ValueError('Motion facts/order changed')
            if latest_locations(shortened)!=latest_locations(context):raise ValueError('A person final location changed')
            return shortened,{'all_motion_sentences':len(moves),'latest_locations':latest_locations(context),
                'last_fact_to_prompt_tokens':gap,'short_prompt_tokens':len(encoded['input_ids']),
                'neutral_words_used':count,'neutral_source_words':len(words)}
    raise ValueError('Cannot preserve all facts with prompt384–448 and every fact beyondKV128; no filtering allowed')


def build(tokenizer,source,output):
    source,output=Path(source),Path(output)
    if output.exists():raise FileExistsError('Frozen curriculum already exists')
    manifest=json.loads((source/'manifest.json').read_text())
    if manifest['design_version']!='babilong-qa1-adaptation-v2':raise ValueError('Expected canonical v2 source')
    for name,entry in manifest['files'].items():
        filename=name+('.jsonl'if name in ('train','val')else '.json')
        if file_sha256(source/filename)!=entry['sha256']:raise ValueError('Source file changed')
    original_train=[json.loads(line)for line in (source/'train.jsonl').read_text().splitlines()]
    original_cohorts=json.loads((source/'cohorts.json').read_text())
    if len(original_train)!=32 or {k:len(v)for k,v in original_cohorts.items()}!={'dev':16,'fresh':16}:raise ValueError('Wrong source counts')
    all_checks=[]
    def short(rows,split):
        records=[]
        for old in rows:
            context,check=shorten_context(old['input'],old['question'],tokenizer)
            raw={k:old[k]for k in ('input','question','target')};raw['input']=context
            new=render_row(raw,old['metadata']['raw_index'],split,tokenizer)
            if new['answer']!=old['answer'] or new['example_id']!=old['example_id']:raise ValueError('Identity/gold changed')
            if not new['metadata']['beyond_kv128']:raise ValueError('Queried support remains attention-visible')
            new['metadata'].update(curriculum='all-motion-facts-then-neutral-filler',original_family_id=old['metadata']['family_id'],
                original_prompt_tokens=len(old['prompt_input_ids']),**check)
            records.append(new);all_checks.append({'example_id':new['example_id'],'split':split,**check})
        return records
    train=short(original_train,'train');short_dev=short(original_cohorts['dev'],'val')
    if len({r['metadata']['family_id']for r in train+short_dev})!=48:
        raise ValueError('Shortened context identities collide; do not silently accept leakage')
    cohorts={'short_dev':short_dev,**copy.deepcopy(original_cohorts)}
    output.mkdir(parents=True)
    new_manifest=copy.deepcopy(manifest);new_manifest.update(design_version='babilong-short-curriculum-v1',
        generator_sha256=file_sha256(Path(__file__)),parent_dataset_manifest_sha256=file_sha256(source/'manifest.json'),files={},
        design={'parent_step':1920,'updates':128,'batch_size':4,'presentations':512,'epochs':16,
                'prompt_range':[384,448],'required_last_fact_gap_gt':128,'fact_selection':'All person-location motion statements, independent of query/gold',
                'filler':'Gold-independent natural sentences from same context after all motion facts',
                'coverage_failure':'Fail whole build if any train/dev cannot preserve all facts and satisfy bounds; no sample filtering',
                'full_eval':'dev/fresh copied exactly from canonical v2; short_dev is a separate adapted curriculum panel'})
    for name,rows in [('train',train),('val',short_dev)]:
        path=output/f'{name}.jsonl';path.write_text(''.join(json.dumps(r)+'\n'for r in rows));new_manifest['files'][name]={'rows':len(rows),'sha256':file_sha256(path)}
    for name,value in [('cohorts',cohorts),('coverage',all_checks)]:
        path=output/f'{name}.json';atomic_json(path,value);new_manifest['files'][name]={'sha256':file_sha256(path)}
    atomic_json(output/'manifest.json',new_manifest)
    return new_manifest
