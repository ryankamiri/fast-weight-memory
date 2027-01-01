"""Matched RULER word-value diagnostics; use uv run --with wonderwords==2.2.0.

The pinned upstream niah generator samples sorted unique adjective-noun pairs.
Only that packaged word-list methodology is reused; no external checkout is required.
"""

from collections import Counter
import copy
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import random

from evaluation.storage import atomic_json, file_sha256
from scripts.external_retrieval_panel_data import evidence_distance, RULER_REVISION


def official_words(count, excluded, seed):
    import wonderwords
    if version('wonderwords') != '2.2.0':
        raise ValueError('Require pinned wonderwords2.2.0')
    nouns = wonderwords.random_word._get_words_from_text_file('nounlist.txt')
    adjectives = wonderwords.random_word._get_words_from_text_file('adjectivelist.txt')
    # Exact upstream support and uniform without-replacement sampling for split safety.
    words = sorted({f'{a}-{n}' for a in adjectives for n in nouns} - set(excluded))
    sampled = random.Random(seed).sample(words, count)
    noun_set, adjective_set = set(nouns), set(adjectives)
    provenance = {'wonderwords_version':'2.2.0', 'ruler_revision':RULER_REVISION,
                  'method':'sorted unique adjective-noun product, random.sample without replacement',
                  'seed':seed, 'eligible_unique_values':len(words),
                  'adjective_count':len(set(adjectives)), 'noun_count':len(set(nouns)),
                  'cartesian_product_size':len(set(adjectives))*len(set(nouns)),
                  'sampled_components':{v:[[a,v[len(a)+1:]] for a in adjective_set if v.startswith(a+'-') and v[len(a)+1:] in noun_set] for v in sampled},
                  'noun_list_sha256':hashlib.sha256(json.dumps(nouns).encode()).hexdigest(),
                  'adjective_list_sha256':hashlib.sha256(json.dumps(adjectives).encode()).hexdigest()}
    return sampled, provenance


def transform(tokenizer, original, value, word_template):
    row = copy.deepcopy(original)
    old = original['answer']
    if row['input'].count(old) != 1:
        raise ValueError('Ambiguous fact occurrence')
    row['input'] = row['input'].replace(old,value)
    if word_template:
        for field in ('input','answer_prefix'):
            row[field] = row.get(field,'').replace('special magic numbers','special magic words').replace('special magic number','special magic word').replace('about the number afterwards','about the word afterwards')
    row.update(answer=value, outputs=[value])
    row['prompt'] = row['input'] + row.get('answer_prefix','')
    ids = tokenizer.encode(row['prompt'],add_special_tokens=False)
    labels = tokenizer.encode(' '+value,add_special_tokens=False)+[tokenizer.eos_token_id]
    if len(ids)+128>1024 or len(ids)+len(labels)>1024:
        raise ValueError('Word intervention exceeds1K reserved budget; no truncation/resampling')
    distance = evidence_distance(row,tokenizer,'ruler')
    span = distance['support_span']['token']
    if row['input'].count(value)!=1:
        raise ValueError('Word value overlaps key or filler')
    key=row['metadata']['query_key']
    row.update(prompt_input_ids=ids,input_ids=ids+labels,labels=[-100]*len(ids)+labels)
    row['metadata'].update(bindings={key:value},answer_kind='words',verified_gap_tokens=distance['evidence_end_to_query_tokens'],
                           beyond_kv128=distance['beyond_kv128'],fact_token_spans=[span],value_token_span=span,
                           source_answer=old,source_prompt_tokens=len(original['prompt_input_ids']),
                           prompt_token_delta=len(ids)-len(original['prompt_input_ids']),
                           gap_delta=distance['evidence_end_to_query_tokens']-original['metadata']['verified_gap_tokens'],
                           native_prompt_token_delta=len(ids)-original['metadata'].get('source_prompt_tokens',len(original['prompt_input_ids'])),
                           query_c8_phase=len(ids)%8,source_query_c8_phase=len(original['prompt_input_ids'])%8,
                           intervention='official word-value template and value substitution; no padding')
    return row


def load_source(source):
    source=Path(source);manifest=json.loads((source/'manifest.json').read_text());rows={}
    for split,count in (('train',512),('val',128)):
        path=source/(split+'.jsonl')
        if file_sha256(path)!=manifest['files'][split]['sha256']:
            raise ValueError('Frozen source changed')
        rows[split]=[json.loads(line)for line in path.read_text().splitlines()]
        if len(rows[split])!=count:raise ValueError('Wrong native cohort size')
    return manifest,rows


def write(output, manifest, rows, cohorts, provenance, parent_metadata, word_parent, design):
    output=Path(output)
    if output.exists():raise FileExistsError('Destination immutable')
    parent=json.loads(Path(parent_metadata).read_text())
    if parent['progress']['step']!=256 or not parent['training_config']['training']['initialize_from_checkpoint'].endswith('broader-component-step1920'):
        raise ValueError('Require direct256 parent descended from word1920')
    word_parent=Path(word_parent)
    wm=json.loads((word_parent/'manifest.json').read_text())
    if file_sha256(word_parent/'train.jsonl')!=wm['files']['train']['sha256']:raise ValueError('Word ancestry changed')
    historical=[json.loads(l)['answer']for l in(word_parent/'train.jsonl').read_text().splitlines()]
    old_values=set(historical);components={w for value in old_values for w in value.replace('-',' ').split()}
    result=copy.deepcopy(manifest)
    result.update(design_version=design,answer_kind='words',files={},counts={'train':512,'val':128},partitions={},
                  parent_metadata_sha256=file_sha256(Path(parent_metadata)),generator_sha256=file_sha256(Path(__file__)),
                  provenance=provenance,sealed_test='Never opened or copied',
                  interpretation='Matched modified RULER words diagnostic, not official numbers benchmark; token length and C8 phase may change, no padding.',
                  word_ancestry={'source':str(word_parent),'manifest_sha256':file_sha256(word_parent/'manifest.json'),
                                 'unique_whole_values':len(old_values),'unique_components':len(components),
                                 'scope':'Recorded word1920 training dataset; not pretraining frequency or exhaustive earlier ancestry'},
                  supervision='Leading space + complete variable-length word value + EOS; prompt masked')
    if 'inventory' in provenance:
        result['inventory'] = provenance['inventory']
    result.pop('digit_width',None)
    seen=set();keys=set()
    output.mkdir(parents=True)
    for split,items in rows.items():
        assignments={(r['metadata']['query_key'],r['answer'])for r in items}
        if assignments&seen:raise ValueError('Cross-split assignment overlap')
        seen|=assignments
        values={r['answer']for r in items}
        visibility=Counter()
        for r in items:
            a,b=r['metadata']['value_token_span'];edge=len(r['prompt_input_ids'])-128
            visibility['evicted' if b<=edge else 'visible' if a>=edge else 'partial']+=1
        component_pairs=[pair for value in values for pair in provenance.get('sampled_components',{}).get(value,[])]
        result['partitions'][split]={'unique_adjectives':len({a for a,n in component_pairs}),
            'unique_nouns':len({n for a,n in component_pairs}),
            'ambiguous_component_splits':sum(len(provenance.get('sampled_components',{}).get(v,[]))!=1 for v in values), 'rows':len(items),'visibility':dict(visibility),
            'prompt_lengths':dict(Counter(len(r['prompt_input_ids'])for r in items)),
            'answer_plus_eos_lengths':dict(Counter(len(r['input_ids'])-len(r['prompt_input_ids'])for r in items)),
            'prompt_deltas':dict(Counter(r['metadata']['prompt_token_delta']for r in items)),
            'gap_deltas':dict(Counter(r['metadata']['gap_delta']for r in items)),
            'c8_phase_changed':sum(r['metadata']['query_c8_phase']!=r['metadata']['source_query_c8_phase']for r in items),
            'unique_values':len(values),'historical_whole_value_matches':len({v.replace('-',' ')for v in values}&old_values),
            'historical_component_matches':sum(bool(set(v.replace('-',' ').split())&components)for v in values)}
        path=output/(split+'.jsonl');path.write_text(''.join(json.dumps(r)+'\n'for r in items))
        result['files'][split]={'rows':len(items),'sha256':file_sha256(path)}
    atomic_json(output/'cohorts.json',cohorts);result['cohorts_sha256']=file_sha256(output/'cohorts.json')
    atomic_json(output/'manifest.json',result)
    return result


def build(tokenizer, source, parent_metadata, word_parent, output, limited_output=None, numeric_inventory=None):
    manifest,original=load_source(source)
    if manifest['design_version']!='ruler-benchmark-native-v1':raise ValueError('Expected frozen native numeric source')
    if json.loads(tokenizer.backend_tokenizer.to_str())!=manifest['tokenizer_backend']:raise ValueError('Tokenizer mismatch')
    keys={r['metadata']['query_key']for values in original.values()for r in values}
    values,provenance=official_words(640,keys,2026122201)
    rows={s:[transform(tokenizer,r,values[offset+i],True)for i,r in enumerate(original[s])]for s,offset in [('train',0),('val',512)]}
    provenance.update(source_manifest_sha256=file_sha256(Path(source)/'manifest.json'),source=str(source))
    cohorts={'train8':rows['train'][:8],'val':rows['val']}
    fresh=write(output,manifest,rows,cohorts,provenance,parent_metadata,word_parent,'ruler-benchmark-native-words-v1')
    if limited_output is None:return fresh,None
    historical={json.loads(l)['answer'].replace(' ','-')for l in(Path(word_parent)/'train.jsonl').read_text().splitlines()}
    inventory=[r['answer']for r in rows['train']if r['answer']not in historical][:8]
    if len(inventory)!=8:raise ValueError('Need8 new inventory words')
    limited={s:[transform(tokenizer,r,inventory[i%8],False)for i,r in enumerate(items)]for s,items in rows.items()}
    numeric=json.loads((Path(numeric_inventory)/'manifest.json').read_text());bases=numeric['evaluation_indices']
    known,novel=[],[]
    for family,index in enumerate(bases):
        original_row=rows['val'][index]
        for slot in range(4):
            j=family*4+slot;identity=original_row['example_id']+f'-counterfactual-{slot}'
            for target,value in ((known,inventory[j%8]),(novel,rows['val'][j]['answer'])):
                r=transform(tokenizer,original_row,value,False)
                r.update(index=identity,example_id=identity,group_id=original_row['example_id'])
                r['metadata'].update(family_id=original_row['example_id'],counterfactual_slot=slot)
                if r['metadata']['value_token_span'][1]>len(r['prompt_input_ids'])-128:raise ValueError('Matched counterfactual no longer evicted')
                target.append(r)
    lc={'train8':limited['train'][:8],'known32':known,'novel32':novel}
    lp=dict(provenance,inventory=inventory,fresh_manifest_sha256=file_sha256(Path(output)/'manifest.json'),numeric_inventory_manifest_sha256=file_sha256(Path(numeric_inventory)/'manifest.json'),evaluation_indices=bases)
    lm=write(limited_output,manifest,limited,lc,lp,parent_metadata,word_parent,'ruler-native-limited-word-inventory-v1')
    return fresh,lm
