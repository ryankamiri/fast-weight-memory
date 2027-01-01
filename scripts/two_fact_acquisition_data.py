"""Tiny, complete two-fact families for a bounded acquisition experiment."""
import json
from pathlib import Path
from evaluation.storage import atomic_json, file_sha256
from scripts.ruler_word_recovery_data import VALUES, render as render_single


def render(tokenizer, keys, values, order, query, family, variant, split):
    prefix = 'Special magic words are hidden within the following text. Memorize which word belongs to each record.\n'
    facts = ''.join(f'One of the special magic words for {keys[i]} is: {values[i]}.\n' for i in order)
    question = f'\nWhat is the special magic word for {keys[query]} mentioned in the provided text? The special magic word for {keys[query]} mentioned in the provided text is'
    filler = 'The passage describes a quiet room. A person sits beside the table and opens a book. Nothing else happens.'
    fill_ids = tokenizer.encode((filler+' ')*100, add_special_tokens=False)
    starts = [len(prefix)+facts.index(': '+v)+2 for v in values]
    for count in range(140, 180):
        body = prefix+facts+tokenizer.decode(fill_ids[:count])
        encoded = tokenizer(body+question, add_special_tokens=False, return_offsets_mapping=True)
        offsets, ids = encoded['offset_mapping'], encoded['input_ids']
        spans = [[i for i,(a,b) in enumerate(offsets) if a < start+len(value) and b > start]
                 for start,value in zip(starts,values)]
        qstart = next(i for i,(a,b) in enumerate(offsets) if b > len(body))
        if qstart-max(s[-1] for s in spans)-1 == 160:
            break
    else:
        raise ValueError('Could not make exact eviction gap')
    answer = values[query]
    target = tokenizer.encode(' '+answer, add_special_tokens=False)+[tokenizer.eos_token_id]
    if len(target)!=2 or any(len(s)!=1 for s in spans):
        raise ValueError('Expected familiar single-token values')
    row = dict(example_id=f'{family}-{variant}', group_id=family, prompt=body+question,
               input=body+question, answer=answer, outputs=[answer],
               prompt_input_ids=ids, input_ids=ids+target, labels=[-100]*len(ids)+target,
               metadata=dict(split=split, family_id=family, bindings=dict(zip(keys,values)),
               query_key=keys[query], query_index=query, fact_order=list(order),
               assignment=list(values), query_start_token=qstart,
               fact_token_spans=[[s[0],s[-1]+1] for s in spans],
               verified_gap_tokens=160, beyond_kv128=True, answer_kind='words'))
    return row


def validate_families(rows, tokenizer):
    if len(rows)!=32 or len({r['example_id'] for r in rows})!=32:
        raise ValueError('Expected 32 unique episodes')
    for offset in range(0,32,8):
        family=rows[offset:offset+8]
        if len({r['group_id'] for r in family})!=1:
            raise ValueError('Effective batch splits a family')
        signatures={(tuple(r['metadata']['assignment']),tuple(r['metadata']['fact_order']),r['metadata']['query_index']) for r in family}
        if len(signatures)!=8 or len({len(r['input_ids']) for r in family})!=1:
            raise ValueError('Unbalanced family or unequal token lengths')
        for r in family:
            m=r['metadata']
            assert r['answer']==m['bindings'][m['query_key']]
            assert min(m['query_start_token']-b for a,b in m['fact_token_spans'])==160
            assert tokenizer.encode(r['prompt'],add_special_tokens=False)==r['prompt_input_ids']
            assert len(r['input_ids'])<512
        for i in range(0,8,2):
            a,b=family[i:i+2]
            qa=a['metadata']['query_start_token'];qb=b['metadata']['query_start_token']
            assert a['prompt_input_ids'][:qa]==b['prompt_input_ids'][:qb]
            assert a['answer']!=b['answer']


def build(tokenizer, output):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    rows={}
    manifest=dict(generator_version='binding-learnability-v1',design_version='b16-two-fact-acquisition-v1',
                  config={'kv_window':128},tokenizer_backend=json.loads(tokenizer.backend_tokenizer.to_str()),
                  special_tokens=tokenizer.special_tokens_map,files={},seed=42)
    for split in ('train','val'):
        rows[split]=[]
        for f in range(4):
            keys=[f'RECORD{split.upper()}{f}{suffix}' for suffix in ('A','B')]
            values=VALUES[2*f:2*f+2]
            family=f'twofact-{split}-{f}'
            for assignment in (values,values[::-1]):
                for order in ((0,1),(1,0)):
                    for query in (0,1):
                        rows[split].append(render(tokenizer,keys,assignment,order,query,family,len(rows[split])%8,split))
        validate_families(rows[split],tokenizer)
        p=output/f'{split}.jsonl'
        p.write_text(''.join(json.dumps(r)+'\n' for r in rows[split]))
        manifest['files'][split]={'rows':32,'sha256':file_sha256(p)}
    regression=[]
    for f in range(4):
        for v in range(4):
            regression.append(render_single(tokenizer,f'REGRESSION{f}',VALUES[(f*4+v)%8],
                'A person walks through a quiet room. Nothing else happens.',f'single-regression-{f}',v,'regression'))
    p=output/'regression.json'
    atomic_json(p,regression)
    manifest['regression_sha256']=file_sha256(p)
    atomic_json(output/'manifest.json',manifest)
    return rows
