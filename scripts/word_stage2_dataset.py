"""Stage2 crossed word data with independently held filler/value/key axes."""
import copy
import json
from pathlib import Path

from evaluation.storage import atomic_json, file_sha256
from scripts.word_counterbalanced_dataset import normalized_filler, render_cell


def build_stage2(tokenizer, specification):
    spec = copy.deepcopy(specification)
    keys, values = spec['keys'], spec['values']
    new_keys, new_values = spec['new_keys'], spec['new_values']
    if (len(keys)!=4 or len(values)!=8 or len(new_keys)!=4 or len(new_values)!=4
            or len(spec['filler_sources'])!=8 or len(spec['new_filler_sources'])!=4
            or len(set(keys+new_keys))!=8 or len(set(values+new_values))!=12):
        raise ValueError('Expected4+4keys,8+4values,8+4fillers with disjoint held components')
    if len({len(tokenizer.encode(' '+v, add_special_tokens=False)) for v in values+new_values})!=1:
        raise ValueError('All training and held values must match answer-token length')
    fillers=[normalized_filler(tokenizer,t,keys[0],values[0]) for t in spec['filler_sources']]
    new_fillers=[normalized_filler(tokenizer,t,keys[0],values[0]) for t in spec['new_filler_sources']]
    if len(set(fillers+new_fillers))!=12 or any(v in t for v in values+new_values for t in fillers+new_fillers):
        raise ValueError('Fillers overlap or leak explicit answer strings')
    spec.update(fillers=fillers,new_fillers=new_fillers)
    train=[]; held=[]; cells={}
    for k,key in enumerate(keys):
        for f,filler in enumerate(fillers):
            split='train' if (k+f)%2==0 else 'held_combinations'
            block=[render_cell(tokenizer,key,value,filler,f'stage2-{split}-key{k}-filler{f}',
                               f'assignment{v}',split,'stage2') for v,value in enumerate(values)]
            for v,row in enumerate(block):
                row['metadata'].update(key_index=k,filler_index=f,value_index=v,
                                       assignment_block_size=8,physical_batch_size=4)
            cells[k,f]=block
            (train if split=='train' else held).extend(block)
    cohorts={'acquisition':[], 'held_combinations':[], 'new_filler':[], 'new_keys':[], 'new_values':[]}
    # Cover all8fillers and all8values in32cases; alternate complementary
    # value blocks so added values are not confounded with added fillers.
    for name, offset in (('acquisition',0),('held_combinations',1)):
        for k in range(4):
            for side in range(2):
                f=(k+offset)%4+side*4
                start=4*((k+side)%2)
                cohorts[name].extend(cells[k,f][start:start+4])
    for f,filler in enumerate(new_fillers):
        for v,value in enumerate(values):
            cohorts['new_filler'].append(render_cell(tokenizer,keys[f],value,filler,
                f'stage2-new-filler-{f}',f'assignment{v}','new_filler','stage2'))
    for k,key in enumerate(new_keys):
        for v,value in enumerate(values):
            cohorts['new_keys'].append(render_cell(tokenizer,key,value,fillers[k],
                f'stage2-new-key-{k}',f'assignment{v}','val','stage2'))
    selected_cells=[(k,f) for k in range(4) for f in [j for j in range(8) if (k+j)%2==0][:2]]
    for k,f in selected_cells:
        for v,value in enumerate(new_values):
            row=render_cell(tokenizer,keys[k],value,fillers[f],f'stage2-new-value-key{k}-filler{f}',
                            f'assignment{v}','new_values','stage2')
            row['metadata']['value_exposure']='absent-from-task-training'
            cohorts['new_values'].append(row)
    pretraining={'new_filler':[], 'gap384':[]}
    for k in range(2):
        long_text='\n'.join(spec['filler_sources'][j] for j in (k,k+4,(k+1)%4))
        long_filler=normalized_filler(tokenizer,long_text,keys[k],values[0],gap=384)
        for v,value in enumerate(values[:4]):
            pretraining['new_filler'].append(render_cell(tokenizer,keys[k],value,new_fillers[k],
                f'stage2-pre-new-filler-{k}',f'assignment{v}','pretraining','stage2'))
            pretraining['gap384'].append(render_cell(tokenizer,keys[k],value,long_filler,
                f'stage2-pre-gap384-{k}',f'assignment{v}','pretraining','stage2',gap=384))
    all_blocks=[train,held,*cohorts.values(),*pretraining.values()]
    for rows in all_blocks:
        groups={}
        for row in rows:
            md=row['metadata'];expected=384 if 'gap384' in row['group_id'] else 192
            if md['verified_gap_tokens']!=expected or expected<=128:
                raise ValueError('Wrong verified eviction distance')
            groups.setdefault(row['group_id'],[]).append(row)
        for block in groups.values():
            spans={tuple(r['metadata']['fact_token_spans'][0]) for r in block}
            if len(spans)!=1 or len({len(r['prompt_input_ids']) for r in block})!=1:
                raise ValueError('Fact/query length changed across assignments')
            a,b=next(iter(spans))
            if len({tuple(r['prompt_input_ids'][:a]+r['prompt_input_ids'][b:]) for r in block})!=1:
                raise ValueError('Outside-fact tokens vary within a family')
    training_prompts={tuple(r['prompt_input_ids']) for r in train}
    for name,rows in cohorts.items():
        if len(rows)!=32 or len({r['example_id'] for r in rows})!=32:
            raise ValueError('Every final cohort requires32unique examples')
        if name!='acquisition' and any(tuple(r['prompt_input_ids']) in training_prompts for r in rows):
            raise ValueError('Held cohort overlaps training prompts')
    spec.update(train_rows=128,held_combination_rows=128,final_cohort_rows=32,
                family_block_size=8,physical_batch_size=4,updates=256,epochs=8,presentations=1024,
                cohort_scope='Known-component combinations versus independent new-filler/key/value panels',
                long_gap_probe='Concatenated frozen natural snippets; longer gap and added text, not a pure positional intervention')
    return {'train':train,'val':cohorts['new_keys'],'held_combinations':held,
            'cohorts':cohorts,'pretraining':pretraining},spec


def write_stage2(tokenizer,splits,specification,output):
    output=Path(output)
    if output.exists():
        raise FileExistsError('Do not overwrite frozen stage2 data')
    output.mkdir(parents=True)
    atomic_json(output/'specification.json',specification)
    manifest={'generator_version':'binding-learnability-v1','design_version':'word-stage2-v1',
              'generator_sha256':file_sha256(Path(__file__)),'config':{'kv_window':128},'files':{},
              'tokenizer_backend':json.loads(tokenizer.backend_tokenizer.to_str()),
              'special_tokens':tokenizer.special_tokens_map,'design':specification}
    for split in ('train','val','held_combinations'):
        path=output/f'{split}.jsonl';rows=splits[split]
        path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        manifest['files'][split]={'sha256':file_sha256(path),'rows':len(rows)}
    for name in ('cohorts','pretraining'):
        path=output/f'{name}.json';atomic_json(path,splits[name])
        manifest['files'][name]={'sha256':file_sha256(path),'rows':sum(map(len,splits[name].values()))}
    atomic_json(output/'manifest.json',manifest)
