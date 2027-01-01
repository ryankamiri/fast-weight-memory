"""Balanced component coverage with fixed held combinations and stage2 replay."""
import copy
from collections import Counter
import json
from pathlib import Path

from evaluation.storage import atomic_json, file_sha256
from scripts.word_counterbalanced_dataset import render_cell

FIRST = ('bronze','coral','green','cedar','distant','ancient','crimson',
         'gentle','silver','quiet','bright','golden')
SECOND = ('candle','star','castle','maple','basket','bell','lantern','stone',
          'river','garden','forest','cloud')


def matching(excluded):
    owners = {}
    def augment(i, seen):
        for j in range(12):
            if j in seen or f'{FIRST[i]} {SECOND[j]}' in excluded:
                continue
            seen.add(j)
            if j not in owners or augment(owners[j], seen):
                owners[j] = i
                return True
        return False
    for i in range(12):
        if not augment(i, set()):
            raise ValueError('No balanced matching remains after exclusion')
    return [f'{FIRST[i]} {SECOND[j]}' for j,i in sorted(owners.items(), key=lambda p:p[1])]


def value_graph(ancestors, old_held):
    excluded = set(ancestors) | set(old_held)
    available=[f'{a} {b}' for a in FIRST for b in SECOND if f'{a} {b}' not in excluded]
    held=[]
    for a in sorted(FIRST,key=lambda a:sum(v.split()[0]==a for v in available)):
        counts=Counter(v.split()[1] for v in held)
        choices=sorted((v for v in available if v.split()[0]==a),key=lambda v:(counts[v.split()[1]],v))
        if not choices:raise ValueError('First component has no clean held pairing')
        held.append(choices[0])
    for b in SECOND:
        if any(v.split()[1]==b for v in held):continue
        counts=Counter(v.split()[0] for v in held)
        choices=sorted((v for v in available if v.split()[1]==b),key=lambda v:(counts[v.split()[0]],v))
        if not choices:raise ValueError('Second component has no clean held pairing')
        held.append(choices[0])
    while len(held) < 32:
        first_counts=Counter(v.split()[0] for v in held)
        second_counts=Counter(v.split()[1] for v in held)
        candidates=[f'{a} {b}' for a in FIRST for b in SECOND
                    if f'{a} {b}' not in excluded | set(held)
                    and first_counts[a]<6 and second_counts[b]<6]
        if not candidates:
            raise ValueError('Insufficient balanced ancestry-clean holdouts')
        candidates.sort(key=lambda v:(first_counts[v.split()[0]]+second_counts[v.split()[1]],
                                     max(first_counts[v.split()[0]],second_counts[v.split()[1]]),v))
        held.append(candidates[0])
    if len(held) != 32:
        raise ValueError('Insufficient ancestry-clean held combinations')
    train = []
    for _ in range(4):
        train += matching(set(held) | set(old_held) | set(train))
    return train, held


def build(tokenizer, stage2, recombination, output, additional_training=()):
    stage2,recombination,output = map(Path,(stage2,recombination,output))
    if output.exists():
        raise FileExistsError('Refusing to overwrite frozen dataset')
    spec = json.loads((stage2/'specification.json').read_text())
    old = json.loads((stage2/'cohorts.json').read_text())
    ancestry = json.loads((recombination/'ancestry.json').read_text())
    recomb = json.loads((recombination/'cohorts.json').read_text())['recombined_values']
    for source in ancestry['sources']:
        if file_sha256(Path(source['path'])) != source['sha256']:
            raise ValueError('Ancestry source changed')
    ancestor_values=set(ancestry['unique_task_answers'])
    for source in additional_training:
        source=Path(source)
        ancestor_values.update(json.loads(line)['answer'] for line in source.read_text().splitlines())
        ancestry['sources'].append({'path':str(source.resolve()),'sha256':file_sha256(source)})
    ancestry['unique_task_answers']=sorted(ancestor_values)
    values,held = value_graph(ancestor_values, {r['answer'] for r in recomb})
    for value in values+held:
        a,b=value.split();ids=tokenizer.encode(' '+value,add_special_tokens=False)
        if len(ids)!=2 or ids!=tokenizer.encode(' '+a,add_special_tokens=False)+tokenizer.encode(' '+b,add_special_tokens=False):
            raise ValueError('Component identities or length changed')
    def render(value,k,f,label,variant,key=None,filler=None,split='train'):
        row=render_cell(tokenizer,key or spec['keys'][k],value,filler or spec['fillers'][f],
                        f'broader-{label}-key{k}-filler{f}',variant,split,'broader-components')
        row['metadata'].update(component_condition=label)
        return row
    crossed=[]
    for k in range(4):
        crossed.extend(render(v,k,k,'crossed',f'value{i}') for i,v in enumerate(values))
    replay=[]
    for k in range(4):
        for side in range(2):
            replay.extend(render(v,k,k+4*side,'replay',f'value{i}') for i,v in enumerate(spec['values']))
    train=[]
    for batch in range(16):
        train.extend(crossed[batch*12:(batch+1)*12]);train.extend(replay[batch*4:(batch+1)*4])
    cohorts={
        'acquisition':[copy.deepcopy(crossed[(i%4)*48+i]) for i in range(32)],
        'held_combinations':[render(v,i%4,i%4,'held',f'value{i}',split='held_combinations') for i,v in enumerate(held)],
        'new_keys':[render(values[i],i%4,i%4,'new-key',f'value{i}',key=f'BROADFRESHKEY{i%4}',split='val')for i in range(16)],
        'new_filler':[render(values[i],i%4,i%4,'new-filler',f'value{i}',filler=spec['new_fillers'][i%4],split='new_filler')for i in range(16)],
        'regression':[],
        'new_values':copy.deepcopy(old['new_values'][:16]),
        'old_recombinations':copy.deepcopy(recomb),
    }
    for value in spec['values']:
        cohorts['regression'].extend(copy.deepcopy([r for r in old['acquisition']if r['answer']==value][:2]))
    baseline={k:copy.deepcopy(cohorts[k])for k in ['held_combinations','regression']}
    groups={}
    for row in train:
        groups.setdefault(row['group_id'],[]).append(row)
    for rows in groups.values():
        spans={tuple(r['metadata']['fact_token_spans'][0])for r in rows}
        if len(spans)!=1:raise ValueError('Fact spans differ')
        a,b=next(iter(spans))
        if len({tuple(r['prompt_input_ids'][:a]+r['prompt_input_ids'][b:])for r in rows})!=1:
            raise ValueError('Outside-fact tokens changed')
    for rows in [train,*cohorts.values()]:
        if len({r['example_id'] for r in rows})!=len(rows):raise ValueError('Duplicate IDs')
        if any(r['metadata']['verified_gap_tokens']!=192 for r in rows):raise ValueError('Wrong eviction gap')
    if {r['answer']for r in cohorts['new_values']} & {r['answer']for r in train}:
        raise ValueError('Lexical new-values leaked')
    if len(train)!=256 or sum(map(len,cohorts.values()))!=160 or len(cohorts['regression'])!=16:
        raise ValueError('Unexpected cohort counts')
    specification={'first':FIRST,'second':SECOND,'training_values':values,'held_values':held,
        'parent_step':1408,'additional_updates':512,'train_rows':256,'presentations':2048,'epochs':8,
        'batch_policy':'Three crossed B4 batches then one replay B4; no mixed-context B4',
        'selection':'Deterministic maximum matchings, no success filtering; all components four training partners',
        'holdout_scope':'32 novel component combinations, separate from prior eight phrases/32 questions; uneven component marginals forced by ancestry exclusions',
        'new_lexical_components':{'first':FIRST[7:],'second':SECOND[8:]}}
    output.mkdir(parents=True)
    manifest=copy.deepcopy(json.loads((stage2/'manifest.json').read_text()));manifest.update(design_version='broader-components-v1',files={})
    for name,rows in [('train',train),('val',cohorts['new_keys'])]:
        path=output/f'{name}.jsonl';path.write_text(''.join(json.dumps(r)+'\n'for r in rows));manifest['files'][name]={'rows':len(rows),'sha256':file_sha256(path)}
    for name,data in [('cohorts',cohorts),('baseline',baseline),('ancestry',ancestry),('specification',specification)]:
        path=output/f'{name}.json';atomic_json(path,data);manifest['files'][name]={'sha256':file_sha256(path)}
    atomic_json(output/'manifest.json',manifest)
    return manifest
