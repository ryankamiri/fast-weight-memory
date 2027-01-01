"""Diagnostic value-inventory intervention on frozen native RULER prompts."""

from collections import Counter
import copy
import json
from pathlib import Path

from evaluation.storage import atomic_json, file_sha256
from scripts.external_retrieval_panel_data import evidence_distance
from scripts.ruler_numeric_data import numeric_digit_width


def build(tokenizer, source, parent_dataset, parent_metadata, output):
    source, parent_dataset, parent_metadata, output = map(Path, (source, parent_dataset, parent_metadata, output))
    if output.exists():
        raise FileExistsError('Destination is immutable')
    manifest = json.loads((source / 'manifest.json').read_text())
    parent_manifest = json.loads((parent_dataset / 'manifest.json').read_text())
    parent = json.loads(parent_metadata.read_text())
    if (manifest['design_version'] != 'ruler-benchmark-native-v1'
            or parent_manifest['design_version'] != 'ruler-numeric-counterbalanced-v1'
            or numeric_digit_width(parent_dataset, parent_manifest) != 7 or parent['progress']['step'] != 256):
        raise ValueError('Expected native dataset and direct seven-digit step256 parent')
    if not parent['training_config']['training'].get('initialize_from_checkpoint', '').endswith('broader-component-step1920'):
        raise ValueError('Expected direct word-step1920 ancestry, not numeric warm start')
    if json.loads(tokenizer.backend_tokenizer.to_str()) != manifest['tokenizer_backend']:
        raise ValueError('Tokenizer differs from frozen source')
    def read_rows(directory, name, expected_hash):
        path = directory / (name + '.jsonl')
        if file_sha256(path) != expected_hash:
            raise ValueError('Frozen input changed: ' + name)
        return [json.loads(line) for line in path.read_text().splitlines()]
    parent_rows = read_rows(parent_dataset, 'train', parent_manifest['files']['train']['sha256'])
    if len(parent_rows) != 64:
        raise ValueError('Expected64 original parent training rows')
    excluded = {row['answer'] for row in parent_rows}
    rows = {s: read_rows(source, s, manifest['files'][s]['sha256']) for s in ('train', 'val')}
    if [len(rows[s]) for s in ('train', 'val')] != [512,128]:
        raise ValueError('Expected native512 train and128 validation rows')
    inventory = list(dict.fromkeys(r['answer'] for r in rows['train'] if r['answer'] not in excluded))[:8]
    if len(inventory) != 8:
        raise ValueError('Cannot choose8 train-derived values absent from parent')
    selected = [i for i, r in enumerate(rows['val']) if r['metadata']['verified_gap_tokens'] > 128][:32]
    if len(selected) != 32:
        raise ValueError('Need32 fully evicted validation rows')
    # Preserve row order while balancing the selected evaluation slice and remaining validation.
    val_order = selected + [i for i in range(128) if i not in selected]
    val_values = {index: inventory[j % 8] for j,index in enumerate(val_order)}
    transformed, assignments, prompts = {}, set(), set()
    for split in ('train', 'val'):
        transformed[split] = []
        for i, original in enumerate(rows[split]):
            value = inventory[i % 8] if split == 'train' else val_values[i]
            row = remap(tokenizer, original, value)
            key = row['metadata']['query_key']
            if (key,value) in assignments or row['prompt'] in prompts:
                raise ValueError('Duplicate binding or prompt; no automatic resampling')
            assignments.add((key,value)); prompts.add(row['prompt'])
            transformed[split].append(row)
    bases = selected[:8]
    novel_values = list(dict.fromkeys(r['answer'] for r in rows['val'] if r['answer'] not in inventory and r['answer'] not in excluded))[:32]
    if len(novel_values) != 32:
        raise ValueError('Need32 novel validation-derived values')
    known, novel = [], []
    for family, index in enumerate(bases):
        original = rows['val'][index]
        for slot in range(4):
            position = family * 4 + slot
            identity = original['example_id'] + f'-counterfactual-{slot}'
            for cohort, value in ((known, inventory[position % 8]), (novel, novel_values[position])):
                row = remap(tokenizer, original, value)
                row.update(index=identity, example_id=identity, group_id=original['example_id'])
                row['metadata']['family_id'] = original['example_id']
                row['metadata']['counterfactual_slot'] = slot
                cohort.append(row)
    cohorts = {'train8':transformed['train'][:8], 'known32':known, 'novel32':novel}
    output.mkdir(parents=True)
    result = copy.deepcopy(manifest)
    result.update(design_version='ruler-native-limited-inventory-v1', counts={'train':512,'val':128}, files={},
                  inventory=inventory, inventory_counts={s:dict(Counter(r['answer'] for r in transformed[s])) for s in transformed},
                  parent_metadata_sha256=file_sha256(parent_metadata), parent_manifest_sha256=file_sha256(parent_dataset/'manifest.json'),
                  source_manifest_sha256=file_sha256(source/'manifest.json'),
                  generator_sha256=file_sha256(Path(__file__)), sealed_test='Never opened or copied',
                  provenance={'source':str(source), 'parent_dataset':str(parent_dataset), 'parent_metadata':str(parent_metadata)},
                  interpretation='Modified RULER value-inventory diagnostic; familiar answer classification versus novel value copying, not standard benchmark accuracy or isolated pretraining rarity.',
                  evaluation_indices=bases, novel_value_source_indices=[next(i for i,r in enumerate(rows['val']) if r['answer']==v) for v in novel_values],
                  evaluation_design='8 evicted validation keys x4 assignments; known8 balanced4 each, novel32 validation-derived; same IDs across paired panels; not original benchmark rows')
    result['partitions'] = {s: result['partitions'][s] for s in ('train','val')}
    for split, items in transformed.items():
        path = output / (split+'.jsonl')
        path.write_text(''.join(json.dumps(r)+'\n' for r in items))
        result['files'][split] = {'rows':len(items),'sha256':file_sha256(path)}
    atomic_json(output/'cohorts.json',cohorts)
    result['cohorts_sha256'] = file_sha256(output/'cohorts.json')
    atomic_json(output/'manifest.json', result)
    return result


def remap(tokenizer, original, value):
    row = copy.deepcopy(original)
    old = original['answer']
    if row['input'].count(old) != 1:
        raise ValueError('Value occurrence is ambiguous; no resampling')
    row['input'] = row['input'].replace(old, value)
    row['outputs'], row['answer'] = [value], value
    row['prompt'] = row['input'] + row.get('answer_prefix', '')
    ids = tokenizer.encode(row['prompt'], add_special_tokens=False)
    distance = evidence_distance(row, tokenizer, 'ruler')
    old_span = original['metadata']['fact_token_spans'][0]
    span = distance['support_span']['token']
    if (span != old_span or len(ids) != len(original['prompt_input_ids'])
            or ids[:span[0]] != original['prompt_input_ids'][:span[0]]
            or ids[span[1]:] != original['prompt_input_ids'][span[1]:]
            or distance['evidence_end_to_query_tokens'] != original['metadata']['verified_gap_tokens']):
        raise ValueError('Intervention changed tokens outside value or its position')
    answer = tokenizer.encode(' ' + value, add_special_tokens=False) + [tokenizer.eos_token_id]
    if len(answer) != len(original['input_ids']) - len(original['prompt_input_ids']):
        raise ValueError('Answer length changed')
    row.update(prompt_input_ids=ids, input_ids=ids+answer, labels=[-100]*len(ids)+answer)
    row['metadata']['bindings'] = {row['metadata']['query_key']: value}
    row['metadata']['original_answer'] = old
    row['metadata']['intervention'] = 'limited eight-value inventory'
    return row
