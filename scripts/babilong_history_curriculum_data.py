"""Separate qa1 association acquisition, state updates and query selection."""
import copy
import json
import random
from pathlib import Path

from evaluation.storage import atomic_json, file_sha256
from scripts.babilong_adaptation_dataset import render_row
from scripts.babilong_short_curriculum_data import MOTION, shorten_context


def build(tokenizer, source, output, mode='single-event', training_order='family', seed=20261202):
    if training_order not in ('family', 'mixed'):
        raise ValueError('Unknown training order')
    expected_counts = {'single-event': 1, 'queried-history': 2, 'final-locations': 3, 'two-person': 2}
    if mode not in expected_counts:
        raise ValueError('Unknown history curriculum mode')
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads((source / 'manifest.json').read_text())
    if manifest['design_version'] != 'babilong-counterbalanced-v1':
        raise ValueError('Expected frozen counterbalanced histories')
    for name, info in manifest['files'].items():
        suffix = '.jsonl' if name in ('train', 'val', 'test', 'expansion') else '.json'
        if file_sha256(source / (name + suffix)) != info['sha256']:
            raise ValueError('Source dataset changed')
    splits = {}
    for split in ['train', 'val']:
        rows = [json.loads(line) for line in (source / f'{split}.jsonl').read_text().splitlines()]
        family_people = {}
        for row in rows:
            family_people.setdefault(row['group_id'], set()).add(row['metadata']['query_person'])
        if mode == 'two-person' and any(len(people) != 2 for people in family_people.values()):
            raise ValueError('Two-person curriculum requires both query entities per family')
        rebuilt = []
        family_filler = {}
        for index, row in enumerate(rows):
            neutral = MOTION.sub('', row['input']).strip()
            moves = list(MOTION.finditer(row['input']))
            if mode == 'single-event':
                selected = [m for m in moves if m[0] == row['metadata']['support_sentence']][-1:]
            elif mode == 'queried-history':
                selected = [m for m in moves if m['person'] == row['metadata']['query_person']]
            else:
                final = {m['person']: m for m in moves}
                selected = sorted(final.values(), key=lambda m: m.start())
                if mode == 'two-person':
                    selected = [m for m in selected if m['person'] in family_people[row['group_id']]]
            if len(selected) != expected_counts[mode]:
                raise ValueError('Unexpected source history for curriculum')
            facts = ' '.join(m[0] for m in selected)
            family = row['group_id']
            if family not in family_filler:
                context, _ = shorten_context(facts + '\n' + neutral, row['question'], tokenizer,
                    minimum=386, maximum=470, minimum_gap=144)
                family_filler[family] = context[len(facts):]
            context = facts + family_filler[family]
            new = render_row({'input': context, 'question': row['question'], 'target': row['answer']}, index, split, tokenizer)
            new['example_id'], new['group_id'] = row['example_id'], row['group_id']
            query_key = row['metadata']['query_key']
            new['metadata']['query_key'] = query_key
            new['metadata']['bindings'] = {query_key: row['answer']}
            for key in ['family_id', 'assignment', 'query_index', 'counterbalanced_pair', 'filler_source_sha256']:
                new['metadata'][key] = row['metadata'][key]
            new['metadata']['source_kind'] = mode + ' reduction of frozen counterbalanced qa1 history'
            new['metadata']['all_motion_sentences'] = expected_counts[mode]
            new['metadata']['retained_people'] = sorted({m['person'] for m in selected})
            new['metadata']['queried_person_history_locations'] = [
                m['location'] for m in selected if m['person'] == row['metadata']['query_person']
            ]
            new['metadata']['answer_matches_last_event'] = selected[-1]['location'] == row['answer']
            if len(list(MOTION.finditer(context))) != expected_counts[mode] or not new['metadata']['beyond_kv128']:
                raise ValueError('History curriculum eviction check failed')
            if len(new['input_ids']) > 512 or new['answer'] != row['answer']:
                raise ValueError('Answer or token budget changed unexpectedly')
            rebuilt.append(new)
        if mode in ('final-locations', 'two-person'):
            contexts = {}
            for row in rebuilt:
                key = (row['group_id'], row['metadata']['assignment'])
                if contexts.setdefault(key, row['input']) != row['input']:
                    raise ValueError('Query-only contrast changed the text history')
        splits[split] = rebuilt
    if {row['prompt'] for row in splits['train']} & {row['prompt'] for row in splits['val']}:
        raise ValueError('Reducing histories creates duplicate train/val prompts')
    if training_order == 'mixed':
        # Preserve the first eight rows: 128 B4 updates revisit exactly these
        # after seven complete 72-row epochs. This keeps per-example exposure
        # identical to the family-ordered control while mixing later batches.
        if len(splits['train']) != 72:
            raise ValueError('Matched mixed-order pilot requires 72 training rows')
        remainder = splits['train'][8:]
        random.Random(seed).shuffle(remainder)
        splits['train'] = splits['train'][:8] + remainder
    cohorts = json.loads((source / 'cohorts.json').read_text())
    cohorts['counterbalanced_dev'] = splits['val']
    output.mkdir(parents=True)
    manifest = copy.deepcopy(manifest)
    manifest['files'] = {}
    manifest.update(design_version='babilong-' + mode + '-v1', curriculum_mode=mode, training_order=training_order, training_order_seed=seed,
        derived_from_manifest_sha256=file_sha256(source / 'manifest.json'),
        transform_sha256=file_sha256(Path(__file__)),
        intervention='History factor selected without changing answers; neutral filler extended to preserve short context range. Same rows and order. Original benchmark panels unchanged.')
    for split, rows in splits.items():
        path = output / f'{split}.jsonl'
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        manifest['files'][split] = {'rows': len(rows), 'sha256': file_sha256(path)}
    atomic_json(output / 'cohorts.json', cohorts)
    manifest['files']['cohorts'] = {'sha256': file_sha256(output / 'cohorts.json')}
    atomic_json(output / 'manifest.json', manifest)
    return manifest
