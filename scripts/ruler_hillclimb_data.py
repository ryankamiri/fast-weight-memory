"""Fixed-budget refinement, familiar hard replay, and broader hard-family data."""

import copy
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from evaluation.storage import atomic_json, file_sha256
from scripts.ruler_presentation_confirmation_data import make_split
from scripts.ruler_staged_continuation_data import validate_rows


def build(tokenizer, source, destination, parent_sha256, excluded_rows=()):
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError('Never replace submitted data')
    manifest = json.loads((source / 'manifest.json').read_text())
    splits = {}
    for split in ('train', 'val', 'audit_val'):
        path = source / f'{split}.jsonl'
        if file_sha256(path) != manifest['files'][split]['sha256']:
            raise ValueError('Source changed')
        splits[split] = list(map(json.loads, path.read_text().splitlines()))
    groups = defaultdict(dict)
    for row in splits['train']:
        groups[row['metadata']['condition']].setdefault(row['group_id'], []).append(row)
    ordered = {k: [v[n] for n in sorted(v)] for k, v in groups.items()}
    familiar = (ordered['early160'][:2] + ordered['early512'][:2]
                + ordered['late160'][:4] + ordered['late512']
                + ordered['late512'][:8])
    if len(familiar) != 32:
        raise ValueError('Expected 32 B4 presentation groups')
    fresh = make_split(tokenizer, 'train', 'hillclimb-broad-dec03', 2026120318,
                       {'early160': 2, 'early512': 2, 'late160': 4, 'late512': 24})
    broad = [fresh[i:i + 4] for i in range(0, 128, 4)]
    # Match the condition schedule; broader C changes keys/filler instances, not difficulty.
    broad_by_condition = defaultdict(list)
    for family in broad:
        broad_by_condition[family[0]['metadata']['condition']].append(family)
    schedule = list(range(32))
    random.Random(2026120319).shuffle(schedule)
    B, C = [], []
    used = Counter()
    for i in schedule:
        family = copy.deepcopy(familiar[i])
        condition = family[0]['metadata']['condition']
        c_family = broad_by_condition[condition].pop(0)
        original_id = family[0]['group_id']
        repeat = used[original_id]
        used[original_id] += 1
        for row in family:
            row['metadata']['source_family_id'] = original_id
            row['metadata']['presentation_repeat'] = repeat
            row['example_id'] += f'-presentation{repeat}'
            row['index'] = row['example_id']
            row['group_id'] += f'-presentation{repeat}'
            row['metadata']['family_id'] = row['group_id']
        B.extend(family)
        C.extend(c_family)
    heldout = splits['audit_val'] + list(excluded_rows)
    heldout_keys = {r['metadata']['query_key'] for r in heldout}
    for arm, train in [('a', splits['train']), ('b', B), ('c', C)]:
        if heldout_keys & {r['metadata']['query_key'] for r in train}:
            raise ValueError('Train/evaluation key leakage')
        root = destination / arm
        root.mkdir(parents=True)
        files = {}
        for split, rows in [('train', train), ('val', splits['val']), ('audit_val', splits['audit_val'])]:
            validate_rows(rows, tokenizer, 32 if split == 'val' else 128)
            path = root / f'{split}.jsonl'
            path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            files[split] = {'rows': len(rows), 'sha256': file_sha256(path)}
        current = copy.deepcopy(manifest)
        current.update(arm=arm, parent_metadata_sha256=parent_sha256, files=files,
                       generator_sha256=file_sha256(Path(__file__)),
                       source_manifest_sha256=file_sha256(source / 'manifest.json'),
                       condition_counts=dict(Counter(r['metadata']['condition'] for r in train)),
                       distinct_prompt_count=len({tuple(r['prompt_input_ids']) for r in train}),
                       independent_family_count=len({r['metadata']['independent_family_sampling_unit'] for r in train}),
                       description='A same data, lower LR; B 75% late512 familiar replay; C 75% late512 broader fresh families. Shared development unchanged; no test copying.')
        atomic_json(root / 'manifest.json', current)
    return destination
