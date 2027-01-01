"""Freeze a matched just-evicted numeric curriculum without changing sequence length."""

import copy
import json
from pathlib import Path

from evaluation.storage import atomic_json, file_sha256
from scripts.ruler_gradient_distance import distance_rows
from scripts.ruler_numeric_data import numeric_digit_width


def build(tokenizer, source, output, digit_width=1):
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError('Frozen destination already exists')
    manifest_path = source / 'manifest.json'
    parent_sha = file_sha256(manifest_path)
    original = json.loads(manifest_path.read_text())
    if original.get('design_version') != 'ruler-numeric-counterbalanced-v1' or digit_width not in (1, 7):
        raise ValueError('Expected the frozen numeric source with requested digit width')
    for name in ('train', 'val', 'official'):
        suffix = '.jsonl' if name in ('train', 'val') else '.json'
        if file_sha256(source / (name + suffix)) != original['files'][name]['sha256']:
            raise ValueError('Source file changed: ' + name)
    if numeric_digit_width(source, original) != digit_width:
        raise ValueError('Source numeric width differs from requested stage')
    rows_by_split = {split: [json.loads(line) for line in (source / f'{split}.jsonl').read_text().splitlines()]
                     for split in ('train', 'val')}
    if tuple(len(rows_by_split[split]) for split in ('train', 'val')) != (64, 32):
        raise ValueError('Expected 64 training and 32 validation rows')
    keys = {split: {row['metadata']['query_key'] for row in rows} for split, rows in rows_by_split.items()}
    if keys['train'] & keys['val'] or (len(keys['train']), len(keys['val'])) != (16, 8):
        raise ValueError('Expected disjoint train/validation keys with four assignments each')
    transformed = {}
    report = {}
    for split, rows in rows_by_split.items():
        selected, seen_families = [], set()
        for start in range(0, len(rows), 4):
            family = rows[start:start + 4]
            group = family[0]['group_id']
            if group in seen_families or {row['metadata']['assignment'] for row in family} != {0, 1, 2, 3}:
                raise ValueError('Expected contiguous complete, unique four-assignment families')
            seen_families.add(group)
            for row in family:
                prompt_ids = tokenizer.encode(row['prompt'], add_special_tokens=False)
                answer_ids = tokenizer.encode(' ' + row['answer'], add_special_tokens=False) + [tokenizer.eos_token_id]
                if (prompt_ids != row['prompt_input_ids'] or row['input_ids'] != prompt_ids + answer_ids
                        or row['labels'] != [-100] * len(prompt_ids) + answer_ids):
                    raise ValueError('Source tokenizer or answer supervision differs')
            near = distance_rows(family, original, tokenizer, ('just_evicted',))['just_evicted']
            for old, new in zip(family, near, strict=True):
                if len(old['input_ids']) != len(new['input_ids']):
                    raise ValueError('Transformation changed sequence length')
                new['metadata'].update(
                    intervention='Fact moved to just beyond KV128; filler, query, assignments and length unchanged',
                    original_gap_tokens=old['metadata']['verified_gap_tokens'])
            selected.extend(near)
        transformed[split] = selected
        gaps = [row['metadata']['verified_gap_tokens'] for row in selected]
        lengths = [len(row['prompt_input_ids']) for row in selected]
        report[split] = {'rows': len(selected), 'families': len(seen_families),
                         'gap_min': min(gaps), 'gap_max': max(gaps),
                         'prompt_tokens_min': min(lengths), 'prompt_tokens_max': max(lengths)}
    manifest = copy.deepcopy(original)
    manifest['digit_width'] = digit_width
    manifest['generator_sha256'] = file_sha256(Path(__file__))
    manifest['parent_manifest_sha256'] = parent_sha
    manifest['transform'] = {
        'version': 'same-length-just-evicted-v1', 'source': f'Frozen {digit_width}-digit RULER acquisition dataset',
        'helper_sha256': file_sha256(Path(__file__).with_name('ruler_gradient_distance.py')),
        'preserved': ['row IDs', 'split membership', 'keys', 'answers', 'question', 'filler bytes/order',
                      'total prompt token count', 'total sequence token count', 'answer-plus-EOS labels'],
        'changed': 'Fact insertion position at a newline boundary; verified gap129–192 outside KV128',
        'confound': 'The preceding context of the fact changes, so this is not pure retention isolation.',
        'far_transfer': 'Original validation rows, unchanged, in far.json; same held-out keys and answers.',
        'cohorts': report}
    output.mkdir(parents=True)
    for split, rows in transformed.items():
        path = output / f'{split}.jsonl'
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        manifest['files'][split] = {'rows': len(rows), 'sha256': file_sha256(path)}
    (output / 'official.json').write_bytes((source / 'official.json').read_bytes())
    atomic_json(output / 'far.json', rows_by_split['val'])
    manifest['files']['far'] = {'rows': 32, 'sha256': file_sha256(output / 'far.json')}
    atomic_json(output / 'manifest.json', manifest)
    if file_sha256(manifest_path) != parent_sha:
        raise ValueError('Source manifest changed during transformation')
    return manifest
