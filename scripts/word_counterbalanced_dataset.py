"""Small crossed word-association dataset; pure local setup, no training launcher."""
from collections import Counter
import json
from pathlib import Path

from data.legacy.varied_retrieval import render, VariedRetrievalConfig
from evaluation.storage import atomic_json, file_sha256


def render_cell(tokenizer, key, value, filler, family, variant, split, condition, gap=192):
    return render(tokenizer, VariedRetrievalConfig(kv_window=128, max_sequence_tokens=512),
        family, key, value, '', filler, 0, 0,
        {'split': split, 'variant': variant, 'answer_kind': 'words', 'condition': condition,
         'requested_gap_tokens': gap, 'requested_prefix_tokens': 0,
         'value_exposure': 'known-training-value', 'template_exposure': 'familiar',
         'filler_source': 'frozen-natural-crop', 'answerable': True})


def normalized_filler(tokenizer, text, key, value, gap=192):
    ids = tokenizer.encode(text * 4, add_special_tokens=False)
    count = gap
    for _ in range(20):
        if count <= 0 or count > len(ids):
            raise ValueError('Natural filler too short for exact verified gap')
        filler = tokenizer.decode(ids[:count], skip_special_tokens=True)
        row = render_cell(tokenizer, key, value, filler, 'filler-calibration', 'assignment0', 'train', 'calibration', gap)
        delta = gap - row['metadata']['verified_gap_tokens']
        if not delta:
            return filler
        count += delta
    # A decoded boundary may merge with the query separator and oscillate
    # around the requested gap. Search nearby real token slices, then verify.
    for start in range(4):
        for count in range(gap - 8, gap + 9):
            filler = tokenizer.decode(ids[start:start + count], skip_special_tokens=True)
            row = render_cell(tokenizer, key, value, filler, 'filler-calibration', 'assignment0', 'train', 'calibration', gap)
            if row['metadata']['verified_gap_tokens'] == gap:
                return filler
    raise ValueError('Unable to obtain exact canonical gap192')


def build_datasets(tokenizer, keys, values, filler_sources, validation_keys):
    if (len(keys) != 4 or len(values) != 4 or len(filler_sources) != 4 or len(validation_keys) != 2
            or len(set(keys + validation_keys)) != 6 or len(set(values)) != 4):
        raise ValueError('Expected4unique trainkeys/values/fillers and2disjoint validation keys')
    lengths = {len(tokenizer.encode(' ' + value, add_special_tokens=False)) for value in values}
    if len(lengths) != 1:
        raise ValueError('Values must have identical answer-token lengths')
    fillers = [normalized_filler(tokenizer, text, keys[0], values[0]) for text in filler_sources]
    if len(set(fillers)) != 4 or any(value in filler for value in values for filler in fillers):
        raise ValueError('Fillers must be distinct and free of answer leakage')
    arms = {}
    for condition in ('counterbalanced', 'filler-shortcut-control'):
        splits = {'train': [], 'val': [], 'held_combinations': []}
        for k, key in enumerate(keys):
            for f, filler in enumerate(fillers):
                training = (k + f) % 2 == 0
                split = 'train' if training else 'held_combinations'
                family = f'word-cross-{split}-key{k}-filler{f}'
                for v in range(4):
                    selected = f if training and condition == 'filler-shortcut-control' else v
                    row = render_cell(tokenizer, key, values[selected], filler, family,
                                      f'assignment{v}', split, condition)
                    row['metadata'].update(key_index=k, filler_index=f, value_index=selected,
                                           presentation_index=v, split_unit='key-filler-combination')
                    splits[split].append(row)
        for k, key in enumerate(validation_keys):
            for f, filler in enumerate(fillers):
                for v, value in enumerate(values):
                    row = render_cell(tokenizer, key, value, filler, f'word-cross-val-key{k}-filler{f}',
                                      f'assignment{v}', 'val', condition)
                    row['metadata'].update(key_index=k, filler_index=f, value_index=v,
                                           split_unit='new-key-known-filler-and-value')
                    splits['val'].append(row)
        for split, rows in splits.items():
            if any(r['metadata']['verified_gap_tokens'] != 192 for r in rows):
                raise ValueError('Every fact must be evicted by the same verified gap192')
            for family in {r['group_id'] for r in rows}:
                block = [r for r in rows if r['group_id'] == family]
                spans = {tuple(r['metadata']['fact_token_spans'][0]) for r in block}
                if len(spans) != 1 or len({len(r['prompt_input_ids']) for r in block}) != 1:
                    raise ValueError('Assignments must preserve exact fact/query token positions')
                a, b = next(iter(spans))
                if len({tuple(r['prompt_input_ids'][:a] + r['prompt_input_ids'][b:]) for r in block}) != 1:
                    raise ValueError('Within-family token differences must be confined to the fact')
        train_prompts = {tuple(r['prompt_input_ids']) for r in splits['train']}
        if any(tuple(r['prompt_input_ids']) in train_prompts for r in splits['held_combinations']):
            raise ValueError('Held combinations overlap training prompts')
        arms[condition] = splits
    for field in ('query_key', 'filler_index', 'value_index'):
        counters = [Counter(r['metadata'][field] for r in splits['train']) for splits in arms.values()]
        if counters[0] != counters[1]:
            raise ValueError('Matched training marginals differ')
    return arms, {'keys': keys, 'values': values, 'fillers': fillers, 'validation_keys': validation_keys,
        'train_presentations': 32, 'train_unique_balanced': 32, 'train_unique_control': 8,
        'held_combinations': 32, 'new_key_val': 32, 'kv_window': 128, 'verified_gap_tokens': 192,
        'scope': 'Known-value key/filler combinatorial transfer, not novel-value transfer',
        'control_confound': 'Same32presentations/marginals but8unique control episodes versus32counterbalanced episodes'}


def write_datasets(tokenizer, arms, specification, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError('Never overwrite frozen training data')
    output.mkdir(parents=True)
    atomic_json(output / 'specification.json', specification)
    for condition, splits in arms.items():
        destination = output / condition; destination.mkdir()
        manifest = {'generator_version': 'binding-learnability-v1',
            'design_version': 'crossed-word-binding-v1', 'generator_sha256': file_sha256(Path(__file__)),
            'config': {'kv_window': 128}, 'files': {}, 'design': specification,
            'tokenizer_backend': json.loads(tokenizer.backend_tokenizer.to_str()),
            'special_tokens': tokenizer.special_tokens_map,
            'split_unit': 'val=disjoint keys; held_combinations=separate audit with known keys/values/fillers'}
        for split, rows in splits.items():
            path = destination / f'{split}.jsonl'
            path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            manifest['files'][split] = {'sha256': file_sha256(path), 'rows': len(rows)}
        atomic_json(destination / 'manifest.json', manifest)
