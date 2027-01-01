"""Short numeric acquisition with RULER's pinned prompt and disjoint assignments."""
import json
import random
import copy
from pathlib import Path

from evaluation.storage import atomic_json, file_sha256
from scripts.external_retrieval_panel_data import evidence_distance, MODEL_REVISION, RULER_REVISION


def numeric_digit_width(source, manifest):
    """Verify actual training/validation values, including older manifests without width."""
    widths = set()
    for split in ('train', 'val'):
        path = Path(source) / (split + '.jsonl')
        if file_sha256(path) != manifest['files'][split]['sha256']:
            raise ValueError('Numeric dataset file changed: ' + split)
        for line in path.read_text().splitlines():
            value = json.loads(line)['answer']
            if not isinstance(value, str) or not value or any(c not in '0123456789' for c in value):
                raise ValueError('Numeric answers must contain ASCII digits only')
            widths.add(len(value))
    if len(widths) != 1:
        raise ValueError('Numeric dataset must have one answer width')
    width = widths.pop()
    if 'digit_width' in manifest and manifest['digit_width'] != width:
        raise ValueError('Declared digit width differs from actual answers')
    return width


def attention_visible_rows(rows, manifest, tokenizer):
    """Move the same fact after the filler; preserve its value and question."""
    result = []
    for row in rows:
        key, value = row['metadata']['query_key'], row['answer']
        marker = '__RULER_CONTEXT_BOUNDARY__'
        rendered = (manifest['prompt_template'] + manifest['answer_prefix']).format(
            type_needle_v='numbers', context=marker, query=key)
        prefix, suffix = rendered.split(marker)
        prompt = row['prompt']
        if not suffix or not prompt.startswith(prefix) or not prompt.endswith(suffix):
            raise ValueError('Numeric prompt differs from its recorded template')
        context = prompt[len(prefix):-len(suffix)]
        needle = f'One of the special magic numbers for {key} is: {value}.\n'
        if context.count(needle) != 1:
            raise ValueError('Expected exactly one numeric fact')
        visible = copy.deepcopy(row)
        visible['input'] = visible['prompt'] = prefix + context.replace(needle, '') + needle + suffix
        ids = tokenizer.encode(visible['prompt'], add_special_tokens=False)
        answer = tokenizer.encode(' ' + value, add_special_tokens=False)
        visible.update(prompt_input_ids=ids, input_ids=ids + answer + [tokenizer.eos_token_id],
                       labels=[-100] * len(ids) + answer + [tokenizer.eos_token_id])
        distance = evidence_distance(visible, tokenizer, 'ruler')
        if distance['beyond_kv128'] or len(visible['input_ids']) > 512:
            raise ValueError('Visible numeric control is not inside KV128')
        visible['metadata'].update(
            fact_token_spans=[distance['support_span']['token']],
            verified_gap_tokens=distance['evidence_end_to_query_tokens'], beyond_kv128=False,
            intervention='Same numeric fact moved after filler; evaluation only')
        result.append(visible)
    return result


def build(tokenizer, template, answer_prefix, noise, keys, official_rows, output, seed=20261203, digit_width=7):
    if digit_width not in (1,7):
        raise ValueError('Only planned one-digit and seven-digit stages are supported')
    output = Path(output)
    if output.exists():
        raise FileExistsError('Frozen dataset already exists')
    if len(keys) != 24 or len(set(keys)) != 24:
        raise ValueError('Need 24 distinct family keys')
    official_text = '\n'.join(row['input'] for row in official_rows)
    if any(key in official_text for key in keys):
        raise ValueError('Training/validation key overlaps official panel')
    rng = random.Random(seed)
    used = {value for row in official_rows for value in row['outputs']}
    cohorts = {}
    for split, family_keys in [('train', keys[:16]), ('val', keys[16:])]:
        rows = []
        digit_cycle = rng.sample(list('0123456789'), 10) if digit_width == 1 else None
        for family, key in enumerate(family_keys):
            values = [digit_cycle[(family * 4 + i) % 10] for i in range(4)] if digit_cycle else []
            while len(values) < 4:
                value = str(rng.randrange(10)) if digit_width == 1 else str(rng.randrange(1000000, 10000000))
                if value not in values and (digit_width == 1 or value not in used):
                    values.append(value)
                    used.add(value)
            # The same key/filler/query is held fixed across four assignments.
            before = family % 3
            repeats = 1
            while True:
                context = ((noise + '\n') * before +
                    f'One of the special magic numbers for {key} is: {values[0]}.\n' +
                    (noise + '\n') * repeats)
                prompt = (template + answer_prefix).format(type_needle_v='numbers', context=context, query=key)
                trial = {'index': 'construction-check', 'input': prompt, 'outputs': [values[0]]}
                distance = evidence_distance(trial, tokenizer, 'ruler')
                if len(tokenizer.encode(prompt, add_special_tokens=False)) >= 384 and distance['beyond_kv128']:
                    break
                repeats += 1
                if repeats > 30:
                    raise ValueError('Unable to fit acquisition context')
            for assignment, value in enumerate(values):
                text = prompt.replace(values[0], value)
                ids = tokenizer.encode(text, add_special_tokens=False)
                answer = tokenizer.encode(' ' + value, add_special_tokens=False)
                identity = f'ruler-numeric-{split}-family{family:02d}-assignment{assignment}'
                group = f'ruler-numeric-{split}-family{family:02d}'
                row = {'index': identity, 'example_id': identity, 'group_id': group,
                    'input': text, 'prompt': text, 'outputs': [value], 'answer': value,
                    'prompt_input_ids': ids, 'input_ids': ids + answer + [tokenizer.eos_token_id],
                    'labels': [-100] * len(ids) + answer + [tokenizer.eos_token_id]}
                distance = evidence_distance(row, tokenizer, 'ruler')
                if not distance['beyond_kv128'] or not 384 <= len(ids) <= 500 or len(row['input_ids']) > 512:
                    raise ValueError('Tokenizer budget or eviction check failed')
                row['metadata'] = {'split': split, 'family_id': group, 'query_key': key,
                    'bindings': {key: value}, 'answer_kind': 'numbers', 'answerable': True,
                    'abstention_response': 'no answer', 'assignment': assignment,
                    'fact_token_spans': [distance['support_span']['token']],
                    'verified_gap_tokens': distance['evidence_end_to_query_tokens'],
                    'beyond_kv128': True, 'answer_token_count': len(answer)}
                rows.append(row)
        cohorts[split] = rows
    output.mkdir(parents=True)
    manifest = {'generator_version': 'binding-learnability-v1', 'design_version': 'ruler-numeric-counterbalanced-v1',
        'generator_sha256': file_sha256(Path(__file__)), 'config': {'kv_window': 128},
        'tokenizer_backend': json.loads(tokenizer.backend_tokenizer.to_str()),
        'special_tokens': tokenizer.special_tokens_map, 'tokenizer_revision': MODEL_REVISION,
        'digit_width': digit_width, 'value_split_policy': 'Shared digit vocabulary, disjoint keys and assignments' if digit_width == 1 else 'Disjoint keys and complete values',
        'upstream_revision': RULER_REVISION, 'prompt_template': template, 'answer_prefix': answer_prefix,
        'noise': noise, 'seed': seed, 'files': {},
        'scope': 'Synthetic task-family acquisition using upstream wording; not official RULER examples'}
    for split, rows in cohorts.items():
        path = output / f'{split}.jsonl'
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        manifest['files'][split] = {'rows': len(rows), 'sha256': file_sha256(path)}
    atomic_json(output / 'official.json', official_rows)
    manifest['files']['official'] = {'rows': len(official_rows), 'sha256': file_sha256(output / 'official.json')}
    atomic_json(output / 'manifest.json', manifest)
    return manifest
