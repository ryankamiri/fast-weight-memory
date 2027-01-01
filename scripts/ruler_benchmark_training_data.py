"""Freeze benchmark-native RULER1K partitions; generation is explicit, never on import.

Generate with: uv run --with nltk==3.9.1 --with wonderwords==2.2.0 python -m scripts.ruler_benchmark_training_data OUTPUT
"""

import argparse
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.request import urlopen

from evaluation.storage import atomic_json, file_sha256
from scripts.external_retrieval_panel_data import MODEL_REVISION, RULER_REVISION, evidence_distance

COUNTS = {'train': 512, 'val': 128, 'test': 256}
SEEDS = {'train': 2026122101, 'val': 2026122102, 'test': 2026122103}
UPSTREAM_FILES = ('scripts/data/synthetic/niah.py', 'scripts/data/synthetic/constants.py',
                  'scripts/data/tokenizer.py', 'scripts/data/manifest_utils.py',
                  'scripts/synthetic.yaml', 'scripts/data/template.py', 'LICENSE')


def generator_command(upstream, model, output, split, template, seeds=SEEDS, counts=COUNTS):
    return [sys.executable, str(Path(upstream) / 'scripts/data/synthetic/niah.py'),
            '--save_dir', str(output), '--save_name', 'niah_single_1', '--subset', split,
            '--tokenizer_path', str(model), '--tokenizer_type', 'hf', '--max_seq_length', '1024',
            '--tokens_to_generate', '128', '--num_samples', str(counts[split]),
            '--random_seed', str(seeds[split]), '--template', template,
            '--type_haystack', 'noise', '--type_needle_k', 'words', '--type_needle_v', 'numbers',
            '--num_needle_k', '1', '--num_needle_v', '1', '--num_needle_q', '1']


def freeze(tokenizer, cohorts, output, provenance, seeds=SEEDS, counts=COUNTS):
    """Validate all splits before writing; preserve official rows alongside training tensors."""
    output = Path(output)
    if output.exists():
        raise FileExistsError('Destination is immutable')
    if set(cohorts) != set(COUNTS) or set(seeds) != set(COUNTS) or set(counts) != set(COUNTS):
        raise ValueError('Require train, val and sealed test partitions')
    if len(set(seeds.values())) != 3 or any(counts[s] <= 0 for s in COUNTS):
        raise ValueError('Distinct partition seeds and positive counts required')
    if provenance.get('ruler_revision') != RULER_REVISION or provenance.get('tokenizer_revision') != MODEL_REVISION:
        raise ValueError('Pinned generator/tokenizer revisions required')
    if tokenizer.eos_token_id is None:
        raise ValueError('Tokenizer needs EOS')
    encoded, reports, seen_prompts, seen_assignments = {}, {}, {}, {}
    for split in COUNTS:
        if len(cohorts[split]) != counts[split]:
            raise ValueError(f'Unexpected {split} row count')
        converted, gaps, lengths, answer_lengths = [], [], [], []
        for i, row in enumerate(cohorts[split]):
            if len(row.get('outputs', [])) != 1 or not re.fullmatch(r'[1-9]\d{6}', row['outputs'][0]):
                raise ValueError('Expected single seven-digit upstream answer')
            text = row['input'] + row.get('answer_prefix', '')
            facts = re.findall(r'One of the special magic numbers for (.+?) is: (\d+)\.', row['input'])
            if len(facts) != 1 or facts[0][1] != row['outputs'][0]:
                raise ValueError('Expected exactly one official numeric fact matching answer')
            key, value = facts[0]
            assignment = (key, value)
            if text in seen_prompts or assignment in seen_assignments:
                raise ValueError('Duplicate prompt or key/value assignment; no automatic resampling')
            seen_prompts[text], seen_assignments[assignment] = split, split
            ids = tokenizer.encode(text, add_special_tokens=False)
            answer = tokenizer.encode(' ' + value, add_special_tokens=False) + [tokenizer.eos_token_id]
            if row.get('length', len(ids) + 128) != len(ids) + 128:
                raise ValueError('Reported upstream length differs from actual tokenizer')
            if not ids or len(ids) + 128 > 1024 or len(ids) + len(answer) > 1024:
                raise ValueError('Upstream prompt exceeds reserved1K token budget')
            distance = evidence_distance(row, tokenizer, 'ruler')
            if distance['support_span'] is None or distance['prompt_tokens'] != len(ids):
                raise ValueError('Cannot verify numeric support span')
            identity = f'ruler-native-1k-{split}-{i:05d}'
            metadata = dict(split=split, family_id=identity, query_key=key, bindings={key: value},
                            answer_kind='numbers',
                            verified_gap_tokens=distance['evidence_end_to_query_tokens'],
                            beyond_kv128=distance['beyond_kv128'],
                            fact_token_spans=[distance['support_span']['token']],
                            upstream_index=row['index'], upstream_length=row.get('length'))
            converted.append(dict(index=identity, example_id=identity, group_id=identity, input=row['input'],
                                  answer_prefix=row.get('answer_prefix', ''), outputs=row['outputs'],
                                  prompt=text, answer=value, prompt_input_ids=ids,
                                  input_ids=ids + answer, labels=[-100] * len(ids) + answer,
                                  metadata=metadata))
            gaps.append(distance['evidence_end_to_query_tokens']); lengths.append(len(ids)); answer_lengths.append(len(answer))
        encoded[split] = converted
        reports[split] = dict(rows=len(converted), prompt_tokens_min=min(lengths),
                             prompt_tokens_max=max(lengths), gap_min=min(gaps), gap_max=max(gaps),
                             outside_kv128=sum(g > 128 for g in gaps),
                             inside_or_boundary_kv128=sum(g <= 128 for g in gaps),
                             answer_plus_eos_tokens_min=min(answer_lengths),
                             answer_plus_eos_tokens_max=max(answer_lengths))
    output.mkdir(parents=True)
    manifest = dict(config={'kv_window': 128},
                    tokenizer_backend=json.loads(tokenizer.backend_tokenizer.to_str()),
                    special_tokens=tokenizer.special_tokens_map,
                    schema='ruler-benchmark-native-v1', generator_version='ruler-benchmark-native-v1',
                    design_version='ruler-benchmark-native-v1', digit_width=7,
                    tokenizer_revision=MODEL_REVISION, ruler_revision=RULER_REVISION,
                    split_policy={'allow_shared_keys': True, 'claim': 'Independent prompts and key/value assignments; shared key vocabulary allowed'}, task='niah_single_1', max_seq_length=1024,
                    seeds=dict(seeds), counts=dict(counts), provenance=provenance,
                    generator_sha256=file_sha256(Path(__file__)), partitions=reports, files={},
                    overlap={'exact_prompt_duplicates': 0, 'key_value_assignment_duplicates': 0,
                             'shared_key_vocabulary': 'Allowed; no key-disjoint claim'},
                    placement='Unmodified upstream placement distribution; inside-KV rows retained and stratified',
                    supervision='Teacher-forced full answer with leading space plus EOS; prompt labels masked',
                    sealed_test='Do not use test outcomes for selection; file sealing is procedural, not access control')
    for split in COUNTS:
        for name, rows in [(f'{split}.jsonl', encoded[split]), (f'{split}.official.jsonl', cohorts[split])]:
            path = output / name
            path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            manifest['files'][name] = {'rows': len(rows), 'sha256': file_sha256(path)}
            if name == f'{split}.jsonl':
                manifest['files'][split] = dict(manifest['files'][name])
    atomic_json(output / 'manifest.json', manifest)
    return manifest


def prepare(output):
    """Explicit network/generation entrypoint; leaves upstream commands and hashes auditable."""
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    output = Path(output)
    if output.exists() or output.with_name(output.name + '-sources').exists():
        raise FileExistsError('Output or source staging already exists')
    source = output.with_name(output.name + '-sources')
    for name in UPSTREAM_FILES:
        destination = source / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(urlopen(f'https://raw.githubusercontent.com/NVIDIA/RULER/{RULER_REVISION}/{name}', timeout=30).read())
    model = snapshot_download('Qwen/Qwen3-0.6B-Base', revision=MODEL_REVISION,
                              allow_patterns=['tokenizer*', 'special_tokens_map.json', 'config.json', 'vocab.json', 'merges.txt'])
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    spec = importlib.util.spec_from_file_location('ruler_native_constants', source / 'scripts/data/synthetic/constants.py')
    constants = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(constants)
    template = constants.TASKS['niah']['template'] + constants.TASKS['niah']['answer_prefix']
    cohorts, commands = {}, {}
    for split in COUNTS:
        command = generator_command(source, model, source / 'generated', split, template)
        # Upstream logs may contain generated content; keep even sealed-test logs off stdout.
        with (source / f'{split}-generation.log').open('w') as log:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
        path = source / 'generated/niah_single_1' / f'{split}.jsonl'
        cohorts[split] = [json.loads(line) for line in path.read_text().splitlines()]
        commands[split] = command
    return freeze(tokenizer, cohorts, output,
                  {'ruler_revision': RULER_REVISION, 'tokenizer_revision': MODEL_REVISION,
                   'upstream_files': {name: file_sha256(source / name) for name in UPSTREAM_FILES},
                   'commands': commands, 'source_directory': str(source)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = prepare(args.output)
    print(json.dumps({'schema': result['schema'], 'counts': result['counts'], 'partitions': result['partitions']}))
