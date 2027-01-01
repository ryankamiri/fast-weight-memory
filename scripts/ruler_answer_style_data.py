"""Derive matched numeric supervision without changing any evaluation prompt."""
import json
from pathlib import Path
import shutil

from evaluation.storage import atomic_json, file_sha256


def build(tokenizer, source, output):
    source, output = Path(source), Path(output)
    manifest = json.loads((source / 'manifest.json').read_text())
    if manifest.get('digit_width') != 1:
        raise ValueError('This matched pilot requires the one-digit dataset')
    if output.exists():
        raise FileExistsError(output)
    rewritten = {}
    for split in ['train', 'val']:
        path = source / f'{split}.jsonl'
        if file_sha256(path) != manifest['files'][split]['sha256']:
            raise ValueError('Source dataset changed')
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            prompt = row['prompt_input_ids']
            if tokenizer.encode(row['prompt'], add_special_tokens=False) != prompt:
                raise ValueError('Tokenizer does not match frozen prompts')
            old_answer = tokenizer.encode(' ' + row['answer'], add_special_tokens=False)
            if row['input_ids'] != prompt + old_answer + [tokenizer.eos_token_id]:
                raise ValueError('Unexpected original supervision')
            answer = tokenizer.encode(': ' + row['answer'] + '.', add_special_tokens=False)
            row['supervised_answer_text'] = ': ' + row['answer'] + '.'
            row['input_ids'] = prompt + answer + [tokenizer.eos_token_id]
            row['labels'] = [-100] * len(prompt) + answer + [tokenizer.eos_token_id]
            if len(row['input_ids']) > 512:
                raise ValueError('Answer exceeds the matched training budget')
            row['metadata']['answer_token_count'] = len(answer)
            row['metadata']['supervised_answer_format'] = ': {value}.'
        rewritten[split] = rows
    shutil.copytree(source, output)
    manifest['derived_from_manifest_sha256'] = file_sha256(source / 'manifest.json')
    manifest['supervision_intervention'] = {
        'answer_format': ': {value}.',
        'unchanged': 'prompts, references, assignments, row order, splits, EOS token',
        'confound': 'More supervised formatting tokens also changes loss averaging',
        'transform_sha256': file_sha256(Path(__file__)),
    }
    for split, rows in rewritten.items():
        path = output / f'{split}.jsonl'
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        manifest['files'][split] = {'rows': len(rows), 'sha256': file_sha256(path)}
    atomic_json(output / 'manifest.json', manifest)
    return manifest
