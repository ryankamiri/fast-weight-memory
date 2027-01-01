"""Bounded B16 answer/EOS audit using actual training and cached execution paths."""

import json
from pathlib import Path
import time

import modal
import torch
from transformers import AutoTokenizer

from architectures.taal.qwen.configuration import TaalQwen3Config
from evaluation.models import load_model
from evaluation.shared.backends import QwenBackend
from evaluation.shared.benchmarks import ControlledBenchmark
from evaluation.shared.runner import run as generate
from evaluation.storage import atomic_json, file_sha256
from scripts.modal_babilong_eos_parity import diagnose
from scripts.modal_batching_pilots import initial_checkpoint_source
from scripts.modal_staged_pressure import begin, finish
from scripts.modal_training import image, volumes
from training.checkpoint_storage import checkpoint_metadata

app = modal.App('taal-b16-acquisition-diagnostic-dec03', include_source=False)


def load_cohort(directory, digest, tokenizer):
    directory = Path(directory)
    if file_sha256(directory / 'manifest.json') != digest:
        raise ValueError('Diagnostic manifest changed')
    manifest = json.loads((directory / 'manifest.json').read_text())
    for filename, expected in manifest['files'].items():
        if file_sha256(directory / filename) != expected:
            raise ValueError('Diagnostic data changed: ' + filename)
    rows = [json.loads(line) for line in (directory / 'rows.jsonl').read_text().splitlines()]
    if len(rows) != 32 or len({r['example_id'] for r in rows}) != 32:
        raise ValueError('Expected 32 distinct diagnostic questions')
    for row in rows:
        ids = tokenizer.encode(row['prompt'], add_special_tokens=False)
        target = tokenizer.encode(' ' + row['answer'], add_special_tokens=False) + [tokenizer.eos_token_id]
        if len(target) != 2 or ids != row['prompt_input_ids'] or row['input_ids'] != ids + target:
            raise ValueError('Prompt/answer tokenization differs')
        if row['labels'] != [-100] * len(ids) + target:
            raise ValueError('Supervision differs')
    return rows, json.loads((directory / 'saved-generation.json').read_text()), manifest


def summarize_paths(output, rows, tokenizer):
    records = json.loads((output / 'records.json').read_text())
    lookup = {(r['mode'], r['example_id']): r for r in records}
    comparisons = []
    for row in rows:
        key = row['example_id']
        reference = lookup['train-b4', key]
        left = torch.load(output / reference['logits_path'], map_location='cpu', weights_only=True)
        for mode in ['eval-b1', 'eval-b4', 'cached-gold-b1']:
            actual = lookup[mode, key]
            right = torch.load(output / actual['logits_path'], map_location='cpu', weights_only=True)
            delta = (left - right).abs()
            comparisons.append({'example_id': key, 'split': row.get('diagnostic_split', 'fixture'),
                'mode': mode, 'max_abs_logits': float(delta.max()),
                'mean_abs_logits': float(delta.mean()),
                'top1_agreement': (left.argmax(-1) == right.argmax(-1)).tolist(),
                'target_nll_delta': [b-a for a,b in zip(reference['token_nll'], actual['token_nll'])]})
    for record in records:
        record['expected_text'] = [tokenizer.decode([i]) for i in record['expected_token_ids']]
        record['predicted_text'] = [tokenizer.decode([i]) for i in record['predicted_token_ids']]
        record['top5_text'] = [[tokenizer.decode([i]) for i in ids] for ids in record['top5_ids']]
    atomic_json(output / 'records.json', records)
    atomic_json(output / 'path-comparisons.json', comparisons)
    return {'questions': len(rows), 'comparisons': len(comparisons),
            'all_top1_agree': all(all(r['top1_agreement']) for r in comparisons),
            'max_abs_logits': max(r['max_abs_logits'] for r in comparisons)}


@app.function(image=image, gpu='A100-40GB', cpu=2, memory=32768, volumes=volumes,
              timeout=1800, retries=0, single_use_containers=True, max_containers=1)
def evaluate(request, checkpoint, metadata_sha256, dataset, manifest_sha256, device='cuda'):
    started = time.time()
    run, output = begin(request, 'b16-acquisition', .5)
    summary = {'complete': False, 'optimizer_updates': 0}
    try:
        parent = initial_checkpoint_source(checkpoint, metadata_sha256, run.name)
        metadata = checkpoint_metadata(parent)
        config = TaalQwen3Config.from_pretrained(parent, local_files_only=True)
        if (metadata['progress']['step'] != 16 or config.memory_chunk_size != 8
                or config.working_memory_size != 128 or config.execution_precision != 'fp32'
                or config.attention_dropout != 0):
            raise ValueError('Expected B16 FP32 C8 KV128 without dropout')
        tokenizer = AutoTokenizer.from_pretrained(parent, local_files_only=True)
        rows, saved, manifest = load_cohort(dataset, manifest_sha256, tokenizer)
        if (manifest['checkpoint_metadata_sha256'] != metadata_sha256
                or manifest['checkpoint_weights_sha256'] != metadata['files']['model.safetensors']):
            raise ValueError('Saved-generation checkpoint differs')
        atomic_json(output / 'request.json', {'request': request, 'checkpoint': checkpoint,
            'metadata_sha256': metadata_sha256, 'manifest_sha256': manifest_sha256,
            'rows': rows, 'saved_generations': saved, 'selection': manifest['selection'],
            'save_traces': True, 'teacher_forced_trace': 'Full vocabulary answer/EOS logits for every execution path',
            'normal_generation_trace': 'Reuse recorded native traces; export native traces for missing normal generations'})
        model = load_model(str(parent), config, dtype=torch.float32).to(device)
        summary['parity'] = diagnose(model, tokenizer, rows, output / 'parity', started + 1500, save_logits=True)
        if not summary['parity']['complete']:
            return summary
        summary['comparisons'] = summarize_paths(output / 'parity', rows, tokenizer)
        missing = [r for r in rows if r['example_id'] not in saved]
        summary['normal_generation_reused'] = len(saved)
        if missing:
            model.eval()
            backend = QwenBackend(model, tokenizer,
                {'checkpoint': checkpoint, 'checkpoint_sha256': metadata['files']['model.safetensors'],
                 'tokenizer': str(parent), 'precision': 'fp32'},
                {'do_sample': False, 'max_new_tokens': 16, 'eos_token_id': tokenizer.eos_token_id})
            benchmark = ControlledBenchmark()
            summary['normal_generation'] = generate(backend, benchmark,
                [benchmark.prepare(r, tokenizer) for r in missing], output / 'normal-generation',
                {'manifest_sha256': manifest_sha256}, 42, True,
                should_stop=lambda: time.time() >= started + 1740)
            if summary['normal_generation'] is None:
                return summary
        if file_sha256(parent / 'training_metadata.json') != metadata_sha256:
            raise ValueError('Protected checkpoint metadata changed')
        summary.update(complete=True, normal_generation_new=len(missing), parent_unchanged=True)
        return summary
    finally:
        finish(output, summary, started)
