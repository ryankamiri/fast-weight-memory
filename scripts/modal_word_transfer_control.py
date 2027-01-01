"""Bounded selected-success word transfer audit; no training."""
import copy
import hashlib
import json
from pathlib import Path
import time

import modal
import torch
from transformers import AutoTokenizer

from architectures.taal.qwen.configuration import TaalQwen3Config
from data.legacy.varied_retrieval import render, VariedRetrievalConfig
from evaluation.models import load_model
from evaluation.storage import atomic_json, ensure_manifest, file_sha256, read_results
from scripts.cloud_training import CloudRun
from scripts.modal_batching_pilots import initial_checkpoint_source, TimedAudit
from scripts.modal_training import artifacts, executions, image, prepare_workspace, volumes
from scripts.varied_retrieval import generation
from scripts.varied_retrieval_early_audit import counterfactual_pairs

app = modal.App('taal-word-binding-transfer-control', include_source=False)
FILLER = 'A visitor walked beside the library. Several chairs stood near the entrance. The afternoon passed without an event. '


def rerender(tokenizer, row, value, filler, family, condition, donor=None):
    metadata = copy.deepcopy(row['metadata'])
    metadata.update(condition=condition, source_example_id=row['example_id'],
                    donor_example_id=donor, original_answer=row['answer'],
                    donor_answer=value if donor else None, value_exposure='known-training-value')
    if condition == 'new-filler':
        metadata['filler_source'] = 'neutral-synthetic-transfer'
    for key in ('document_sha256', 'context_sha256', 'filler_sha256', 'source_token_start',
                'source_token_end', 'filler_token_start'):
        metadata.pop(key, None)
    metadata['filler_sha256'] = hashlib.sha256(filler.encode()).hexdigest()
    config = VariedRetrievalConfig(kv_window=128, max_sequence_tokens=1024)
    return render(tokenizer, config, family, metadata['query_key'], value,
                  metadata['prefact_text'], filler, metadata['template'],
                  metadata['question_template'], metadata)


def validate_intervention(original, changed, require_same_filler):
    left, right = original['metadata'], changed['metadata']
    if (left['query_key'] != right['query_key'] or left['prefact_text'] != right['prefact_text']
            or left['question_template'] != right['question_template']
            or left['fact_token_spans'] != right['fact_token_spans']
            or left['query_start_token'] != right['query_start_token']
            or left['verified_gap_tokens'] != right['verified_gap_tokens']
            or right['verified_gap_tokens'] <= 128
            or len(original['prompt_input_ids']) != len(changed['prompt_input_ids'])
            or left['answer_token_count'] != right['answer_token_count']):
        raise ValueError('Intervention changes controlled length, location, query or eviction')
    a, b = left['fact_token_spans'][0]
    if original['prompt_input_ids'][:a] != changed['prompt_input_ids'][:a]:
        raise ValueError('Prefix changed')
    if require_same_filler:
        if left['filler_text'] != right['filler_text'] or original['prompt_input_ids'][b:] != changed['prompt_input_ids'][b:]:
            raise ValueError('Remap must change only fact tokens')
    elif original['prompt_input_ids'][:b] != changed['prompt_input_ids'][:b]:
        raise ValueError('Filler intervention changed the fact')
    q = left['query_start_token']
    if original['prompt_input_ids'][q:] != changed['prompt_input_ids'][q:]:
        raise ValueError('Query tokens changed')


def build_cohorts(tokenizer, rows, predictions, family_count=8):
    families = {}
    for row in rows:
        if row['metadata']['answer_kind'] == 'words':
            families.setdefault(row['group_id'], []).append(row)
    eligible = []
    for family, pair in sorted(families.items()):
        pair = sorted(pair, key=lambda row: row['example_id'])
        if (len(pair) == 2 and all(predictions.get(r['example_id'], {}).get('hypothesis', '').strip() == r['answer'] for r in pair)
                and len({r['metadata']['answer_token_count'] for r in pair}) == 1):
            eligible.append((family, pair))
    # First sorted equal-token successful families. Shared length enables a
    # deterministic cyclic donor assignment without retokenization confounds.
    length_groups = {}
    for family, pair in eligible:
        length_groups.setdefault(pair[0]['metadata']['answer_token_count'], []).append((family, pair))
    groups = [group for group in length_groups.values() if len(group) >= family_count]
    if not groups:
        raise ValueError('Insufficient successful equal-token families')
    selected = min(groups, key=lambda group: group[0][0])[:family_count]
    cohorts = {'original': [], 'known-value-remap': [], 'new-filler': []}
    training_prompts = {tuple(row['prompt_input_ids']) for row in rows}
    filler_ids = tokenizer.encode(FILLER * 160, add_special_tokens=False)
    selection = []
    for index, (family, pair) in enumerate(selected):
        donor_family, donors = selected[(index + 1) % len(selected)]
        selection.append({'source_family': family, 'donor_family': donor_family,
                          'source_ids': [r['example_id'] for r in pair],
                          'donor_ids': [r['example_id'] for r in donors]})
        for row, donor in zip(pair, donors, strict=True):
            md = row['metadata']
            reconstructed = rerender(tokenizer, row, row['answer'], md['filler_text'], family, 'original')
            if reconstructed['input_ids'] != row['input_ids']:
                raise ValueError('Original row does not reproduce through canonical renderer')
            original = copy.deepcopy(row)
            original['metadata']['condition'] = 'original'
            cohorts['original'].append(original)
            remap = rerender(tokenizer, row, donor['answer'], md['filler_text'],
                             family + '-known-remap', 'known-value-remap', donor['example_id'])
            validate_intervention(row, remap, True)
            if (donor['answer'] == row['answer'] or donor['answer'] in md['filler_text']
                    or donor['answer'] in md['prefact_text']):
                raise ValueError('Donor value duplicates or leaks outside fact')
            cohorts['known-value-remap'].append(remap)
            count = md['verified_gap_tokens']
            for _ in range(20):
                leading = md['filler_text'][:len(md['filler_text']) - len(md['filler_text'].lstrip())]
                filler = leading + tokenizer.decode(filler_ids[:count], skip_special_tokens=True)
                changed = rerender(tokenizer, row, row['answer'], filler, family + '-new-filler', 'new-filler')
                delta = md['verified_gap_tokens'] - changed['metadata']['verified_gap_tokens']
                if delta == 0:
                    break
                count += delta
            validate_intervention(row, changed, False)
            if row['answer'] in filler or filler == md['filler_text']:
                raise ValueError('New filler is unchanged or leaks answer')
            cohorts['new-filler'].append(changed)
    for condition in ('known-value-remap', 'new-filler'):
        prompts = [tuple(r['prompt_input_ids']) for r in cohorts[condition]]
        if len(set(prompts)) != len(prompts) or any(prompt in training_prompts for prompt in prompts):
            raise ValueError('Transfer prompts duplicate training or each other')
    return cohorts, {'selection': selection, 'eligible_successful_families': len(eligible),
                    'rule': 'Sorted successful word families, first shared token-length group with eight; cyclic cross-family donor pairs',
                    'scope': 'Conditioned on training success; not an unbiased generalization accuracy estimate'}


@app.function(image=image, gpu='A100-40GB', cpu=2, memory=32768, volumes=volumes,
              timeout=1800, retries=0, single_use_containers=True, max_containers=1)
def audit_transfer(request, checkpoint, metadata_sha256, train_path, train_sha256,
                   predictions_path, predictions_sha256, device='cuda'):
    run = CloudRun(**request)
    if run.hours != .5 or run.attempts != 1:
        raise ValueError('One30-minute audit only')
    if not executions.put(f'word-transfer:{run.name}', modal.current_function_call_id(), skip_if_exists=True):
        raise ValueError('Duplicate audit')
    started = time.time(); prepare_workspace(run)
    parent = initial_checkpoint_source(checkpoint, metadata_sha256, run.name)
    train_path, predictions_path = Path(train_path), Path(predictions_path)
    if file_sha256(train_path) != train_sha256 or file_sha256(predictions_path) != predictions_sha256:
        raise ValueError('Frozen rows/predictions changed')
    rows = [json.loads(line) for line in train_path.read_text().splitlines()]
    predictions = read_results(predictions_path, 'example_id')
    tokenizer = AutoTokenizer.from_pretrained(parent, local_files_only=True)
    cohorts, selection = build_cohorts(tokenizer, rows, predictions)
    output = Path('output') / run.name; output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / 'cohorts.json', cohorts)
    manifest = output / 'manifest.json'
    ensure_manifest(manifest, {'run': request, 'selection': selection, 'train_sha256': train_sha256,
                              'predictions_sha256': predictions_sha256, 'planned_generations': 96,
                              'read_intervention': 'Whole episode, including prefix; not query-only and downstream writes may change',
                              'max_new_tokens': 32, 'hard_seconds': 1800, 'cohorts_sha256': file_sha256(output / 'cohorts.json')})
    config = TaalQwen3Config.from_pretrained(parent)
    if config.memory_chunk_size != 8 or config.execution_precision != 'fp32' or config.working_memory_size != 128:
        raise ValueError('Expected current C8 FP32 KV128 checkpoint')
    model = load_model(str(parent), config, dtype=torch.float32).to(device).eval()
    provenance = {'checkpoint': str(parent), 'checkpoint_sha256': file_sha256(parent / 'model.safetensors'),
                  'tokenizer': str(parent), 'source_sha256': run.source_sha256, 'precision': 'fp32'}
    summary = {'complete': False, 'selection': selection, 'conditions': {}, 'planned_generations': 96,
               'read_intervention': 'Whole-episode memory_read_scale; writes may change through downstream representations'}
    try:
        for condition, cohort in cohorts.items():
            for name, scale in (('reads-on', 1.0), ('reads-off', 0.0)):
                path = output / condition / name
                if not generation(model, tokenizer, provenance, cohort, path, TimedAudit(started + 1750),
                                  scale, manifest, max_new_tokens=32, generation_batch_size=4):
                    return summary
                predictions = read_results(path / 'predictions.jsonl', 'example_id')
                comparisons = [{'example_id': row['example_id'], 'answer': row['answer'],
                    'original_answer': row['metadata'].get('original_answer', row['answer']),
                    'donor_example_id': row['metadata'].get('donor_example_id'),
                    'hypothesis': predictions[row['example_id']]['hypothesis'],
                    'target_correct': predictions[row['example_id']]['hypothesis'].strip() == row['answer'],
                    'original_value_returned': predictions[row['example_id']]['hypothesis'].strip() ==
                        row['metadata'].get('original_answer', row['answer'])} for row in cohort]
                atomic_json(path / 'transfer-comparisons.json', comparisons)
                summary['conditions'][condition + '/' + name] = {
                    'accuracy': json.loads((path / 'accuracy.json').read_text()),
                    'pairs': counterfactual_pairs(cohort, predictions),
                    'original_value_returned': sum(r['original_value_returned'] for r in comparisons)}
        summary['complete'] = True
        return summary
    finally:
        summary['wall_seconds'] = time.time() - started
        atomic_json(output / 'summary.json', summary)
        artifacts.commit()
