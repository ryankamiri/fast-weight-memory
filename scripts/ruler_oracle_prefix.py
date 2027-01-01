"""Gold-prefix continuation controls using ordinary shared-evaluation generation."""
import time

from evaluation.shared.benchmarks import RulerBenchmark
from evaluation.shared.contracts import Example, Prompt
from evaluation.shared.runner import run
from evaluation.storage import atomic_json, read_results


def select_rows(rows, tokenizer, window=128):
    groups = {'visible': [], 'evicted': []}
    for row in rows:
        digits = tokenizer.encode(row['answer'], add_special_tokens=False)
        if len(digits) != 7 or any(tokenizer.decode([token]) != digit for token, digit in zip(digits, row['answer'])):
            raise ValueError('Seven singleton digit tokens required')
        ids = row['prompt_input_ids']; boundary = len(ids) - window
        spans = [(i, i+7) for i in range(len(ids)-6) if ids[i:i+7] == digits]
        if len(spans) != 1:
            raise ValueError('Expected one actual seven-digit value span')
        start, end = spans[0]
        if start >= boundary:
            groups['visible'].append(row)
        elif end <= boundary:
            groups['evicted'].append(row)
    if len(groups['visible']) < 4 or len(groups['evicted']) < 8:
        raise ValueError('Insufficient visible/evicted controls')
    return [(kind, row) for kind, count in [('visible', 4), ('evicted', 8)] for row in groups[kind][:count]]


def examples_for_prefix(selected, tokenizer, prefix_digits):
    if prefix_digits not in (0, 1, 3, 6):
        raise ValueError('Only planned prefix lengths allowed')
    examples = []
    for visibility, row in selected:
        answer = row['answer']; original = list(row['prompt_input_ids'])
        full = tokenizer.encode(' ' + answer, add_special_tokens=False)
        digits = tokenizer.encode(answer, add_special_tokens=False)
        if len(full) != 8 or full[1:] != digits or not tokenizer.decode(full[:1]).isspace():
            raise ValueError('Gold prefix space/digit segmentation changed')
        supplied = full[:prefix_digits+1] if prefix_digits else []
        examples.append(Example(row['example_id'], Prompt(tuple(original + supplied)), (answer[prefix_digits:],),
            {'visibility': visibility, 'prefix_digits': prefix_digits, 'gold_answer': answer,
             'supplied_token_ids': supplied, 'original_prompt_tokens': len(original),
             'intervention': 'Gold prefix enters normal KV and memory; not an isolated memory read'}, None))
    return examples


def suffix_scores(predictions, examples):
    expected = {example.example_id: example for example in examples}
    records = []
    for identity, prediction in predictions.items():
        example = expected[identity]
        text = prediction['hypothesis'].strip(); target = example.references[0]
        prefix = example.metadata['prefix_digits']
        records.append({'example_id': identity, 'visibility': example.metadata['visibility'], 'prefix_digits': prefix,
            'gold_answer': example.metadata['gold_answer'], 'expected_suffix': target, 'output': prediction['hypothesis'],
            'suffix_exact': text == target, 'stop_reason': prediction['stop_reason'],
            'remaining_position_matches': [{'digit_position': prefix+i+1, 'correct': i < len(text) and text[i] == digit} for i, digit in enumerate(target)],
            'supplied_prefix_positions_not_scored': prefix})
    return records


def evaluate_conditions(backend_factory, tokenizer, selected, output, deadline):
    """Core48 first; optional24 whole-episode reads-off runs only with time left."""
    conditions = [(1., k) for k in (0, 1, 3, 6)] + [(0., k) for k in (0, 6)]
    result = {'complete_core': False, 'complete_optional': False, 'conditions': {}}
    durations = []
    for scale, prefix in conditions:
        remaining = deadline - time.time()
        estimate = max(durations, default=90.)
        if remaining < estimate + 20:
            result['stop_reason'] = 'Insufficient remaining time for another bounded condition'
            break
        examples = examples_for_prefix(selected, tokenizer, prefix)
        name = ('reads-on' if scale else 'reads-off') + '-prefix' + str(prefix)
        destination = output / name; started = time.time()
        backend = backend_factory(scale)
        run(backend, RulerBenchmark('niah_single_1'), examples, destination,
            dataset_identity={'diagnostic': 'oracle-prefix', 'prefix_digits': prefix, 'memory_read_scale': scale},
            seed=42, save_traces=True, should_stop=lambda: time.time() >= deadline,
            generation_batch_size=4)
        predictions = read_results(destination / 'predictions.jsonl', 'example_id')
        scored = suffix_scores(predictions, examples)
        zero_name = ('reads-on' if scale else 'reads-off') + '-prefix0'
        zero_rows = {row['example_id']: row for row in result['conditions'].get(zero_name, {}).get('records', [])}
        for row in scored:
            reference = zero_rows.get(row['example_id'])
            row['zero_prefix_matched_remaining_positions'] = ([item for item in reference['remaining_position_matches'] if item['digit_position'] > prefix] if reference else None)
            row['uniform_digit_suffix_reference'] = 10.0 ** -(7-prefix)
        duration = time.time()-started;durations.append(duration)
        result['conditions'][name] = {'complete': len(predictions) == len(examples), 'planned': 12,
            'completed': len(predictions), 'seconds': duration, 'suffix_exact': sum(x['suffix_exact'] for x in scored),
            'records': scored, 'scoring_warning': 'Use suffix_exact, not substring score. Suffix tasks differ: uniform digit reference is 10% for one remaining digit versus 1e-7 for seven; neither is an empirical chance baseline or memory proof.'}
        atomic_json(destination / 'suffix-scores.json', result['conditions'][name])
        atomic_json(output / 'summary.json', result)
        if len(predictions) != len(examples):
            break
    result['complete_core'] = all(result['conditions'].get('reads-on-prefix'+str(k), {}).get('complete', False) for k in (0,1,3,6))
    result['complete_optional'] = all(result['conditions'].get('reads-off-prefix'+str(k), {}).get('complete', False) for k in (0,6))
    return result
