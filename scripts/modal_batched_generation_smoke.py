"""Bounded learned-checkpoint parity and cost test for equal-length generation.

Deploy with: uv run modal deploy -m scripts.modal_batched_generation_smoke
No training and no changes to existing serial evaluation entry points.
"""
from collections import defaultdict
import json
import math
from pathlib import Path
import time

import modal
import torch

from evaluation.shared.batched_generation import capture_equal_length_generation
from evaluation.shared.generation import capture_generation
from evaluation.storage import atomic_json, file_sha256
from evaluation.taal.trace_contract import TraceEpisode
from evaluation.taal.trace_export import TaalTraceExporter, make_trace_tokens
from scripts.cloud_training import CloudRun
from scripts.modal_training import artifacts, image, prepare_workspace, volumes

app = modal.App('taal-equal-length-generation-smoke', include_source=False)
PARENT = 'checkpoints/rms-tiny-binding-eos1-b4-20261201/step-16-immutable'
PARENT_SHA = '70978059ab7cd09760ed0822cbadd15bf5324f34255bdf1ae9bfef1d6566db7d'
COHORTS = 'output/multiepoch-frozen-cohorts-20261201/cohorts.json'
COHORTS_SHA = 'cd02bc4029ff729fa62c73d55bb191f468bc3f06c1639776fbd1b15c1bd57454'


def select_rows(cohorts):
    # New-key cases retain learned values/filler. Distinct real prompts only;
    # the four trained-regression rows have only two prompts of each length.
    buckets = defaultdict(list)
    for row in cohorts['new_keys']:
        if len(row['prompt_input_ids']) <= 320:
            buckets[len(row['prompt_input_ids'])].append(row)
    eligible = [(length, rows) for length, rows in buckets.items() if len(rows) >= 4]
    if not eligible:
        raise ValueError('Frozen new-key cohort has no four equal-length prompts')
    _, rows = min(eligible, key=lambda item: (-len(item[1]), item[0]))
    rows = sorted(rows, key=lambda row: row['example_id'])[:8]
    if len({tuple(row['prompt_input_ids']) for row in rows}) != len(rows):
        raise ValueError('Duplicate prompts cannot substitute for independent rows')
    return rows


def measure(model, tokenizer, rows, B, destination, max_new_tokens=8):
    if B not in (1, 4, 8) or len(rows) != B:
        raise ValueError('Each measurement must have exactly B registered rows')
    device = next(model.parameters()).device
    synchronize = torch.cuda.synchronize if device.type == 'cuda' else lambda: None
    synchronize()
    started = time.perf_counter()
    block = min(128, model.config.working_memory_size)
    if B == 1:
        capture = capture_generation(model, torch.tensor([rows[0]['prompt_input_ids']], device=device),
            {'max_new_tokens': max_new_tokens, 'do_sample': False, 'execution_block_size': block}, True)
        generated, reasons, recorders = [capture.token_ids], [capture.stop_reason], [capture.recorder]
    else:
        capture = capture_equal_length_generation(model, [row['prompt_input_ids'] for row in rows],
                                                   max_new_tokens, execution_block_size=block)
        generated, reasons, recorders = capture.token_ids, capture.stop_reasons, capture.recorders
    exporter = TaalTraceExporter(destination, run_metadata={'purpose': 'equal-length-generation-parity'})
    result = []
    for row, token_ids, reason, recorder in zip(rows, generated, reasons, recorders, strict=True):
        prompt_ids = row['prompt_input_ids']
        tokens = make_trace_tokens(prompt_ids, tokenizer) + make_trace_tokens(
            token_ids, tokenizer, offset=len(prompt_ids), phase='generated')
        episode = TraceEpisode(run_id='equal-length-smoke', example_id=row['example_id'],
            condition_id='same-checkpoint', checkpoint=PARENT, tokenizer_id=PARENT,
            tokens=tokens, writes=recorder.writes, reads=recorder.reads,
            internal_prefixes=recorder.internal_prefixes,
            outcome={'generated_token_ids': token_ids, 'stop_reason': reason})
        exporter.export(episode)
        result.append({'example_id': row['example_id'], 'generated_token_ids': token_ids,
                       'stop_reason': reason, 'trace': episode.to_dict()})
    synchronize()
    return {'B': B, 'generation_seconds': capture.seconds,
            'wall_with_trace_export_seconds': time.perf_counter() - started,
            'peak_allocated_bytes': (torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None),
            'rows': result}


def compare(serial, batched, atol=2e-5, rtol=2e-4):
    reference = {row['example_id']: row for measurement in serial for row in measurement['rows']}
    mismatches = []
    max_absolute = 0.0
    max_relative = 0.0
    for row in batched['rows']:
        expected = reference[row['example_id']]
        for field in ('generated_token_ids', 'stop_reason'):
            if row[field] != expected[field]:
                mismatches.append({'example_id': row['example_id'], 'field': field})
        for field in ('writes', 'reads', 'internal_prefixes'):
            actual_events, expected_events = row['trace'][field], expected['trace'][field]
            if len(actual_events) != len(expected_events):
                mismatches.append({'example_id': row['example_id'], 'field': field, 'reason': 'event_count'})
                continue
            for index, (actual, target) in enumerate(zip(actual_events, expected_events, strict=True)):
                for key, value in actual.items():
                    baseline = target[key]
                    if isinstance(value, float) and isinstance(baseline, float):
                        finite = math.isfinite(value) and math.isfinite(baseline)
                        difference = abs(value - baseline) if finite else float('inf')
                        if finite:
                            max_absolute = max(max_absolute, difference)
                            max_relative = max(max_relative, difference / max(abs(baseline), atol))
                        matched = finite and difference <= atol + rtol * abs(baseline)
                    else:
                        matched = value == baseline
                    if not matched:
                        mismatches.append({'example_id': row['example_id'], 'field': field,
                                           'index': index, 'metric': key})
    serial_seconds = sum(item['wall_with_trace_export_seconds'] for item in serial)
    return {'passed': not mismatches, 'mismatch_count': len(mismatches), 'first_mismatches': mismatches[:20],
            'atol': atol, 'rtol': rtol, 'max_trace_absolute_error': max_absolute,
            'max_trace_relative_error': max_relative,
            'serial_wall_with_export_seconds': serial_seconds,
            'batch_wall_with_export_seconds': batched['wall_with_trace_export_seconds'],
            'speedup': serial_seconds / batched['wall_with_trace_export_seconds'],
            'same_gpu_cost_fraction': batched['wall_with_trace_export_seconds'] / serial_seconds}


@app.function(image=image, gpu='A100-40GB', cpu=2, memory=32768, volumes=volumes,
              timeout=300, retries=0, single_use_containers=True, max_containers=1)
def benchmark(request, try_b8=True, device="cuda"):
    from transformers import AutoTokenizer
    from architectures.taal.qwen.configuration import TaalQwen3Config
    from evaluation.models import load_model
    from scripts.modal_learned_parity import checkpoint_receipt

    started = time.monotonic()
    run = CloudRun(**request)
    prepare_workspace(run)
    receipt = checkpoint_receipt(Path(PARENT), PARENT_SHA)
    if file_sha256(Path(COHORTS)) != COHORTS_SHA:
        raise ValueError('Frozen cohort changed')
    rows = select_rows(json.loads(Path(COHORTS).read_text()))
    output = Path('output') / run.name
    output.mkdir(parents=True, exist_ok=True)
    report = {'complete': False, 'checkpoint': receipt, 'cohorts_sha256': COHORTS_SHA,
              'cohort': 'new_keys', 'prompt_length': len(rows[0]['prompt_input_ids']),
              'max_new_tokens': 8, 'selected_ids': [row['example_id'] for row in rows],
              'scope': 'Small speed/parity smoke, not an accuracy benchmark', 'comparisons': {}}
    atomic_json(output / 'request.json', report)
    tokenizer = AutoTokenizer.from_pretrained(PARENT, local_files_only=True)
    model = load_model(PARENT, TaalQwen3Config.from_pretrained(PARENT), dtype=torch.float32).to(device).eval()
    with torch.inference_mode():
        model.prefill(torch.tensor([[1, 2, 3]], device=device))
    serial = []
    try:
        for index, row in enumerate(rows[:4]):
            if time.monotonic() - started > 220:
                raise TimeoutError('Insufficient remaining time for B4 comparison')
            serial.append(measure(model, tokenizer, [row], 1, output / f'b1-{index}'))
        batched = measure(model, tokenizer, rows[:4], 4, output / 'b4')
        report['comparisons']['B4'] = compare(serial, batched)
        report['B4_peak_allocated_bytes'] = batched['peak_allocated_bytes']
        report['B1_peak_allocated_bytes'] = max((item['peak_allocated_bytes'] for item in serial if item['peak_allocated_bytes'] is not None), default=None)
        report['B1_results'] = [{key: value for key, value in row.items() if key != 'trace'}
                                for item in serial for row in item['rows']]
        atomic_json(output / 'results.json', report)
        artifacts.commit()
        # Optional expansion requires room for four more serial examples plus B8.
        # Estimate conservatively from measured serial time; do not crowd the deadline.
        serial_wall = sum(item['wall_with_trace_export_seconds'] for item in serial)
        needed = 2 * serial_wall + 20
        if (try_b8 and len(rows) == 8 and report['comparisons']['B4']['passed']
                and time.monotonic() - started + needed < 270):
            for index, row in enumerate(rows[4:], start=4):
                serial.append(measure(model, tokenizer, [row], 1, output / f'b1-{index}'))
            batch8 = measure(model, tokenizer, rows, 8, output / 'b8')
            report['comparisons']['B8'] = compare(serial, batch8)
            report['B8_peak_allocated_bytes'] = batch8['peak_allocated_bytes']
        else:
            report['B8_skipped'] = 'Time budget, insufficient distinct rows, or B4 parity did not pass'
        report['complete'] = True
    finally:
        report['wall_seconds'] = time.monotonic() - started
        atomic_json(output / 'results.json', report)
        artifacts.commit()
    return report
