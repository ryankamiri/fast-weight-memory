"""Five-minute A100 check: original versus deferred trace materialization."""
import json
from pathlib import Path
import time

import modal
import torch

from evaluation.storage import atomic_json
from scripts.cloud_training import CloudRun
from scripts.modal_training import artifacts, image, prepare_workspace, volumes

app = modal.App('taal-trace-buffer-smoke', include_source=False)


def capture(model, tokenizer, row, recorder_type, destination):
    from evaluation.taal.trace_contract import TraceEpisode
    from evaluation.taal.trace_export import TaalTraceExporter, make_trace_tokens

    # No sampling: both observers process identical prompt and continuation IDs.
    prompt_ids = row['prompt_input_ids']
    forced = tokenizer.encode(' The record is stored in the archive.', add_special_tokens=False)
    forced = (forced * 8)[:8]
    device = next(model.parameters()).device
    synchronize = torch.cuda.synchronize if device.type == 'cuda' else lambda: None
    synchronize()
    started = time.perf_counter()
    recorder = recorder_type(model, list(range(len(model.model.layers))), len(prompt_ids) + 8)
    logits = []
    with torch.inference_mode(), recorder:
        output = model.prefill(torch.tensor([prompt_ids], device=device), execution_block_size=min(128, model.config.working_memory_size))
        logits.append(output.logits.detach())
        for token in forced:
            output = model(torch.tensor([[token]], device=device), state=output.state,
                           use_cache=True, prepend_memory_tokens=False, logits_to_keep=1)
            logits.append(output.logits.detach())
    synchronize()
    generation_seconds = time.perf_counter() - started
    tokens = make_trace_tokens(prompt_ids, tokenizer) + make_trace_tokens(
        forced, tokenizer, offset=len(prompt_ids), phase='generated')
    episode = TraceEpisode(run_id='trace-buffer-smoke', example_id=row['example_id'],
                           condition_id='identical-tokens', checkpoint='same-loaded-checkpoint',
                           tokenizer_id='same-tokenizer', tokens=tokens, writes=recorder.writes,
                           reads=recorder.reads, internal_prefixes=recorder.internal_prefixes,
                           outcome={'forced_decode_tokens': 8})
    exporter = TaalTraceExporter(destination, run_metadata={'purpose': 'trace-buffer-parity'})
    exporter.export(episode)
    synchronize()
    return {'generation_seconds': generation_seconds,
            'generation_materialization_export_seconds': time.perf_counter() - started,
            'trace': episode.to_dict(), 'logits': logits,
            'buffer': getattr(recorder, 'buffer_stats', None)}


@app.function(image=image, gpu='A100-40GB', cpu=2, memory=32768, volumes=volumes,
              timeout=300, retries=0, single_use_containers=True, max_containers=1)
def benchmark(request, checkpoint, weights_sha256):
    from transformers import AutoTokenizer
    from architectures.taal.qwen.configuration import TaalQwen3Config
    from evaluation.models import load_model
    from evaluation.taal.trace_export import TaalTraceRecorder
    from scripts.modal_learned_parity import checkpoint_receipt
    from scripts.trace_reference_legacy import TaalTraceRecorder as OriginalRecorder

    started = time.monotonic()
    run = CloudRun(**request)
    prepare_workspace(run)
    receipt = checkpoint_receipt(Path(checkpoint), weights_sha256)
    output_path = Path('output') / run.name
    output_path.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in Path('data/varied_retrieval/train.jsonl').read_text().splitlines()]
    selected = []
    for kind in ('words', 'number'):
        selected.append(next(row for row in rows if row['metadata']['answer_kind'] == kind
                             and len(row['input_ids']) <= 320))
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = load_model(checkpoint, TaalQwen3Config.from_pretrained(checkpoint),
                       dtype=torch.float32).to('cuda').eval()
    # One tiny warmup outside timing, shared by both conditions.
    with torch.inference_mode():
        model.prefill(torch.tensor([[1, 2, 3]], device='cuda'))
    results = []
    for index, row in enumerate(selected):
        if time.monotonic() - started > 220:
            raise TimeoutError('Insufficient time for another paired trace smoke')
        order = [('original', OriginalRecorder), ('deferred', TaalTraceRecorder)]
        if index % 2:
            order.reverse()
        captures = {}
        for name, recorder in order:
            captures[name] = capture(model, tokenizer, row, recorder, output_path / f'row{index}-{name}')
        original, deferred = captures['original'], captures['deferred']
        if original['trace'] != deferred['trace']:
            raise AssertionError('Original/deferred trace dictionaries differ')
        for left, right in zip(original['logits'], deferred['logits'], strict=True):
            torch.testing.assert_close(left, right, atol=0, rtol=0)
        results.append({'example_id': row['example_id'], 'answer_kind': row['metadata']['answer_kind'],
                        'order': [name for name, _ in order], 'exact_trace_and_logits_parity': True,
                        'conditions': {name: {key: value for key, value in capture_result.items()
                                              if key not in ('trace', 'logits')}
                                       for name, capture_result in captures.items()}})
        atomic_json(output_path / 'results.json', {'checkpoint': receipt, 'rows': results,
                    'wall_seconds': time.monotonic() - started, 'complete': len(results) == 2})
        artifacts.commit()
    return results
