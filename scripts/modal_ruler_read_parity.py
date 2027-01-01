"""Bounded same-checkpoint RULER reads intervention and execution-path diagnostic."""
import hashlib
import json
from pathlib import Path
import time

import modal
import torch
from transformers import AutoTokenizer
from architectures.taal.qwen.configuration import TaalQwen3Config
from evaluation.models import load_model
from evaluation.shared.benchmarks import RulerBenchmark
from evaluation.shared.runner import run as evaluate_examples
from evaluation.storage import atomic_json, ensure_manifest, read_results
from scripts.cloud_training import CloudRun
from scripts.external_retrieval_panel_data import evidence_distance
from scripts.modal_batching_pilots import initial_checkpoint_source, TimedAudit
from scripts.modal_benchmark_eos_diagnostic import InitiationBackend, distribution
from scripts.modal_external_retrieval_panel import stage_panel
from scripts.modal_training import artifacts, cache, executions, image, prepare_workspace, volumes
from training.checkpoint_storage import checkpoint_metadata
from utils.precision import precision_context

app = modal.App('taal-ruler-read-parity', include_source=False)


def select_examples(rows, evidence):
    selected = []
    for beyond in (False, True):
        matches = [(row, item) for row, item in zip(rows, evidence) if item['beyond_kv128'] is beyond]
        if len(matches) < 2:
            raise ValueError('Need two inside and two outside cases')
        selected.extend(matches[:2])
    return selected


def logit_summary(logits, tokenizer, answer):
    if not torch.isfinite(logits).all():
        raise ValueError('Non-finite first-token logits')
    eos = tokenizer.eos_token_id
    variants = []
    for text in (answer, ' ' + answer):
        ids = tokenizer.encode(text, add_special_tokens=False)
        digit = next((i for i in ids if any(c.isdigit() for c in tokenizer.decode([i]))), None)
        if digit is None:
            raise ValueError('Numeric reference has no digit token')
        variants.append({'text': text, 'token_ids': ids, 'first_token': distribution(logits, ids[0]),
                         'first_digit_token': distribution(logits, digit),
                         'first_digit_minus_eos': float(logits[digit] - logits[eos])})
    info = distribution(logits, eos)
    info['probability'] = float(logits.float().softmax(-1)[eos])
    return {'top1': int(logits.argmax()), 'top1_text': tokenizer.decode([int(logits.argmax())]),
            'eos': info, 'gold_variants': variants}


@app.function(image=image, gpu='A100-40GB', cpu=2, memory=32768, volumes=volumes,
              timeout=900, retries=0, single_use_containers=True, max_containers=1)
def evaluate(request, checkpoint, metadata_sha256, dataset, manifest_sha256, device='cuda'):
    run = CloudRun(**request)
    if run.hours != .25 or run.attempts != 1:
        raise ValueError('One15-minute diagnostic only')
    if not executions.put('ruler-read-parity:' + run.name, modal.current_function_call_id(), skip_if_exists=True):
        raise ValueError('Already attempted')
    started = time.time(); output = Path('output') / run.name
    summary = {'complete': False, 'conditions': {}, 'planned_generations': 8, 'planned_parity_comparisons': 8}
    try:
        prepare_workspace(run)
        parent = initial_checkpoint_source(checkpoint, metadata_sha256, run.name)
        metadata = checkpoint_metadata(parent)
        config = TaalQwen3Config.from_pretrained(parent, local_files_only=True)
        if metadata['progress']['step'] != 1920 or config.memory_chunk_size != 8 or config.working_memory_size != 128 or config.execution_precision != 'fp32':
            raise ValueError('Expected immutable1920 FP32 C8 KV128')
        if getattr(config, 'attention_dropout', 0) != 0:
            raise ValueError('Nonzero dropout prevents same-token comparison')
        output.mkdir(parents=True, exist_ok=True)
        panels, manifest = stage_panel(dataset, output / 'dataset', manifest_sha256, True)
        tokenizer = AutoTokenizer.from_pretrained(parent, local_files_only=True)
        evidence = [evidence_distance(row, tokenizer, 'ruler') for row in panels['ruler']]
        if evidence != manifest['panels']['ruler']['evidence']:
            raise ValueError('Evidence differs from checkpoint tokenizer')
        selected = select_examples(panels['ruler'], evidence)
        benchmark = RulerBenchmark('niah_single_1')
        examples = [benchmark.prepare(row, tokenizer) for row, _ in selected]
        ensure_manifest(output / 'request.json', {'run': request, 'checkpoint': str(parent),
            'metadata_sha256': metadata_sha256, 'weights_sha256': metadata['files']['model.safetensors'],
            'panel_manifest_sha256': manifest_sha256, 'selection': [dict(example_id=e.example_id, **item) for e, (_, item) in zip(examples, selected)],
            'selection_rule': 'First two inside, then first two outside in frozen source order; no outcome selection',
            'generation_budget': 32, 'protocol': 'Short-budget diagnostic, not official128-token benchmark score',
            'read_scope': 'Whole episode; normal writes enabled, downstream writes may change with reads',
            'full_mode': 'train mode, no_grad, use_cache=False, logits_to_keep=1; fresh state, no optimizer/backward',
            'cached_mode': 'Actual eval-mode generation prefill, default execution blockKV128, fresh state',
            'precision': 'FP32 with TF32 off for BOTH paths', 'save_traces': True,
            'hard_seconds': 900, 'soft_seconds': 780, 'reservation_usd': 1})
        model = load_model(str(parent), config, dtype=torch.float32).to(device).eval()
        stop = TimedAudit(started + 780)
        provenance = {'checkpoint': str(parent), 'tokenizer': str(parent), 'checkpoint_sha256': metadata['files']['model.safetensors'],
                      'metadata_sha256': metadata_sha256, 'source_sha256': run.source_sha256, 'precision': 'fp32'}
        for scale in (1., 0.):
            if stop.stopped(): break
            name = 'reads-on' if scale else 'reads-off'; dest = output / name
            backend = InitiationBackend(model, tokenizer, provenance, {'max_new_tokens': 32, 'do_sample': False}, memory_read_scale=scale)
            backend.first_logits = {}
            with precision_context(torch.device(device), 'fp32'):
                atomic_json(dest / 'execution-precision.json', {'matmul_tf32': torch.backends.cuda.matmul.allow_tf32,
                    'cudnn_tf32': torch.backends.cudnn.allow_tf32, 'matmul_precision': torch.get_float32_matmul_precision()})
                scores = evaluate_examples(backend, benchmark, examples, dest,
                    dataset_identity={'sha256': manifest['files']['ruler']['sha256'], 'protocol': 'first2inside2outside-short32'},
                    seed=42, save_traces=True, should_stop=stop.stopped, generation_batch_size=1)
                probes = []
                for e in examples:
                    if stop.stopped() or e.example_id not in backend.first_logits: break
                    cached = backend.first_logits[e.example_id]
                    probe = {'example_id': e.example_id, 'prompt_sha256': hashlib.sha256(json.dumps(list(e.prompt.token_ids)).encode()).hexdigest(),
                             'memory_read_scale': scale, 'cached': logit_summary(cached, tokenizer, e.references[0])}
                    try:
                        model.train()
                        with torch.no_grad():
                            full = model(torch.tensor([e.prompt.token_ids], device=device), use_cache=False,
                                         logits_to_keep=1, memory_read_scale=scale).logits[0, -1].detach().float().cpu()
                        torch.save({'cached': cached, 'full': full, 'example_id': e.example_id, 'prompt_sha256': probe['prompt_sha256']}, dest / ('first-logits-' + e.example_id + '.pt'))
                        probe.update(status='completed', full=logit_summary(full, tokenizer, e.references[0]),
                            max_abs=float((full-cached).abs().max()), mean_abs=float((full-cached).abs().mean()),
                            probability_total_variation=float((full.softmax(-1)-cached.softmax(-1)).abs().sum()/2))
                    except Exception as error:
                        probe.update(status='error', error_type=type(error).__name__, error=str(error))
                    finally: model.eval()
                    probes.append(probe)
                    atomic_json(dest / 'first-logits-parity.json', probes)
            predictions = read_results(dest / 'predictions.jsonl', 'example_id')
            summary['conditions'][name] = {'generation_complete': scores is not None, 'generations': len(predictions),
                'parity_complete': len(probes)==4 and all(p['status']=='completed' for p in probes), 'parity_count': len(probes), 'diagnostic_scores': scores}
            atomic_json(output / 'summary.json', summary); artifacts.commit()
        summary['complete'] = len(summary['conditions'])==2 and all(c['generation_complete'] and c['generations']==4 and c['parity_complete'] for c in summary['conditions'].values())
        return summary
    finally:
        summary['wall_seconds'] = time.time()-started
        output.mkdir(parents=True, exist_ok=True); atomic_json(output/'summary.json', summary)
        artifacts.commit(); cache.commit()
