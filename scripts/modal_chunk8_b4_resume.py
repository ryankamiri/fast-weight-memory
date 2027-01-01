"""One matched-presentation B4 branch; deploy only after budget review."""
import json
import math
import statistics
from pathlib import Path
import time

import modal
import torch
import yaml

from data.retrieval import load_retrieval_splits
from evaluation.storage import atomic_json, ensure_manifest
from scripts.cloud_training import CloudRun
from scripts.modal_batching_pilots import initial_checkpoint_source, train_until_deadline
from scripts.modal_chunk8_continuation import audit_stage
from scripts.modal_chunk8_lr_resume import fork_resume_checkpoint
from scripts.modal_training import artifacts, cache, executions, image, prepare_workspace, volumes
from training.checkpoint_storage import checkpoint_metadata, copy_checkpoint
from training.config import load_config

app = modal.App('taal-chunk8-b4-matched-presentations', include_source=False)


def project_remaining(metrics_path, completed_updates, inclusive_seconds, remaining_updates, available_seconds):
    timings = {}
    if metrics_path.exists():
        for line in metrics_path.read_text().splitlines():
            try:
                metrics = json.loads(line).get('metrics', {})
            except json.JSONDecodeError:
                continue
            step = metrics.get('train/step')
            value = metrics.get('timing/update_wall_s_excluding_probes_checkpoints')
            if (isinstance(step, int) and 256 < step <= 256 + completed_updates
                    and isinstance(value, (int, float)) and math.isfinite(value) and value > 0):
                timings[step] = value
    if len(timings) == completed_updates and completed_updates > 0:
        per_update = statistics.median(timings.values())
        overhead = max(0, inclusive_seconds - sum(timings.values()))
        estimate = per_update * remaining_updates + 2 * overhead
        method = 'Median update-only time plus twice observed startup/checkpoint overhead'
    else:
        per_update = inclusive_seconds / max(completed_updates, 1)
        overhead = None
        estimate = per_update * remaining_updates
        method = 'Missing update timings: conservative inclusive per-update fallback'
    return {'updates': completed_updates, 'update_timing_records': len(timings),
        'first_segment_inclusive_seconds': inclusive_seconds, 'seconds_per_update': per_update,
        'observed_non_update_seconds': overhead, 'estimated_remaining_training_seconds': estimate,
        'available_training_seconds': max(0, available_seconds), 'method': method}


@app.function(image=image, gpu='A100-40GB', cpu=2, memory=32768, volumes=volumes,
              secrets=[modal.Secret.from_name('taal-wandb')], timeout=5400, retries=0,
              single_use_containers=True, max_containers=1)
def continue_b4(request, checkpoint, metadata_sha256, device='cuda'):
    run = CloudRun(**request)
    if run.hours != 1.5 or run.attempts != 1:
        raise ValueError('One90-minute allocation required')
    if not executions.put(f'chunk8-b4-resume:{run.name}', modal.current_function_call_id(), skip_if_exists=True):
        raise ValueError('Duplicate submission; no automatic retry')
    started = time.time()
    prepare_workspace(run)
    parent = initial_checkpoint_source(checkpoint, metadata_sha256, run.name)
    metadata = checkpoint_metadata(parent)
    state = torch.load(parent / 'trainer_state.pt', map_location='cpu', weights_only=False)
    if (metadata['progress']['step'] != 256 or metadata['progress']['examples_seen'] != 4096
            or state['data']['cursor'] != 256):
        raise ValueError('Expected verified step256 parent at its256-row epoch boundary')
    del state
    dataset = Path(metadata['training_config']['data']['manifest_path']).parent
    cohorts = json.loads((dataset / 'audit-cohorts.json').read_text())
    if set(cohorts) != {'seen16', 'val32'} or len(cohorts['seen16']) != 16 or len(cohorts['val32']) != 32:
        raise ValueError('Expected fixed16seen/32validation audit')
    output = Path('output') / run.name
    output.mkdir(parents=True, exist_ok=True)
    (output / 'dataset').symlink_to(dataset.resolve(), target_is_directory=True)
    recipe, branch = output / 'recipe.yaml', output / 'resume-step256'
    identity = fork_resume_checkpoint(parent, branch, .0003, 272, recipe, batch_size=4)
    load_retrieval_splits(load_config(recipe).data)
    ensure_manifest(output / 'request.json', {'run': request, 'branch': identity,
        'additional_updates': 512, 'additional_examples': 2048, 'final_step': 768,
        'equal_update_checkpoint': 384, 'baseline_rerun': False, 'save_traces': True,
        'hard_seconds': 5400, 'training_cutoff_seconds': 4500, 'automatic_extension': False,
        'comparison': 'B16 LR0.0006 uses128updates; B4 LR0.0003 uses512 at matched2048examples'})
    artifacts.commit()
    final = Path('checkpoints') / run.name / 'final'
    summary = {'complete': False, 'branch': identity, 'segments': []}
    try:
        for attempt, target in enumerate((272, 384, 768)):
            settings = yaml.safe_load(recipe.read_text())
            settings['training']['max_steps'] = target
            recipe.write_text(yaml.safe_dump(settings, sort_keys=False))
            segment_start = time.time()
            outcome = train_until_deadline(recipe, run.name, output, started + 4500, attempt,
                initial_checkpoint=branch if attempt == 0 else final, probe_policy='end-only')
            progress = checkpoint_metadata(final)['progress']
            summary['segments'].append({'target_step': target, 'progress': progress,
                'wall_seconds': time.time() - segment_start, 'supervisor': outcome})
            summary['progress'] = progress
            if attempt == 0:
                updates = progress['step'] - 256
                summary['first_updates_estimate'] = project_remaining(
                    output / 'training-metrics-0.jsonl', updates, time.time() - segment_start,
                    768 - progress['step'], started + 4500 - time.time())
            projection_over_budget = (attempt == 0 and summary['first_updates_estimate'][
                'estimated_remaining_training_seconds'] > summary['first_updates_estimate'][
                'available_training_seconds'])
            if projection_over_budget:
                summary['stop_reason'] = 'First16-update estimate exceeds remaining75-minute training budget'
            if progress['step'] == 384:
                copy_checkpoint(final, final.parent / 'equal-update-step384',
                                sync_directory='/artifacts', modal_volume='taal-runs')
            atomic_json(output / 'summary.json', summary)
            artifacts.commit()
            if projection_over_budget or progress['step'] != target or time.time() >= started + 4500:
                break
        summary['final_audit'] = audit_stage(final, cohorts, output / 'final-audit',
                                            started + 5300, run.source_sha256, device=device)
        summary['complete'] = summary['progress']['step'] == 768 and summary['final_audit']['complete']
        return summary
    finally:
        summary['wall_seconds'] = time.time() - started
        atomic_json(output / 'summary.json', summary)
        artifacts.commit()
        cache.commit()
