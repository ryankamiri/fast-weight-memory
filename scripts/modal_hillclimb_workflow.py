"""CPU dependencies gate training on confirmation, then audit immutable selections."""

import json
import os
import time
from pathlib import Path

import modal

from evaluation.storage import atomic_json
from scripts.modal_training import artifacts, executions, image, volumes

app = modal.App(os.environ.get('FWM_MODAL_APP_NAME', 'taal-hillclimb-workflow'), include_source=False)


@app.function(image=image, cpu=.125, memory=512, volumes=volumes,
              timeout=21600, retries=0, max_containers=3, single_use_containers=True)
def run(plan):
    output = Path('/artifacts/output') / plan['name']
    output.mkdir(parents=True, exist_ok=True)
    receipt_path = output / 'workflow.json'
    artifacts.reload()
    if not executions.put('hillclimb-workflow:' + plan['name'], modal.current_function_call_id(), skip_if_exists=True):
        raise ValueError('Workflow already claimed; inspect receipt rather than relaunch')
    receipt = {'complete': False, 'phase': 'waiting_for_parent_confirmation', 'plan': plan, 'calls': []}
    def save():
        receipt['updated_unix'] = time.time()
        atomic_json(receipt_path, receipt)
        artifacts.commit()
    def submit(app_name, function, arguments):
        # Persist intent before allocation. A lost response must not silently launch a duplicate.
        intent = {'app': app_name, 'function': function, 'arguments': arguments, 'state': 'submitting'}
        receipt['calls'].append(intent)
        save()
        call = modal.Function.from_name(app_name, function).spawn(*arguments)
        intent.update(call_id=call.object_id, state='submitted')
        save()
        return call
    try:
        save()
        for call_id in plan['baseline_calls']:
            result = modal.FunctionCall.from_id(call_id).get()
            if not result.get('complete') or result.get('completed') != 64:
                raise ValueError('Parent confirmation incomplete; training blocked')
        receipt['phase'] = 'training'
        call = submit(plan['training_app'], 'learn', plan['training_arguments'])
        result = call.get()
        if not result.get('complete') or result.get('progress', {}).get('step') != 32:
            raise ValueError('Training incomplete; all dependent evaluations blocked')
        receipt['training_result'] = result
        receipt['phase'] = 'evaluating'
        selected = [result['checkpoint'], result['metadata_sha256']]
        dev = submit(plan['training_app'], 'evaluate',
                     [plan['development_request'], *selected, plan['dataset'], plan['dataset_digest'],
                      plan['arm'], plan['parent_digest'], False, 'cuda', result['selected_step']])
        test_calls = []
        for shard, request in enumerate(plan['test_requests']):
            test_calls.append(submit(plan['evaluation_app'], 'evaluate',
                [request, *selected, plan['test_dataset'], plan['test_digest'], 'best', shard,
                 'cuda', result['selected_step']]))
        results = [dev.get()] + [call.get() for call in test_calls]
        receipt['evaluation_results'] = results
        receipt['complete'] = all(r.get('complete') for r in results)
        receipt['phase'] = 'complete' if receipt['complete'] else 'incomplete_evaluation'
        return receipt
    except Exception as error:
        receipt.update(phase='failed', error=repr(error))
        raise
    finally:
        save()
