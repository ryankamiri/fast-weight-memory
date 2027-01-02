"""Real-tokenizer data checks and fail-closed detached dependencies."""

import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import pytest
from transformers import AutoTokenizer

from evaluation.storage import file_sha256
from scripts.ruler_hillclimb_data import build
from scripts.ruler_staged_continuation_data import validate_rows
import scripts.modal_hillclimb_workflow as workflow
import scripts.modal_matched_memory as confirmation

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'experiment_results/taal/67_gentle_gap_curriculum_2026-12-03/prepared/a'


def test_actual_tokenizer_hard_mix_and_split_safety():
    tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B-Base',
        revision='da87bfb608c14b7cf20ba1ce41287e8de496c0cd', local_files_only=True)
    test = list(map(json.loads, (ROOT / 'experiment_results/taal/65_matched_memory_confirmation_2026-12-03/prepared/test.jsonl').read_text().splitlines()))
    with TemporaryDirectory() as tmp:
        dest = Path(tmp) / 'new'
        build(tokenizer, SOURCE, dest, '1' * 64, test)
        all_rows = {}
        for arm in 'abc':
            rows = list(map(json.loads, (dest / arm / 'train.jsonl').read_text().splitlines()))
            validate_rows(rows, tokenizer, 128)
            all_rows[arm] = rows
            assert file_sha256(dest / arm / 'val.jsonl') == file_sha256(SOURCE / 'val.jsonl')
            assert file_sha256(dest / arm / 'audit_val.jsonl') == file_sha256(SOURCE / 'audit_val.jsonl')
            assert not (dest / arm / 'test.jsonl').exists()
            for field in ('query_key', 'filler_identity'):
                assert not {r['metadata'][field] for r in rows} & {r['metadata'][field] for r in test}
        assert all_rows['a'] == list(map(json.loads, (SOURCE / 'train.jsonl').read_text().splitlines()))
        for arm, unique in [('b', 96), ('c', 128)]:
            rows = all_rows[arm]
            assert len({tuple(r['prompt_input_ids']) for r in rows}) == unique
            assert Counter(r['metadata']['condition'] for r in rows) == {'late512':96,'late160':16,'early160':8,'early512':8}
        assert [r['metadata']['condition'] for r in all_rows['b']] == [r['metadata']['condition'] for r in all_rows['c']]


@pytest.mark.parametrize('failure', ['parent', 'training', None])
def test_confirmation_before_training_and_selected_checkpoint_dependencies(failure):
    plan = {'name':'workflow-test','baseline_calls':['fc-base'], 'training_app':'train-app',
            'training_arguments':['request'], 'development_request':'dev', 'dataset':'data',
            'dataset_digest':'hash','arm':'c','parent_digest':'parent','evaluation_app':'eval-app',
            'test_dataset':'test','test_digest':'testhash','test_requests':list(range(8))}
    training = {'complete': failure != 'training', 'progress':{'step':32},
                'checkpoint':'immutable8','metadata_sha256':'selectedhash','selected_step':8}
    events = []
    def dependency(call_id):
        events.append('parent_checked')
        return MagicMock(get=lambda: {'complete':failure != 'parent','completed':64})
    def function(app, name):
        def spawn(*args):
            events.append(name)
            if name == 'learn':
                assert events[0] == 'parent_checked'
                result = training
            else:
                assert args[1:3] == ('immutable8','selectedhash')
                assert args[-1] == 8
                result = {'complete':True}
            return MagicMock(object_id=f'fc-{len(events)}',get=lambda:result)
        return MagicMock(spawn=spawn)
    with TemporaryDirectory() as tmp, patch.object(workflow,'Path',side_effect=lambda s:Path(tmp)/str(s).lstrip('/')), patch.object(workflow.artifacts,'reload'), patch.object(workflow.artifacts,'commit'), patch.object(workflow.executions,'put',return_value=True), patch.object(workflow.modal,'current_function_call_id',return_value='fc-workflow'), patch.object(workflow.modal.FunctionCall,'from_id',side_effect=dependency), patch.object(workflow.modal.Function,'from_name',side_effect=function):
        if failure:
            with pytest.raises(ValueError):workflow.run.local(plan)
            assert 'evaluate' not in events
            if failure == 'parent': assert 'learn' not in events
        else:
            assert workflow.run.local(plan)['complete']
            assert events.count('learn') == 1 and events.count('evaluate') == 9


def test_confirmation_forwards_selected_step():
    with patch.object(confirmation,'run_evaluation',return_value={'complete':True}) as evaluate:
        confirmation.evaluate.local({},'parent','hash','dataset','hash','best',0,'cpu',16)
        assert evaluate.call_args.args[-1] == 16
