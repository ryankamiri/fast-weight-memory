import copy
import json
from types import SimpleNamespace

import pytest
from jaxtyping import Float
import torch

import scripts.modal_memory_likelihood as diagnostic


class Tokenizer:
    eos_token_id = 4
    def encode(self, text, add_special_tokens=False):
        return [0, 1 if text.strip() == 'alpha' else 2]
    def decode(self, ids):
        return {0:' ', 1:'alpha', 2:'beta', 3:'x', 4:'<eos>'}[int(ids[0])]


def rows():
    return [{'example_id': key, 'answer': 'alpha' if i % 2 == 0 else 'beta',
             'prompt_input_ids': [3,3], 'input_ids': [3,3,0,1 if i % 2 == 0 else 2,4],
             'labels': [-100,-100,0,1 if i % 2 == 0 else 2,4]} for i,key in enumerate(diagnostic.IDS)]


def test_alternate_targets_preserve_identical_context_and_original_row():
    row = rows()[0]
    original = copy.deepcopy(row)
    alternate = diagnostic.answer_variant(row, 'beta', Tokenizer())
    assert row == original
    assert alternate['prompt_input_ids'] == row['prompt_input_ids']
    assert alternate['input_ids'] == [3,3,0,2,4]
    assert alternate['labels'] == [-100,-100,0,2,4]


def test_content_excludes_standalone_space_and_eos():
    logits: Float[torch.Tensor, "3 5"] = torch.zeros(3,5)
    logits[0,0] = logits[1,2] = logits[2,4] = 2
    result = diagnostic.score_logits(logits, torch.tensor([0,1,4]), Tokenizer())
    assert result['content_token_indices'] == [1]
    assert result['content_tokens'] == 1
    assert result['content_correct'] == 0


def test_fixed_twenty_pass_design_and_deadline(tmp_path, monkeypatch):
    calls=[]
    def execute(model,row,path,precision,read_scale,record):
        calls.append((row['example_id'],path,read_scale,row['answer']))
        logits: Float[torch.Tensor, "3 5"] = torch.zeros(3,5)
        gold_id = 1 if diagnostic.IDS.index(row['example_id']) % 2 == 0 else 2
        logits[:,gold_id]=2*read_scale
        return SimpleNamespace(logits=logits)
    monkeypatch.setattr(diagnostic,'execute_path',execute)
    result=diagnostic.run_diagnostic(None,Tokenizer(),rows(),tmp_path/'complete',float('inf'))
    assert result['complete'] and result['core_complete']
    assert len(calls)==20
    assert len(result['contrasts'])==8
    assert all(r['alternate_minus_gold_content_nll']>0 for r in result['contrasts'] if r['read_scale']==1)
    assert all(r['alternate_minus_gold_content_nll']==0 for r in result['contrasts'] if r['read_scale']==0)
    assert sum(r['path']=='blocked' for r in result['cases'])==4
    assert len(list((tmp_path/'complete').glob('*.pt')))==20
    stopped=diagnostic.run_diagnostic(None,Tokenizer(),rows(),tmp_path/'stopped',0)
    assert not stopped['complete'] and not stopped['core_complete']
    assert len(calls)==20
    assert json.loads((tmp_path/'stopped/summary.json').read_text())['stop_reason']=='no_new_pass_deadline'


def clean_rows():
    result=[]
    for i,key in enumerate(diagnostic.CLEAN_IDS):
        row=copy.deepcopy(rows()[i % 4])
        row['example_id']=key
        row['metadata']={'fact_token_spans': [[1,2]], 'query_key': f'R{i//2}',
                         'prefact_text':'same prefix', 'filler_text':'same filler',
                         'answer_token_count':2, 'verified_gap_tokens':192,'kv_window':128}
        row['prompt_input_ids']=[3,1 if i % 2 == 0 else 2,3]
        row['input_ids']=row['prompt_input_ids']+[0,1 if i % 2 == 0 else 2,4]
        result.append(row)
    return result


def test_clean_remap_selection_rejects_filler_length_and_gap_changes():
    selected=clean_rows()
    assert diagnostic.select_rows(selected[::-1], 'clean-remap') == selected
    for field,value in [('filler_text','different'), ('answer_token_count',3),('verified_gap_tokens',128)]:
        changed=copy.deepcopy(selected)
        changed[1]['metadata'][field]=value
        with pytest.raises(ValueError,match='differ only'):
            diagnostic.select_rows(changed,'clean-remap')
    changed=copy.deepcopy(selected)
    changed[1]['prompt_input_ids'][-1]=2
    with pytest.raises(ValueError,match='differ only'):
        diagnostic.select_rows(changed,'clean-remap')


def test_clean_remap_has_32_likelihood_passes_and_no_redundant_parity(tmp_path,monkeypatch):
    calls=[]
    def execute(model,row,path,precision,read_scale,record):
        calls.append((row['example_id'],path,read_scale,row['answer']))
        return SimpleNamespace(logits=torch.zeros(3,5))
    monkeypatch.setattr(diagnostic,'execute_path',execute)
    result=diagnostic.run_diagnostic(None,Tokenizer(),clean_rows(),tmp_path,float('inf'),mode='clean-remap')
    assert result['complete'] and result['core_complete']
    assert len(calls)==32
    assert {call[1] for call in calls}=={'full_eval'}
    assert len(result['contrasts'])==16
    assert result['selection']==list(diagnostic.CLEAN_IDS)
