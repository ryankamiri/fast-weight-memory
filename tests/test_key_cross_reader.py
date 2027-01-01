import copy
import json
import time
from pathlib import Path
import torch
from evaluation.legacy.taal.key_cross_reader import validate_crossed
from tests.test_chunk_binding_probe import tiny
from scripts.modal_independent_reader import run_probe

DATA=Path('experiment_results/taal/80_crossed_key_reader_2026-12-11/dataset/contexts.json')


def test_key_pair_independence_and_token_alignment():
    c=json.loads(DATA.read_text());validate_crossed(c)
    assert {len(x['prefix_ids']) for x in c}=={216}
    for x in c:
        assert (len(x['prefix_ids'])+8)%8==0
        assert all(q['gap']>=160 for q in x['questions'])
        assert x['questions'][0]['prompt_input_ids'][:216]==x['questions'][1]['prompt_input_ids'][:216]
    rows=[x for x in c if x['split']=='test']
    assert sum(x['key_condition']=='same-key' for x in rows)==64
    assert sum(x['key_condition']=='new-key' for x in rows)==64
    by_condition={s:{(tuple(x['value_pair']),x['assignment_index'],tuple(x['fact_order'])) for x in rows if x['key_condition']==s} for s in ('same-key','new-key')}
    assert by_condition['same-key']==by_condition['new-key']


def test_crossed_full_pipeline(tmp_path):
    c=json.loads(DATA.read_text())
    for x in c:
        prefix=[1]*24
        for place,slot in zip((2,10),x['fact_order']):prefix[place]=20+x['labels'][slot]
        x['prefix_ids']=prefix;x['fact_spans']=[[2,3],[10,11]]
        x['questions']=[{'prompt_input_ids':prefix+[2+j,3],'answer_id':20+v} for j,v in enumerate(x['labels'])]
    model,_=tiny()
    result=run_probe(model,c,tmp_path,lambda r:None,time.time()+120)
    assert result['native']['questions']==256
    assert result['oracle_binding']['splits']['test']['complete_families']==32
    assert result['oracle_binding']['splits']['test']['correct']==256
    assert result['candidate_set_only']['complete_families']==0
    assert result['candidate_set_only']['correct']==128
    assert json.loads((tmp_path/'results.json').read_text())==result
