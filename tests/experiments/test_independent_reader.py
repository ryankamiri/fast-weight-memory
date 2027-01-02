import copy
import json
from pathlib import Path
from jaxtyping import Float, Int
import torch
from evaluation.legacy.taal.independent_reader import validate_design,state_gram,fit_reader,prediction_metrics,capture_features
from tests.experiments.test_chunk_binding_probe import tiny

DATA=Path('experiment_results/taal/79_independent_reader_2026-12-11/dataset/contexts.json')


def test_counterbalanced_oracle_and_controls():
    contexts=json.loads(DATA.read_text())
    validate_design(contexts)
    labels: Int[torch.Tensor, "N 2"] = torch.tensor([c['labels'] for c in contexts])
    train=[i for i,c in enumerate(contexts) if c['split']=='train']
    test=[i for i,c in enumerate(contexts) if c['split']=='test']
    x: Float[torch.Tensor, "N 1 16"] = torch.nn.functional.one_hot(labels,8).double().flatten(1).unsqueeze(1)
    gram,_=state_gram(x,train)
    result=fit_reader(gram,labels,contexts)
    assert result['splits']['test']['correct']==64
    assert result['splits']['test']['complete_families']==8
    candidate=prediction_metrics(torch.tensor([c['value_pair'] for c in contexts]),labels,contexts,test)
    assert candidate['correct']==32 and candidate['both_keys']==16 and candidate['complete_families']==0
    changed=labels.clone();changed[test]=(changed[test]+1)%8
    assert fit_reader(gram,changed,contexts)['selected']==result['selected']
    changed_x=x.clone();changed_x[test]*=100
    _,scales=state_gram(x,train);_,scales2=state_gram(changed_x,train)
    assert scales==scales2


def tiny_contexts():
    contexts=json.loads(DATA.read_text())
    for c in contexts:
        a,b=c['labels'];order=c['fact_order']
        vals=[a+20,b+20]
        prefix=[1]*24
        prefix[2]=vals[order[0]];prefix[10]=vals[order[1]]
        c['prefix_ids']=prefix
        c['fact_spans']=[[2,3],[10,11]]
        c['questions']=[{'prompt_input_ids':prefix+[2+j,3],'answer_id':v} for j,v in enumerate(vals)]
    return contexts


def test_capture_parity_no_query_leak():
    model,_=tiny();c=tiny_contexts()[:4]
    before={k:v.clone() for k,v in model.state_dict().items()}
    x=capture_features(model,c)
    altered=copy.deepcopy(c)
    for row in altered:row['questions']=[{'prompt_input_ids':[39]}]
    y=capture_features(model,altered)
    for stage in x:torch.testing.assert_close(x[stage],y[stage],atol=0,rtol=0)
    ids: Int[torch.Tensor, "B S"] = torch.tensor([row['prefix_ids'] for row in c])
    with torch.inference_mode():out=model.prefill(ids)
    direct=torch.stack([torch.cat([v.flatten(1) for k,v in sorted(s.weights.items())],1) for l,s in sorted(out.state.memory_states.items())],1)
    torch.testing.assert_close(x['late'],direct,atol=0,rtol=0)
    for name,v in before.items():torch.testing.assert_close(v,model.state_dict()[name],atol=0,rtol=0)


def test_full_worker_core_serializes(tmp_path):
    import time
    from scripts.modal_independent_reader import run_probe
    model,_=tiny()
    result=run_probe(model,tiny_contexts(),tmp_path,lambda r:None,time.time()+120)
    assert result['native']['questions']==64
    assert result['oracle_binding']['splits']['test']['complete_families']==8
    assert (tmp_path/'fast-weight-features.pt').exists()
    assert json.loads((tmp_path/'results.json').read_text())==result
