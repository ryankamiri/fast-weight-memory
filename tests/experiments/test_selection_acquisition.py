import copy
import json
from jaxtyping import Int
import torch
from tests.experiments.test_fixed_readout import fixture
from evaluation.legacy.taal.selection_acquisition import initialize_arm,update,evaluate,NativeFeatures,logits_for,fit_query_reader
from evaluation.legacy.taal.independent_reader import state_gram
from scripts.modal_selection_acquisition import recipe


def test_matched_initialization_and_real_updates():
    original,contexts,_=fixture()
    for i,c in enumerate(contexts):c.update(id=str(i),split='train',labels=[i,1-i])
    original_state={n:p.clone() for n,p in original.named_parameters()}
    for arm in ('fresh','b16'):
        model=copy.deepcopy(original);parameters=initialize_arm(model,arm)
        assert all(torch.equal(original_state[n],p) for n,p in model.named_parameters() if '.taal.' not in n)
        if arm=='fresh':assert any(not torch.equal(original_state[n],p) for n,p in model.named_parameters() if '.taal.' in n)
        else:assert all(torch.equal(original_state[n],p) for n,p in model.named_parameters())
        before={n:p.clone() for n,p in model.named_parameters()}
        optimizer=torch.optim.AdamW(parameters,lr=recipe(arm)['lr'],betas=tuple(recipe(arm)['betas']),weight_decay=0)
        items=[(i,j) for i in range(2) for j in (0,1)]*2
        for _ in range(4):metrics=update(model,optimizer,parameters,contexts,items)
        assert metrics['preclip_gradient_norm']>0
        assert any(not torch.equal(before[n],p) for n,p in model.named_parameters() if '.taal.' in n)
        assert all(torch.equal(before[n],p) for n,p in model.named_parameters() if '.taal.' not in n)
        result=evaluate(model,contexts,'train')
        assert result['questions']==4 and len(result['tokens'])==4
        json.dumps(result,allow_nan=False)


def test_native_capture_parity_and_projection():
    model,contexts,_=fixture();model.eval();items=[(0,0),(0,1)]
    with torch.no_grad():
        expected=logits_for(model,contexts,items)
        with NativeFeatures(model) as capture:actual=logits_for(model,contexts,items)
    torch.testing.assert_close(expected,actual,atol=0,rtol=0)
    features=capture.stacked()
    for layer,block in enumerate(model.model.layers):
        wanted=block.taal.memory_projection_out(features['read'][:,layer])*block.taal.residual_gate.tanh()
        torch.testing.assert_close(features['injection'][:,layer],wanted)
    assert all(not block.taal._forward_pre_hooks for block in model.model.layers)


def test_probe_binding_oracle_and_no_test_label_selection():
    contexts=[]
    for split in ('train','val','test'):
        for a in (0,1):
            for order in ([0,1],[1,0]):contexts.append({'split':split,'family':split,'key_set':0,'labels':[a,1-a]})
    labels: Int[torch.Tensor, "N"] = torch.tensor([c['labels'] for c in contexts]).flatten()
    x=torch.nn.functional.one_hot(labels,8).float().unsqueeze(1)
    idx=[2*i+j for i,c in enumerate(contexts) if c['split']=='train' for j in (0,1)]
    gram,_=state_gram(x,idx)
    result=fit_query_reader(gram,contexts)
    assert result['splits']['test']['correct']==8 and result['splits']['test']['both_keys']==4
    changed=copy.deepcopy(contexts)
    for c in changed:
        if c['split']=='test':c['labels']=c['labels'][::-1]
    assert fit_query_reader(gram,changed)['selected']==result['selected']


def test_final_recipe_and_real_dataset():
    from pathlib import Path
    from scripts.modal_fixed_readout import validate
    contexts=json.loads(Path('experiment_results/taal/81_fixed_memory_readout_2026-12-11/dataset/contexts.json').read_text())
    validate(contexts)
    assert len({len(q['prompt_input_ids']) for c in contexts for q in c['questions']})==1
    for arm in ('fresh','b16'):
        r=recipe(arm)
        assert r['steps']==128 and max(r['milestones'])==r['steps']
        assert r['family_batch']==8 and r['microbatch']==4 and r['training_cutoff_seconds']<r['hard_timeout_seconds']
