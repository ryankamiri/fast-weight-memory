import copy
from types import MethodType
from jaxtyping import Float, Int
import torch
import torch.nn.functional as F
from tests.experiments.test_chunk_binding_probe import tiny
from evaluation.legacy.taal.fixed_readout import configure_reader,cpu_snapshot,pack_states,query_logits,bank_digest


def fixture():
    model,_=tiny();contexts=[];bank=[]
    for assignment in (0,1):
        prefix=[1,2,20+assignment,3,4,5,6,7,8,21-assignment,9,10,11,12,13,14,15,16,17,18,19,20,21,22]
        questions=[{'prompt_input_ids':prefix+[2+j,3,4,5,6,7,8,9],'answer_id':20+(j^assignment)} for j in (0,1)]
        contexts.append({'family':'tiny','assignment_index':assignment,'fact_order':[0,1],'prefix_ids':prefix,'questions':questions})
        state=model.prefill(torch.tensor([prefix])).state
        bank.append(cpu_snapshot(state))
    return model,contexts,bank


def test_fixed_reads_match_native_read_equations():
    model,c,bank=fixture();items=[(0,0),(0,1)]
    actual=query_logits(model,bank,c,items)
    originals=[]
    for block in model.model.layers:
        memory=block.taal.neural_memory;originals.append(memory._process_chunk)
        def no_updates(memory,state,queries,keys,values,inputs,write_mask,output_dtype,controls=None):
            return memory.memory_mlp(queries.float(),weights=state.weights).predicted_values.to(output_dtype),state
        memory._process_chunk=MethodType(no_updates,memory)
    state=pack_states([bank[0],bank[0]],'cpu')
    ids: Int[torch.Tensor, "B S_query"] = torch.tensor(
        [q["prompt_input_ids"][24:] for q in c[0]["questions"]]
    )
    expected=model(ids,state=state,use_cache=True,prepend_memory_tokens=False,logits_to_keep=1).logits[:,-1]
    torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-6)
    for block,original in zip(model.model.layers,originals):block.taal.neural_memory._process_chunk=original


def test_training_changes_only_reader_and_bank_is_immutable():
    model,c,bank=fixture();digest=bank_digest(bank)
    names=configure_reader(model);before={n:p.clone() for n,p in model.named_parameters()}
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.01,weight_decay=0)
    losses=[]
    for step in range(4):
        optimizer.zero_grad();logits=query_logits(model,bank,c,[(0,0),(0,1),(1,0),(1,1)])
        loss: Float[torch.Tensor, ""] = F.cross_entropy(logits, torch.tensor([20, 21, 21, 20]))
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        optimizer.step();losses.append(float(loss.detach()))
    assert losses[-1]<losses[0]
    assert any(not torch.equal(before[n],p) for n,p in model.named_parameters() if n in names)
    assert all(torch.equal(before[n],p) for n,p in model.named_parameters() if n not in names)
    assert bank_digest(bank)==digest
    a=query_logits(model,bank,c,[(0,0)],swap=True)
    b=query_logits(model,bank,c,[(0,0)],scale=0)
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    assert bank_digest(bank)==digest


def test_training_and_evaluation_artifacts(tmp_path):
    import time,json
    from scripts.modal_fixed_readout import train_reader,evaluate
    model,c,bank=fixture()
    expanded=[];states=[]
    for split in ('train','val','test'):
        for i,row in enumerate(c):
            item=copy.deepcopy(row);item.update(split=split,id=f'{split}-{i}',family=split,labels=[i,1-i])
            expanded.append(item);states.append(copy.deepcopy(bank[i]))
    digest=bank_digest(states)
    result=train_reader(model,states,expanded,tmp_path,lambda r:None,time.time()+60,max_steps=2)
    assert result['steps']==2
    assert len(json.loads((tmp_path/'training-history.json').read_text()))==2
    assert (tmp_path/'readout-final.safetensors').exists()
    for scale,swap in ((1.,False),(0.,False),(1.,True)):
        score=evaluate(model,states,expanded,'test',scale,swap)
        assert score['questions']==4 and len(score['tokens'])==4
    assert bank_digest(states)==digest
