import copy
import json
from jaxtyping import Int
import torch
from architectures.taal.qwen.configuration import TaalQwen3Config
from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from evaluation.legacy.taal.chunk_binding_probe import ChunkBindingProbe, run_pair


class Tokenizer:
    def decode(self, ids):
        return ' '.join(map(str,ids))


def tiny():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    config = TaalQwen3Config(vocab_size=40,hidden_size=8,intermediate_size=16,
        num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,head_dim=4,
        memory_dim=4,memory_depth=2,memory_chunk_size=8,memory_conv_kernel_size=4,
        num_persistent_tokens=8,working_memory_size=16,eos_token_id=39,
        execution_precision='fp32',memory_max_write_grad_norm=1.)
    model = TaalQwen3ForCausalLM(config).eval()
    for layer in model.model.layers:layer.taal.residual_gate.data.fill_(.1)
    rows=[]
    for i in (0,1):
        ids=[1,2,30,3,4,5,6,7,8,31,9,10,11,12,13,14,15,20+i,16,17,18,19,20,21,22+i]
        rows.append({'example_id':str(i),'prompt_input_ids':ids,'input_ids':ids+[30+i,39],
            'metadata':{'query_start_token':16,'fact_token_spans':[[2,3],[9,10]],
                        'fact_order':[0,1],'query_index':i}})
    return model,rows


def test_c8_capture_replay_and_serialization(tmp_path):
    model,rows=tiny()
    before={k:v.clone() for k,v in model.state_dict().items()}
    result=run_pair(model,Tokenizer(),rows)
    assert set(result['conditions'])==set(ChunkBindingProbe.modes)
    assert result['conditions']['self']['max_logit_delta_from_native'] < 1e-5
    assert all(c['writer_checks']==4 for mode,c in result['conditions'].items() if mode!='native')
    assert result['conditions']['zero-read']['max_logit_delta_from_native'] > 0
    for layer in result['layers']['native']:
        assert set(layer['storage'])=={'pre-first-write','after-fact-1-chunk','after-fact-2-chunk','before-query','answer-driving-state'}
    text=json.dumps(result,allow_nan=False)
    (tmp_path/'trace.json').write_text(text)
    assert json.loads(text)['example_ids']==['0','1']
    for k,v in before.items():torch.testing.assert_close(v,model.state_dict()[k],atol=0,rtol=0)
    ids: Int[torch.Tensor, "B S"] = torch.tensor([r['prompt_input_ids'] for r in rows])
    with torch.inference_mode():
        a=model.prefill(ids).logits
        with ChunkBindingProbe(model,rows): b=model.prefill(ids).logits
    torch.testing.assert_close(a,b,atol=0,rtol=0)


def test_worker_writes_complete_local_artifacts(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import scripts.modal_storage_readout_probe as worker
    from evaluation.storage import atomic_json,file_sha256
    model,pair=tiny()
    parent=tmp_path/'step-64-immutable'
    model.save_pretrained(parent,safe_serialization=True)
    atomic_json(parent/'training_metadata.json',{'progress':{'step':64},
        'files':{p.name:file_sha256(p) for p in parent.iterdir()}})
    digest=file_sha256(parent/'training_metadata.json')
    parents={label:{'path':str(parent),'sha256':digest} for label in worker.SOURCES}
    rows=[]
    for i in range(16):
        row=copy.deepcopy(pair[i%2]);row.update(example_id=f'row-{i}',group_id=f'family-{i//8}')
        rows.append(row)
    output=tmp_path/'output'
    monkeypatch.setattr(worker,'claim',lambda *args:(SimpleNamespace(source_sha256='test'),output))
    monkeypatch.setattr(worker,'cohorts_for',lambda *args:(Tokenizer(),{'train':rows}))
    monkeypatch.setattr(worker.artifacts,'commit',lambda:None)
    monkeypatch.setattr(torch.nn.Module,'cuda',lambda self:self)
    monkeypatch.setattr(worker,'persist_summary',lambda out,summary,start:atomic_json(out/'summary.json',summary))
    result=worker.diagnose.local({},parents,'dataset-test')
    assert result['complete'] and result['parent_unchanged']
    assert len(list(output.glob('*/pair-*.json')))==24
    for condition in result['conditions'].values():
        assert condition['pairs_complete']==8
    assert file_sha256(parent/'training_metadata.json')==digest
