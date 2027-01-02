import json
from jaxtyping import Int
import torch
import yaml
from evaluation.storage import file_sha256
from scripts.modal_binding_lora import lora_settings, diagnostic_config, verify_parent_tensors, lora_magnitude, verify_inference_checkpoint
from scripts.modal_selection_loss import training_update, save_checkpoint, recipe_dict
from training.checkpoint_storage import checkpoint_metadata
from training.config import load_config
from training.train import load_model, configure_trainable_parameters
from training.optimization import build_optimizer
from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from evaluation.models import load_model as load_eval_model
from test_acquisition32 import fixture


def test_final_lora_recipe_update_and_reload(tmp_path):
    torch.set_num_threads(1)
    parent,data,_,tokenizer=fixture(tmp_path)
    before=file_sha256(parent/'model.safetensors')
    settings=lora_settings(checkpoint_metadata(parent),parent,data,'binding-lora-test')
    recipe=tmp_path/'recipe.yaml';recipe.write_text(yaml.safe_dump(settings))
    config=load_config(recipe)
    assert config.training.max_steps==128 and config.checkpoints.save_steps==[2,64,128]
    model=load_model(config)
    params=configure_trainable_parameters(model,'taal_lora')
    verify_parent_tensors(model,parent)
    assert lora_magnitude(model)==0
    ids: Int[torch.Tensor, "2 5"] = torch.tensor([[1,2,3,4,5],[1,2,3,5,6]])
    baseline=TaalQwen3ForCausalLM.from_pretrained(parent,dtype=torch.float32).eval()
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(model(ids).logits,baseline(ids).logits,atol=0,rtol=0)
    optimizer=build_optimizer(model,config)
    assert {g['lr'] for g in optimizer.param_groups}=={1e-4}
    rows=[]
    for i in range(8):
        tokens=[1,2,3,4+i%2,5+i%2,tokenizer.eos_token_id]
        rows.append({'input_ids':tokens,'prompt_input_ids':tokens[:-2],'metadata':{'query_start_token':3}})
    for step in range(2):
        result=training_update(model,optimizer,params,rows,0.,'cpu')
        assert result['preclip_gradient_norm']>0
    assert lora_magnitude(model)>0
    verify_parent_tensors(model,parent,True)
    recipe.write_text(yaml.safe_dump(recipe_dict(config)));load_config(recipe)
    final=tmp_path/'final';save_checkpoint(model,tokenizer,optimizer,config,final,2)
    assert verify_inference_checkpoint(final,file_sha256(final/'training_metadata.json'))['progress']['step']==2
    restored=TaalQwen3ForCausalLM.from_pretrained(final,dtype=torch.float32).eval()
    model.eval()
    with torch.no_grad():torch.testing.assert_close(model(ids).logits,restored(ids).logits,atol=0,rtol=0)
    for window in (128,512):
        dc=diagnostic_config(final,window)
        checked=load_eval_model(str(final),dc,dtype=torch.float32)
        assert checked.config.working_memory_size==checked.model.config.working_memory_size==window
        assert lora_magnitude(checked)>0
    assert file_sha256(parent/'model.safetensors')==before


def test_diagnostic_real_traced_evaluation(tmp_path):
    import gzip
    import time
    from scripts.modal_binding_lora import evaluate_diagnostic_condition
    torch.set_num_threads(1)
    parent, data, _, tokenizer = fixture(tmp_path)
    rows = [json.loads(line) for line in (data/'train.jsonl').read_text().splitlines()][:4]
    parent_hash = file_sha256(parent/'model.safetensors')
    for window in (512, 128):
        model = load_eval_model(str(parent), diagnostic_config(parent, window), dtype=torch.float32).eval()
        destination = tmp_path/f'window-{window}'
        result = evaluate_diagnostic_condition(model, tokenizer, parent, 'cpu-smoke', window,
                                               'train', rows, destination, time.time()+120)
        assert result['complete']
        predictions = [json.loads(line) for line in (destination/'predictions.jsonl').read_text().splitlines()]
        assert len(predictions) == 4
        manifest = json.loads((destination/'memory_traces/manifest.json').read_text())
        assert manifest['run_metadata']['tokenizer'] == str(parent)
        assert len(manifest['episodes']) == 4
        for prediction in predictions:
            traces = [a for a in prediction['artifacts'] if a['kind'] == 'memory_trace']
            assert len(traces) == 1
            artifact = traces[0]
            assert file_sha256(destination/artifact['path']) == artifact['sha256']
            trace = json.loads(gzip.decompress((destination/artifact['path']).read_bytes()))
            assert trace['example_id'] == prediction['example_id']
            assert trace['outcome']['generated_token_ids'] == prediction['generated_token_ids']
            assert trace['reads'] and trace['writes']
    assert file_sha256(parent/'model.safetensors') == parent_hash
