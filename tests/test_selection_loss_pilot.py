import json
from pathlib import Path
from jaxtyping import Float, Int
import torch
import torch.nn.functional as F
import yaml
from evaluation.storage import file_sha256
from scripts.modal_selection_loss import objective, training_update, save_checkpoint, ARMS, pilot_settings, recipe_dict
from scripts.modal_two_fact_acquisition import settings_for
from training.config import load_config, CausalLMLossConfig
from training.engine import forward_batch
from training.train import load_model, configure_trainable_parameters
from training.optimization import build_optimizer
from test_acquisition32 import fixture


def test_selection_gradient_pushes_correct_over_competitor():
    logits: Float[torch.Tensor, "2 2 7"] = torch.zeros(2,2,7,requires_grad=True)
    target: Int[torch.Tensor, "2 2"] = torch.tensor([[2,6],[3,6]])
    competitor: Int[torch.Tensor, "2"] = torch.tensor([3,2])
    total,nll,selection=objective(logits,target,competitor,1.)
    assert torch.allclose(selection,torch.tensor(2.).log())
    assert torch.allclose(nll,F.cross_entropy(logits.reshape(-1,7),target.reshape(-1)))
    selection.backward()
    assert logits.grad[0,0,2]<0 and logits.grad[0,0,3]>0
    assert logits.grad[1,0,3]<0 and logits.grad[1,0,2]>0
    assert logits.grad[:,1].abs().sum()==0


def test_tiny_real_model_updates_preserve_parent_and_match_nll(tmp_path):
    torch.set_num_threads(1)
    parent,data,_,tokenizer=fixture(tmp_path)
    parent_hash=file_sha256(parent/'model.safetensors')
    from training.checkpoint_storage import checkpoint_metadata
    settings=pilot_settings(checkpoint_metadata(parent),parent,data,'selection-cpu')
    recipe=tmp_path/'recipe.yaml';recipe.write_text(yaml.safe_dump(settings))
    config=load_config(recipe)
    assert config.training.max_steps == 64
    assert config.checkpoints.save_steps == [2, 32, 64]
    rows=[]
    for i in range(8):
        ids=[1,2,3,4+i%2,5+i%2,tokenizer.eos_token_id]
        rows.append({'input_ids':ids,'prompt_input_ids':ids[:-2], 'metadata':{'query_start_token':3}})
    for arm,(weight,window) in ARMS.items():
        torch.manual_seed(42)
        model=load_model(config)
        model.config.working_memory_size=window;model.model.config.working_memory_size=window
        params=configure_trainable_parameters(model,'taal_only')
        optimizer=build_optimizer(model,config)
        ids: Int[torch.Tensor, "B S"] = torch.tensor([r['input_ids'] for r in rows[:4]])
        model.eval()
        with torch.no_grad():
            logits=model(input_ids=ids[:,:-1],state=None,use_cache=False,logits_to_keep=2).logits
            actual,_,_=objective(logits,ids[:,-2:],ids[[1,0,3,2],-2],0.)
            labels=ids.clone();labels[:,:-2]=-100
            expected=forward_batch(model,{'input_ids':ids,'labels':labels},CausalLMLossConfig(reduction='example_mean')).loss
            assert torch.allclose(actual,expected,atol=1e-5), (actual,expected)
        before=[p.detach().clone() for p in params]
        result=training_update(model,optimizer,params,rows,weight,'cpu')
        assert result['preclip_gradient_norm']>0
        assert any(not torch.equal(a,b) for a,b in zip(before,params))
        config.model.working_memory_size=window
        recipe.write_text(yaml.safe_dump(recipe_dict(config)))
        assert load_config(recipe).model.working_memory_size == window
        save_checkpoint(model,tokenizer,optimizer,config,tmp_path/arm,1)
        assert json.loads((tmp_path/arm/'config.json').read_text())['working_memory_size']==window
        config.model.working_memory_size=settings['model']['working_memory_size']
    assert file_sha256(parent/'model.safetensors')==parent_hash
