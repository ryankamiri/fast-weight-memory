import tempfile
import unittest
from jaxtyping import Float, Int
import torch
from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from architectures.taal.qwen.lora import LoRALinear
from tests.test_taal_qwen_causal_lm import TaalQwen3CausalLMTests
from training.train import configure_trainable_parameters

class LoRATests(unittest.TestCase):
    def test_training_reload_and_cached_parity(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        config = TaalQwen3CausalLMTests().config(lora_rank=4, lora_alpha=8.0,
            execution_precision='fp32', memory_chunk_size=4, working_memory_size=4)
        model = TaalQwen3ForCausalLM(config)
        trainable = configure_trainable_parameters(model, 'taal_lora')
        frozen = {n: p.detach().clone() for n,p in model.named_parameters() if not p.requires_grad}
        for layer in model.modules():
            if isinstance(layer, LoRALinear):
                x: Float[torch.Tensor, "2 D_in"] = torch.randn(2, layer.in_features)
                torch.testing.assert_close(layer(x), torch.nn.functional.linear(x,layer.weight,layer.bias),rtol=0,atol=0)
        ids: Int[torch.Tensor, "2 13"] = torch.randint(0, config.vocab_size,(2,13))
        opt = torch.optim.AdamW(trainable, lr=1e-3)
        model.gradient_checkpointing_enable({'use_reentrant':False})
        for _ in range(2):
            opt.zero_grad(); model(ids,labels=ids).loss.backward()
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in trainable))
            opt.step()
        self.assertTrue(any(p.abs().sum()>0 for n,p in model.named_parameters() if n.endswith('lora_B')))
        for n,p in model.named_parameters():
            if n in frozen: torch.testing.assert_close(p,frozen[n],atol=0,rtol=0)
        model.eval()
        with torch.no_grad():
            full=model(ids).logits
            state=None; parts=[]
            for i in range(ids.shape[1]):
                result=model(ids[:,i:i+1],state=state,use_cache=True)
                state=result.state;parts.append(result.logits)
            torch.testing.assert_close(full,torch.cat(parts,1),atol=2e-5,rtol=2e-4)
            with tempfile.TemporaryDirectory() as path:
                model.save_pretrained(path)
                loaded,info=TaalQwen3ForCausalLM.from_pretrained(path,output_loading_info=True)
                self.assertFalse(info['missing_keys'] or info['unexpected_keys'])
                torch.testing.assert_close(loaded.eval()(ids).logits,full,rtol=0,atol=0)

    def test_pretrained_loading_preserves_base_and_zero_update(self):
        from transformers import Qwen3ForCausalLM
        from training.train import verify_loading
        cfg=TaalQwen3CausalLMTests().config(lora_rank=4,lora_alpha=8)
        with tempfile.TemporaryDirectory() as path:
            base=Qwen3ForCausalLM(cfg)
            base.save_pretrained(path)
            model,info=TaalQwen3ForCausalLM.from_pretrained(path,config=cfg,output_loading_info=True)
            verify_loading(model,info)
            for name,p in base.named_parameters():
                torch.testing.assert_close(model.state_dict()[name],p,rtol=0,atol=0)
            for name,p in model.named_parameters():
                if name.endswith('lora_B'): self.assertEqual(p.abs().sum(),0)

    def test_optimizer_learning_rate_groups(self):
        from types import SimpleNamespace
        from training.config import OptimizerConfig
        from training.optimization import build_optimizer
        from training.engine import build_scheduler
        cfg=TaalQwen3CausalLMTests().config(lora_rank=4)
        model=TaalQwen3ForCausalLM(cfg)
        configure_trainable_parameters(model,'taal_lora')
        conf=SimpleNamespace(optimizer=OptimizerConfig(lr=3e-4,lora_lr_multiplier=.1),
            scheduler=SimpleNamespace(warmup_steps=0,schedule_steps=256,final_lr=3e-4))
        opt=build_optimizer(model,conf); scheduler=build_scheduler(opt,conf)
        groups={g['name']:g for g in opt.param_groups}
        self.assertAlmostEqual(groups['lora']['lr'],3e-5)
        self.assertAlmostEqual(groups['memory']['lr'],3e-4)
        self.assertEqual(sum(len(g['params']) for g in opt.param_groups),sum(p.requires_grad for p in model.parameters()))

    def test_lora_scope_requires_adapters(self):
        model=TaalQwen3ForCausalLM(TaalQwen3CausalLMTests().config())
        with self.assertRaisesRegex(ValueError,'positive lora_rank'):
            configure_trainable_parameters(model,'taal_lora')

    def test_warm_lora_preserves_learned_memory_and_outputs(self):
        from dataclasses import fields
        from types import SimpleNamespace
        from training.config import TaalModelConfig
        from training.train import load_initial_checkpoint
        cfg=TaalQwen3CausalLMTests().config(execution_precision='fp32')
        parent=TaalQwen3ForCausalLM(cfg).eval()
        with torch.no_grad():
            for n,p in parent.named_parameters():
                if '.taal.' in n:p.add_(.01)
        ids: Int[torch.Tensor, "1 13"] = torch.randint(0,40,(1,13))
        with tempfile.TemporaryDirectory() as path:
            parent.save_pretrained(path)
            settings=TaalModelConfig(**{f.name:getattr(cfg,f.name) for f in fields(TaalModelConfig) if hasattr(cfg,f.name)})
            settings.lora_rank=4
            conf=SimpleNamespace(model=settings,training=SimpleNamespace(initialize_from_checkpoint=path,
                trainable_parameters='taal_lora',gradient_checkpointing=False))
            model=load_initial_checkpoint(conf).eval()
            for n,p in parent.named_parameters():torch.testing.assert_close(model.state_dict()[n],p,rtol=0,atol=0)
            with torch.no_grad():torch.testing.assert_close(model(ids).logits,parent(ids).logits,rtol=0,atol=0)
            settings.memory_chunk_size=2
            with self.assertRaisesRegex(ValueError,'memory_chunk_size'):load_initial_checkpoint(conf)
