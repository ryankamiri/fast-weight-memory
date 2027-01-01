import math
import tempfile
import unittest

from jaxtyping import Float, Int
import torch
from transformers import Qwen3ForCausalLM

from architectures.taal.gated_delta import GatedDeltaAdapter, gated_delta_rule
from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from architectures.taal.qwen.configuration import TaalQwen3Config
from evaluation.shared.backends import QwenBackend
from tests.test_retrieval_exposure import TinyTokenizer
from tests.test_taal_qwen_causal_lm import TaalQwen3CausalLMTests
from training.train import configure_trainable_parameters, verify_loading
from data.dataloader import CausalLMCollator


class GatedDeltaTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_block_rule_matches_independent_recurrence_and_derivatives(self):
        B, S, D, V = 2, 13, 5, 3
        q: Float[torch.Tensor, "B S D"]
        k: Float[torch.Tensor, "B S D"]
        q, k = (torch.nn.functional.normalize(torch.randn(B, S, D), dim=-1).requires_grad_() for _ in range(2))
        v: Float[torch.Tensor, "B S V"] = torch.randn(B, S, V, requires_grad=True)
        beta: Float[torch.Tensor, "B S"] = torch.rand(B, S, requires_grad=True)
        decay: Float[torch.Tensor, "B S"] = (-torch.rand(B, S)).requires_grad_()
        initial: Float[torch.Tensor, "B D V"] = torch.randn(B, D, V, requires_grad=True)
        params = (q, k, v, beta, decay, initial)
        state: Float[torch.Tensor, "B D V"] = initial
        expected = []
        for t in range(S):
            state = decay[:, t, None, None].exp() * state
            error: Float[torch.Tensor, "B V"] = v[:, t] - (k[:, t, None, :] @ state).squeeze(1)
            state = state + k[:, t, :, None] * (beta[:, t, None] * error)[:, None, :]
            expected.append((q[:, t, None, :] @ state).squeeze(1) / D ** 0.5)
        expected = torch.stack(expected, dim=1)
        expected_grads = torch.autograd.grad(expected.square().sum() + state.square().sum(), params, retain_graph=True)
        for block in (1, 4, 64):
            actual: Float[torch.Tensor, "B S V"]
            final: Float[torch.Tensor, "B D V"]
            actual, final = gated_delta_rule(*params, block_size=block)
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
            torch.testing.assert_close(final, state, atol=2e-6, rtol=2e-5)
            gradients = torch.autograd.grad(actual.square().sum() + final.square().sum(), params, retain_graph=True)
            for result, reference in zip(gradients, expected_grads):
                torch.testing.assert_close(result, reference, atol=1e-5, rtol=1e-4)

    def test_short_convolution_streaming_batch_independence_and_no_state_mutation(self):
        layer = GatedDeltaAdapter(12, 6, 4)
        layer.residual_gate.data.fill_(0.4)
        inputs: Float[torch.Tensor, "2 19 12"] = torch.randn(2, 19, 12)
        expected, final = layer(inputs)
        state, pieces = None, []
        for start, end in ((0, 3), (3, 11), (11, 19)):
            previous = None if state is None else state.matrix.clone()
            output, next_state = layer(inputs[:, start:end], state)
            if previous is not None:
                torch.testing.assert_close(previous, state.matrix)
            state = next_state
            pieces.append(output)
        torch.testing.assert_close(torch.cat(pieces, dim=1), expected, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(final.matrix, state.matrix, atol=2e-6, rtol=2e-5)
        for i in range(2):
            single, single_state = layer(inputs[i:i+1])
            torch.testing.assert_close(single, expected[i:i+1], atol=2e-6, rtol=2e-5)
            torch.testing.assert_close(single_state.matrix, final.matrix[i:i+1], atol=2e-6, rtol=2e-5)
        masked, masked_state = layer(inputs, write_mask=torch.zeros((2, 19), dtype=torch.bool))
        torch.testing.assert_close(masked_state.matrix, torch.zeros_like(masked_state.matrix))
        torch.testing.assert_close(masked, inputs)
        torch.testing.assert_close(layer(inputs, memory_read_scale=0.0)[0], inputs)

    def test_host_full_cached_checkpoint_gradients_and_pretrained_initialization(self):
        config = TaalQwen3CausalLMTests().config(adapter_type="gated_delta", num_persistent_tokens=0,
            memory_dim=8, memory_conv_kernel_size=4, working_memory_size=4,
            execution_precision="fp32", max_persistent_kv_tokens=0)
        model = TaalQwen3ForCausalLM(config)
        parameters = configure_trainable_parameters(model, "taal_only")
        model.model.layers[0].taal.residual_gate.data.fill_(0.1)
        ids: Int[torch.Tensor, "2 13"] = torch.randint(0, config.vocab_size, (2, 13))
        model.gradient_checkpointing_enable({"use_reentrant": False})
        result = model(ids, labels=ids)
        result.loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters))
        self.assertGreater(float(model.model.layers[0].taal.key_projection.weight.grad.norm()), 0)
        model.eval()
        with torch.inference_mode():
            full = model(ids).logits
            state, parts = None, []
            for i in range(ids.shape[1]):
                out = model(ids[:, i:i+1], state=state, use_cache=True)
                state = out.state
                parts.append(out.logits)
            torch.testing.assert_close(full, torch.cat(parts, dim=1), atol=2e-5, rtol=2e-4)
            block = model.prefill(ids, execution_block_size=3)
            torch.testing.assert_close(full[:, -1:], block.logits, atol=2e-5, rtol=2e-4)
        backend = QwenBackend(model, TinyTokenizer(), {}, {"do_sample": False, "max_new_tokens": 2, "eos_token_id": 39})
        self.assertFalse(backend.capabilities.memory_trace)
        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            restored = TaalQwen3ForCausalLM.from_pretrained(directory)
            torch.testing.assert_close(model(ids).logits, restored(ids).logits)
        with tempfile.TemporaryDirectory() as directory:
            Qwen3ForCausalLM(config).save_pretrained(directory)
            fresh, loading = TaalQwen3ForCausalLM.from_pretrained(directory, config=config, output_loading_info=True)
            verify_loading(fresh, loading)
            adapter = fresh.model.layers[0].taal
            self.assertEqual(float(adapter.residual_gate.detach()), 0)
            self.assertAlmostEqual(float(adapter.A_log.detach()), math.log(8.0), places=5)
            self.assertTrue(torch.equal(adapter.output_norm.weight, torch.ones_like(adapter.output_norm.weight)))
            self.assertTrue(all(torch.isfinite(p).all() for p in fresh.parameters()))

    def test_long_host_prefill_partitions_and_decode_agree(self):
        config = TaalQwen3CausalLMTests().config(adapter_type="gated_delta", num_persistent_tokens=0,
            memory_dim=8, memory_conv_kernel_size=4, working_memory_size=128,
            execution_precision="fp32", max_persistent_kv_tokens=0)
        model = TaalQwen3ForCausalLM(config).eval()
        model.model.layers[0].taal.residual_gate.data.fill_(0.2)
        ids: Int[torch.Tensor, "2 139"] = torch.randint(0, config.vocab_size, (2, 139))
        with torch.inference_mode():
            reference = model(ids).logits
            for block_size in (1, 8, 128):
                prefix = model.prefill(ids[:, :137], execution_block_size=block_size)
                torch.testing.assert_close(prefix.logits, reference[:, 136:137], atol=2e-5, rtol=2e-4)
                for index in (137, 138):
                    prefix = model(ids[:, index:index+1], state=prefix.state, use_cache=True)
                    torch.testing.assert_close(prefix.logits, reference[:, index:index+1], atol=2e-5, rtol=2e-4)

    def test_variable_length_static_training_ignores_write_mask_only(self):
        config = TaalQwen3CausalLMTests().config(adapter_type="static", num_persistent_tokens=0,
            static_adapter_width=9, execution_precision="fp32", max_persistent_kv_tokens=0)
        model = TaalQwen3ForCausalLM(config)
        parameters = configure_trainable_parameters(model, "taal_only")
        model.model.layers[0].taal.residual_gate.data.fill_(0.1)
        rows = [{"input_ids": [1, 2, 3, 4], "labels": [-100, -100, 3, 4]},
                {"input_ids": [5, 6, 7, 8, 9, 10], "labels": [-100, -100, -100, -100, 9, 10]}]
        batch = CausalLMCollator(pad_token_id=0)(rows)
        batch.pop("sequence_lengths")
        model.gradient_checkpointing_enable({"use_reentrant": False})
        output = model(**batch)
        output.loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters))
        self.assertEqual(output.state.memory_states, {})
        model.eval()
        with torch.inference_mode():
            batched = model(**{name: value for name, value in batch.items() if name != "labels"}).logits
            for lane, row in enumerate(rows):
                single = model(torch.tensor([row["input_ids"]])).logits
                torch.testing.assert_close(batched[lane:lane+1, :len(row["input_ids"])], single, atol=2e-5, rtol=2e-4)
        with self.assertRaisesRegex(ValueError, "memory interventions"):
            model(batch["input_ids"], memory_read_scale=0.0)

    def test_config_rejects_unsupported_persistent_tokens(self):
        with self.assertRaisesRegex(ValueError, "persistent"):
            TaalQwen3Config(adapter_type="gated_delta", num_persistent_tokens=8)
