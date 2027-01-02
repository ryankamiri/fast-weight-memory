"""Small CPU fixtures shared by model, training and retrieval tests."""

import torch
from transformers import AutoTokenizer

from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from architectures.taal.qwen.configuration import TaalQwen3Config

MODEL_ID = "Qwen/Qwen3-0.6B-Base"
MODEL_REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"


def qwen_tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, local_files_only=True)


def tiny_config(**kwargs) -> TaalQwen3Config:
    options = dict(
        vocab_size=40,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        attention_dropout=0.0,
        working_memory_size=4,
        max_persistent_kv_tokens=2,
        memory_dim=8,
        memory_depth=2,
        memory_conv_kernel_size=2,
        memory_chunk_size=1,
        memory_initial_forget=0.01,
        memory_initial_momentum=0.9,
        memory_initial_write_strength=0.1,
        num_persistent_tokens=2,
        eos_token_id=39,
    )
    options.update(kwargs)
    config = TaalQwen3Config(**options)
    config._attn_implementation = "sdpa"
    return config


class TinyTokenizer:
    eos_token_id = 39

    def encode(self, text, add_special_tokens=False):
        return [int(token) for token in text.split()]

    def decode(self, ids, **kwargs):
        return " ".join(str(token) for token in ids)


def assert_memory_state_equal(actual, expected, **tolerances):
    # Check every key in both directions, including uncommitted writes.
    torch.testing.assert_close(vars(actual), vars(expected), **tolerances)


def assert_session_state_equal(actual, expected):
    assert actual.tokens_seen == expected.tokens_seen
    assert actual.memory_states.keys() == expected.memory_states.keys()
    for layer, state in actual.memory_states.items():
        assert_memory_state_equal(state, expected.memory_states[layer])
    for left, right in zip(actual.past_key_values.layers, expected.past_key_values.layers, strict=True):
        for field in ("keys", "values", "positions", "is_persistent"):
            torch.testing.assert_close(getattr(left, field), getattr(right, field))


def head_model() -> TaalQwen3ForCausalLM:
    c = TaalQwen3Config(
        vocab_size=40,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=4,
        memory_dim=4,
        memory_depth=2,
        memory_chunk_size=8,
        memory_conv_kernel_size=4,
        num_persistent_tokens=8,
        working_memory_size=16,
        eos_token_id=39,
        execution_precision="fp32",
        memory_max_write_grad_norm=1.0,
    )
    return TaalQwen3ForCausalLM(c).eval()
