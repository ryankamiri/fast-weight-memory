"""Actual-tokenizer transfer cohorts and real trace-producing generation."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer

from architectures.taal.qwen.configuration import TaalQwen3Config
from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from scripts.modal_binding_transfer import transfer_rows, CONDITIONS, UNSEEN
from scripts.varied_retrieval import generation
from evaluation.storage import read_results


def tokenizer():
    return AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base",
        revision="da87bfb608c14b7cf20ba1ce41287e8de496c0cd", local_files_only=True)


def test_actual_tokenizer_matched_transfer_cohorts():
    tok = tokenizer()
    cohorts = transfer_rows(tok)
    assert tuple(cohorts) == CONDITIONS
    assert len({r['example_id'] for rows in cohorts.values() for r in rows}) == 12
    for rows in cohorts.values():
        assert len(rows) == 4
        for left, right in zip(rows[::2], rows[1::2]):
            a,b = left['metadata']['fact_token_spans'][0]
            assert left['metadata']['fact_token_spans'] == right['metadata']['fact_token_spans']
            assert left['prompt_input_ids'][:a] == right['prompt_input_ids'][:a]
            assert left['prompt_input_ids'][b:] == right['prompt_input_ids'][b:]
            assert left['metadata']['verified_gap_tokens'] == right['metadata']['verified_gap_tokens'] == 192
            assert left['metadata']['kv_window'] == 128
    for control, filler, value in zip(*cohorts.values()):
        assert control['metadata']['query_key'] == filler['metadata']['query_key'] == value['metadata']['query_key']
        assert control['answer'] == filler['answer'] != value['answer']
        assert control['metadata']['filler_text'] != filler['metadata']['filler_text'] == value['metadata']['filler_text']
        assert control['metadata']['answer_token_count'] == filler['metadata']['answer_token_count'] == value['metadata']['answer_token_count']


def test_real_model_generation_keeps_traces_and_strict_prefix_metrics():
    torch.set_num_threads(1)
    tok = tokenizer()
    rows = transfer_rows(tok)['unseen_values'][:1]
    config = TaalQwen3Config(vocab_size=len(tok), hidden_size=8, intermediate_size=12,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=4,
        working_memory_size=128, max_persistent_kv_tokens=0, memory_dim=4, memory_depth=2,
        memory_chunk_size=1, memory_conv_kernel_size=4, num_persistent_tokens=8,
        memory_pre_rmsnorm=True, memory_max_write_grad_norm=1.0, execution_precision='fp32',
        eos_token_id=tok.eos_token_id)
    config._attn_implementation='sdpa'
    model=TaalQwen3ForCausalLM(config).eval()
    with TemporaryDirectory() as directory:
        root=Path(directory); manifest=root/'dataset.json';manifest.write_text('{}')
        assert generation(model,tok,{'checkpoint':'cpu-fixture','tokenizer':'qwen'},rows,
                          root/'audit',SimpleNamespace(stopped=lambda:False),1.0,manifest)
        assert (root/'audit/memory_traces/manifest.json').exists()
        scores=json.loads((root/'audit/accuracy.json').read_text())['strata']['all']
        assert 'exact_correct' in scores and 'leading_value_correct' in scores
        assert len(read_results(root/'audit/predictions.jsonl','example_id'))==1


def test_untouched_host_uses_shared_generation_and_token_trace():
    from architectures.ttcd.qwen.configuration import TTCDQwen3Config
    from architectures.ttcd.qwen.causal_lm import TTCDQwen3ForCausalLM
    torch.set_num_threads(1)
    tok = tokenizer()
    rows = transfer_rows(tok)['new_keys'][:1]
    config = TTCDQwen3Config(vocab_size=len(tok), hidden_size=8, intermediate_size=12,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=4,
        teacher_window_size=4096, student_window_size=4096, fast_weight_layers=[],
        max_persistent_kv_tokens=0, chunk_size=128, execution_precision='fp32', eos_token_id=tok.eos_token_id)
    config._attn_implementation='sdpa'
    model=TTCDQwen3ForCausalLM(config).eval()
    with TemporaryDirectory() as directory:
        root=Path(directory); manifest=root/'dataset.json';manifest.write_text('{}')
        assert generation(model,tok,{'checkpoint':'cpu-untouched-host','tokenizer':'qwen'},rows,
                          root/'audit',SimpleNamespace(stopped=lambda:False),1.0,manifest,32)
        saved_manifest=json.loads((root/'audit/manifest.json').read_text())
        assert saved_manifest['backend']['generation']['max_new_tokens']==32
        predictions=read_results(root/'audit/predictions.jsonl','example_id')
        assert len(predictions)==1
        assert next(iter(predictions.values()))['artifacts']


def test_serialized_checkpoint_defaults_validate_before_transfer():
    import copy
    import pytest
    from scripts.modal_binding_transfer import transfer_config
    from training.config import load_config
    settings = load_config("training/configs/taal/varied_retrieval_input_rmsnorm.yaml").to_dict()
    settings["loss"].pop("eos_weight", None)
    settings["loss"]["objective"] = "causal_lm"
    metadata = {"training_config": settings}
    original = copy.deepcopy(metadata)
    with TemporaryDirectory() as directory:
        config = transfer_config(metadata, Path(directory))
        assert config.loss.eos_weight == 1.0
        assert metadata == original
        metadata["training_config"]["loss"]["eos_weight"] = 0.0
        with pytest.raises(ValueError, match="EOS1"):
            transfer_config(metadata, Path(directory))


def test_actual_baseline_loader_precision_and_parity_pipeline():
    from unittest.mock import patch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from architectures.ttcd.qwen.causal_lm import TTCDQwen3ForCausalLM
    from scripts.retrieval_parallel_audit import load_baseline, baseline_config
    torch.set_num_threads(1)
    tok=tokenizer()
    base=Qwen3Config(vocab_size=len(tok),hidden_size=8,intermediate_size=12,num_hidden_layers=1,
                    num_attention_heads=2,num_key_value_heads=1,head_dim=4,eos_token_id=tok.eos_token_id)
    base._attn_implementation='sdpa'
    original=Qwen3ForCausalLM(base).eval()
    config=baseline_config(base,4096);config._attn_implementation='sdpa'
    wrapped=TTCDQwen3ForCausalLM(config).eval()
    wrapped.load_state_dict(original.state_dict(),strict=True)
    loading={key:[] for key in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')}
    row=transfer_rows(tok)['new_keys'][0]
    with TemporaryDirectory() as directory, \
         patch('scripts.retrieval_parallel_audit.Qwen3Config.from_pretrained',return_value=base), \
         patch('scripts.retrieval_parallel_audit.TTCDQwen3ForCausalLM.from_pretrained',return_value=(wrapped,loading)), \
         patch('scripts.retrieval_parallel_audit.Qwen3ForCausalLM.from_pretrained',return_value=original), \
         patch('scripts.retrieval_parallel_audit.AutoTokenizer.from_pretrained',return_value=tok):
        root=Path(directory)
        model,loaded_tok,provenance=load_baseline('u_full',torch.device('cpu'),root,row,'fp32')
        assert json.loads((root/'original-host-parity.json').read_text())['passed']
        assert provenance['attention_window']==4096
        manifest=root/'dataset.json';manifest.write_text('{}')
        assert generation(model,loaded_tok,provenance,[row],root/'audit',SimpleNamespace(stopped=lambda:False),1.0,manifest)
