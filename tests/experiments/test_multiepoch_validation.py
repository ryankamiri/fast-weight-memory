"""Exercise the actual Modal evaluation entrypoint through real trace exports."""

from contextlib import chdir
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

from tokenizers.decoders import ByteLevel
import torch

from architectures.taal.qwen.configuration import TaalQwen3Config
from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from evaluation.storage import file_sha256, read_results
import scripts.modal_multiepoch_retrieval as worker
from tests.test_balanced_retrieval import tiny_tokenizer
import test_varied_early_audit


class MultiEpochValidationTests(unittest.TestCase):
    def test_actual_entrypoint_exports_read_on_off_traces_and_likelihood(self):
        torch.set_num_threads(1)
        tokenizer = tiny_tokenizer()
        tokenizer.backend_tokenizer.decoder = ByteLevel()
        fixture = test_varied_early_audit.EarlyAuditTests()
        fixture.tokenizer = tokenizer
        rows = {split: fixture.rows(split, 1) for split in ("train", "val")}
        config = TaalQwen3Config(vocab_size=len(tokenizer), hidden_size=8, intermediate_size=12,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=4,
            working_memory_size=128, max_persistent_kv_tokens=0, memory_dim=4, memory_depth=2,
            memory_chunk_size=1, memory_conv_kernel_size=4, num_persistent_tokens=8,
            memory_pre_rmsnorm=True, memory_max_write_grad_norm=1.0, execution_precision="fp32",
            eos_token_id=tokenizer.eos_token_id)
        config._attn_implementation = "sdpa"
        model = TaalQwen3ForCausalLM(config).eval()
        # Emit EOS immediately to bound test runtime. The real model, inference,
        # recorder, exporter, scoring, likelihood and checkpoint checks execute.
        with torch.no_grad():
            model.lm_head.weight.zero_()
        with TemporaryDirectory() as directory, chdir(directory):
            checkpoint = Path("checkpoint")
            model.save_pretrained(checkpoint)
            tokenizer.save_pretrained(checkpoint)
            digest = file_sha256(checkpoint / "model.safetensors")
            (checkpoint / "training_metadata.json").write_text(json.dumps({
                "progress": {"step": 32}, "files": {"model.safetensors": digest},
            }))

            def make_dataset(source, output, arm):
                output.mkdir(parents=True, exist_ok=True)
                manifest = {"fixture": "CPU tiny generation integration"}
                for split, records in rows.items():
                    (output / f"{split}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
                (output / "manifest.json").write_text(json.dumps(manifest))
                return manifest

            request = {"name": "cpu-evaluation-contract", "dataset_sha256": "a" * 64,
                       "source_sha256": "b" * 64, "suite": "varied-answer-eos", "hours": 2, "attempts": 1}
            with patch.object(worker, "prepare_workspace"), patch.object(worker, "make_dataset", side_effect=make_dataset), \
                 patch.object(worker, "executions", MagicMock()), patch.object(worker, "artifacts", MagicMock()), \
                 patch.object(worker, "cache", MagicMock()), \
                 patch.object(worker.modal, "current_function_call_id", return_value="cpu-call"), \
                 patch("evaluation.models.load_model", return_value=model), \
                 patch.object(TaalQwen3ForCausalLM, "to", lambda self, *args, **kwargs: self):
                result = worker.evaluate_validation.local(request, str(checkpoint), digest)
            self.assertTrue(result["complete"])
            self.assertTrue(result["checkpoint_unchanged"])
            output = Path("output") / request["name"]
            for cohort, mode, count in (("val128", "reads-on", 1), ("train16", "reads-on", 2), ("val32", "reads-off", 1)):
                destination = output / cohort / mode
                predictions = read_results(destination / "predictions.jsonl", "example_id")
                self.assertEqual(len(predictions), count)
                self.assertTrue(all(any(a["kind"] == "memory_trace" for a in r["artifacts"]) for r in predictions.values()))
                manifest = json.loads((destination / "memory_traces/manifest.json").read_text())
                self.assertEqual(manifest["run_metadata"]["tokenizer"], str(checkpoint))
            records = read_results(output / "val-likelihood/records.jsonl", "example_id")
            self.assertEqual(len(records), 1)
