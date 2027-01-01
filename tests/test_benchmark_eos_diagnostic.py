"""Real shared benchmark adapters and actual CPU generation through panel worker."""

from contextlib import chdir
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import torch
from architectures.taal.qwen.configuration import TaalQwen3Config
from architectures.ttcd.qwen.causal_lm import TTCDQwen3ForCausalLM
from evaluation.shared.benchmarks import RulerBenchmark, BabilongBenchmark
from evaluation.storage import atomic_json, file_sha256
from scripts.external_retrieval_panel_data import evidence_distance
from scripts.retrieval_parallel_audit import baseline_config
import scripts.modal_benchmark_eos_diagnostic as worker
from test_acquisition32 import fixture


class BenchmarkEosTests(unittest.TestCase):
    def test_real_worker32_predictions_logits_and_traces(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            parent, _, _, tokenizer = fixture(root)
            config = json.loads((parent / "config.json").read_text())
            config["working_memory_size"] = 128
            atomic_json(parent / "config.json", config)
            metadata = json.loads((parent / "training_metadata.json").read_text())
            metadata["files"]["config.json"] = file_sha256(parent / "config.json")
            metadata["progress"]["step"] = 1408
            atomic_json(parent / "training_metadata.json", metadata)
            immutable=parent.parent/"step1408"
            parent.rename(immutable)
            parent=immutable
            source = root / "panel"
            source.mkdir()
            ruler = [
                {
                    "index": i,
                    "input": "Magic number for KEY is 123. Question: KEY?",
                    "answer_prefix": " Answer:",
                    "outputs": ["123"],
                    "length": 128,
                    "token_position_answer": 24,
                }
                for i in range(16)
            ]
            babi = [
                {
                    "example_id": str(i),
                    "input": "Mary went to the kitchen. John moved to the garden.",
                    "question": "Where is Mary?",
                    "target": "kitchen",
                }
                for i in range(16)
            ]
            manifest = {
                "schema": "external-retrieval-panel-v1",
                "files": {},
                "panels": {},
            }
            for name, rows, task, budget in [
                ("ruler", ruler, "niah_single_1", 128),
                ("babilong", babi, "qa1", 64),
            ]:
                path = source / f"{name}.jsonl"
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                manifest["files"][name] = {"rows": 16, "sha256": file_sha256(path)}
                manifest["panels"][name] = {
                    "task": task,
                    "max_new_tokens": budget,
                    "revision": "fixture",
                }
            atomic_json(source / "manifest.json", manifest)
            baseline_calls = []

            def baseline(name, device, output, parity_row, precision):
                baseline_calls.append(name)
                c = baseline_config(
                    TaalQwen3Config.from_pretrained(parent),
                    4096 if name == "u_full" else 128,
                )
                c.execution_precision = "fp32"
                c._attn_implementation = "sdpa"
                return (
                    TTCDQwen3ForCausalLM(c).to(device).eval(),
                    tokenizer,
                    {
                        "checkpoint": "tiny-untouched",
                        "tokenizer": "tiny",
                        "revision": "fixture",
                        "precision": precision,
                    },
                )

            request = {
                "name": "cpu-external-panel",
                "dataset_sha256": "a" * 64,
                "source_sha256": "b" * 64,
                "suite": "varied-answer-eos",
                "hours": 1/3,
                "attempts": 1,
            }
            with (
                chdir(root),
                patch.object(worker, "prepare_workspace"),
                patch.object(worker, "executions", MagicMock()),
                patch.object(worker, "artifacts", MagicMock()),
                patch.object(worker, "cache", MagicMock()),
                patch.object(
                    worker.modal, "current_function_call_id", return_value="cpu"
                ),
                patch.object(worker, "load_baseline", side_effect=baseline),
            ):
                result = worker.evaluate.local(
                    request,
                    str(parent.relative_to(root)),
                    file_sha256(parent / "training_metadata.json"),
                    str(source),
                    file_sha256(source / "manifest.json"),
                    "cpu",
                )
            self.assertTrue(result["complete"], result)
            self.assertEqual(baseline_calls, ["u_full"])
            self.assertEqual(
                sum(x["completed"] for x in result["conditions"].values()), 32
            )
            output = root / "output" / request["name"]
            self.assertEqual(len(list(output.glob("*/*/*/token_traces/*.json"))), 32)
            self.assertEqual(
                len(list(output.glob("trained/*/*/memory_traces/episodes/*.gz"))), 16
            )
            diagnostics=list(output.glob('*/*/*/first-token-diagnostics.json'))
            self.assertEqual(len(diagnostics),8)
            self.assertTrue(all(len(json.loads(p.read_text()))==4 for p in diagnostics))
            parity=list(output.glob('trained/*/original/same-token-full-vs-cached.json'))
            self.assertEqual(len(parity),2)
            for path in parity:
                row=json.loads(path.read_text())
                self.assertEqual(row['status'],'completed',row)
                self.assertIn('cached_gold_minus_eos',row)
                self.assertIn('full_gold_minus_eos',row)

    def test_answer_cue_only_appends_prompt_tokens(self):
        from transformers import AutoTokenizer
        tokenizer=AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B-Base',revision='da87bfb608c14b7cf20ba1ce41287e8de496c0cd',local_files_only=True)
        rows=[{'index':i,'input':'Question: number for X?','answer_prefix':' is','outputs':['123']}for i in range(16)]
        benchmark=RulerBenchmark('niah_single_1');groups=worker.prepared_conditions(benchmark,rows,tokenizer)
        self.assertEqual(len(groups['original']),4)
        for old,new in zip(groups['original'],groups['answer_cue']):
            self.assertEqual(new.prompt.token_ids[:len(old.prompt.token_ids)],old.prompt.token_ids)
            self.assertEqual(new.prompt.token_ids[len(old.prompt.token_ids):],tuple(tokenizer.encode('\nAnswer:',add_special_tokens=False)))
            self.assertEqual(old.references,new.references)
