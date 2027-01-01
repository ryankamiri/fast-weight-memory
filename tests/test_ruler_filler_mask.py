"""Real CPU generation/traces and actual-tokenizer mask boundary validation."""

import copy
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import torch
from transformers import AutoTokenizer
from evaluation.shared.backends import QwenBackend
from evaluation.shared.benchmarks import RulerBenchmark
from evaluation.shared.runner import run
from evaluation.storage import read_results
from scripts.external_retrieval_panel_data import MODEL_REVISION, evidence_distance
from scripts.modal_ruler_filler_mask import MaskedBackend, intervals_for
from test_ruler_gradient_distance import fixture

P = (
    Path(__file__).resolve().parents[1]
    / "experiment_results/taal/64_multiepoch_retrieval_2026-12-01"
)


class FillerMaskTests(unittest.TestCase):
    def test_actual_boundaries(self):
        tokenizer = AutoTokenizer.from_pretrained(
            "Qwen/Qwen3-0.6B-Base", revision=MODEL_REVISION, local_files_only=True
        )
        rows = json.loads(
            (
                P / "ruler-limited-inventory/prepared-counterbalanced/cohorts.json"
            ).read_text()
        )["known32"]
        model, _, _, _, _, _ = fixture()
        intervals = intervals_for(rows, tokenizer, model.config)
        self.assertEqual(sum((x["masked_tokens"] == 0 for x in intervals.values())), 4)
        self.assertEqual(
            sorted(set((x["masked_tokens"] for x in intervals.values()))),
            [0, 88, 136, 160, 184, 392, 520, 688],
        )
        for x in intervals.values():
            self.assertEqual(x["start"] % 8, 0)
            self.assertEqual(x["stop"] % 8, 0)
            self.assertLessEqual(x["stop"], x["query_start"])
            if x["masked_tokens"]:
                self.assertGreaterEqual(x["start"], x["value_end"] + 128)

    def test_real_cpu_runner_mask_and_four_noops(self):
        torch.set_num_threads(1)
        model, tokenizer, _, _, rows, _ = fixture()
        model.eval()
        self.assertEqual(model.config.num_persistent_tokens, 8)
        original_parameters = {
            k: v.detach().clone() for k, v in model.state_dict().items()
        }
        for row in rows:
            row["prompt"] = row["prompt"].replace(
                "What is the number", "What is the special magic number"
            )
            row["input"] = row["prompt"]
            row["prompt_input_ids"] = tokenizer.encode(
                row["prompt"], add_special_tokens=False
            )
            row["metadata"]["fact_token_spans"] = [
                evidence_distance(row, tokenizer, "ruler")["support_span"]["token"]
            ]
        intervals = intervals_for(rows, tokenizer, model.config)
        self.assertTrue(all((x["masked_tokens"] > 0 for x in intervals.values())))
        benchmark = RulerBenchmark("niah_single_1")
        examples = [benchmark.prepare(r, tokenizer) for r in rows]
        provenance = {
            "checkpoint": "cpu-filler-mask",
            "tokenizer": "cpu-tokenizer",
            "precision": "fp32",
        }
        generation = {
            "max_new_tokens": 2,
            "do_sample": False,
            "execution_block_size": 128,
        }
        with TemporaryDirectory() as directory:
            root = Path(directory)
            backends = {
                "normal": QwenBackend(model, tokenizer, provenance, generation),
                "masked": MaskedBackend(
                    model, tokenizer, provenance, generation, intervals
                ),
                "noop": MaskedBackend(
                    model,
                    tokenizer,
                    provenance,
                    generation,
                    {
                        k: dict(v, start=v["stop"], masked_tokens=0)
                        for k, v in intervals.items()
                    },
                ),
                "masked-off": MaskedBackend(
                    model, tokenizer, provenance, generation, intervals, 0.0
                ),
            }
            predictions = {}
            traces = {}
            for name, backend in backends.items():
                result = run(
                    backend,
                    benchmark,
                    examples,
                    root / name,
                    {"split": "cpu"},
                    save_traces=True,
                    generation_batch_size=4,
                )
                self.assertEqual(result["examples"], 4)
                predictions[name] = read_results(
                    root / name / "predictions.jsonl", "example_id"
                )
                traces[name] = {
                    k: json.loads(
                        gzip.decompress(
                            (
                                root
                                / name
                                / next(
                                    (
                                        a["path"]
                                        for a in p["artifacts"]
                                        if a["kind"] == "memory_trace"
                                    )
                                )
                            ).read_bytes()
                        )
                    )
                    for k, p in predictions[name].items()
                }
            for row in rows:
                k = row["example_id"]
                interval = intervals[k]
                self.assertEqual(
                    predictions["normal"][k]["generated_token_ids"],
                    predictions["noop"][k]["generated_token_ids"],
                )
                self.assertEqual(
                    traces["normal"][k]["writes"], traces["noop"][k]["writes"]
                )
                self.assertEqual(
                    traces["normal"][k]["reads"], traces["noop"][k]["reads"]
                )

                def text_writes(name):
                    return [
                        e
                        for e in traces[name][k]["writes"]
                        if e["position"] is not None
                    ]

                normal = text_writes("normal")
                masked = text_writes("masked")
                self.assertEqual(
                    [e for e in normal if e["position"] < interval["start"]],
                    [e for e in masked if e["position"] < interval["start"]],
                )
                selected = [
                    e
                    for e in masked
                    if interval["start"] <= e["position"] < interval["stop"]
                ]
                self.assertTrue(selected)
                self.assertTrue(
                    all(
                        (
                            not e["write_enabled"]
                            and e["write_strength"] == 0
                            and (e["proposed_write_norm"] == 0)
                            and e["updates_enabled"]
                            for e in selected
                        )
                    )
                )
                self.assertTrue(
                    any((e["net_weight_change_norm"] > 0 for e in selected))
                )
                self.assertTrue(
                    all(
                        (
                            e["write_enabled"]
                            for e in masked
                            if e["position"] >= interval["stop"]
                        )
                    )
                )
            for k, v in model.state_dict().items():
                self.assertTrue(torch.equal(original_parameters[k], v))
            self.assertFalse(model.model._forward_pre_hooks)
