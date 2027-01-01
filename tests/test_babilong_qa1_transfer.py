"""Real tokenizer panel and complete CPU three-condition shared evaluation."""

from contextlib import chdir
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch
import torch
from transformers import AutoTokenizer
from architectures.ttcd.qwen.causal_lm import TTCDQwen3ForCausalLM
from evaluation.storage import atomic_json, file_sha256
from evaluation.shared.benchmarks import BabilongBenchmark
from scripts.babilong_qa1_transfer_data import (
    build,
    annotate,
    build_answer_cue,
    AnswerCueBenchmark,
)
from scripts.external_retrieval_panel_data import MODEL_REVISION
from scripts.retrieval_parallel_audit import baseline_config
import scripts.modal_babilong_qa1_transfer as worker
from test_ruler_gradient_distance import fixture


class Qa1TransferTests(unittest.TestCase):
    def raw(self):
        return [
            dict(
                input=f"John went to the kitchen. A room has {i} books. Mary journeyed to the hallway. "
                + "The room is quiet. " * 50,
                question="Where is Mary?",
                target="hallway",
            )
            for i in range(100)
        ]

    def test_actual_tokenizer_and_official_prompt(self):
        tok = AutoTokenizer.from_pretrained(
            "Qwen/Qwen3-0.6B-Base", revision=MODEL_REVISION, local_files_only=True
        )
        raw = self.raw()[0]
        row = annotate(raw, 64, tok)
        self.assertEqual(row["input"], raw["input"])
        self.assertEqual(row["question"], raw["question"])
        self.assertEqual(row["target"], raw["target"])
        self.assertEqual(
            row["prompt_input_ids"],
            list(BabilongBenchmark("qa1").prepare(row, tok).prompt.token_ids),
        )
        self.assertTrue(row["metadata"]["fully_evicted_before_query"])
        self.assertEqual(row["metadata"]["support_visibility"], "evicted")
        with self.assertRaisesRegex(ValueError, "support"):
            annotate(dict(raw, target="garden"), 64, tok)

    def test_actual_worker_three_models_and_source_preservation(self):
        torch.set_num_threads(1)
        model, tok, _, _, _, _ = fixture()
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "source.json"
            atomic_json(raw, self.raw())
            dataset = root / "dataset"
            build(tok, raw, dataset)
            cued = root / "cued"
            build_answer_cue(tok, dataset, cued)
            source = root / "mixed-step128-immutable"
            model.save_pretrained(source)
            tok.save_pretrained(source)
            torch.save({}, source / "trainer_state.pt")
            metadata = {
                "progress": {
                    "step": 128,
                    **{
                        k: 0
                        for k in (
                            "skipped_updates",
                            "nan_losses",
                            "nan_gradients",
                            "infinite_losses",
                            "infinite_gradients",
                        )
                    },
                },
                "files": {
                    p.name: file_sha256(p) for p in source.iterdir() if p.is_file()
                },
            }
            atomic_json(source / "training_metadata.json", metadata)
            before = {p.name: file_sha256(p) for p in source.iterdir() if p.is_file()}

            def baseline(mode, device, output, parity_row=None, precision="bf16"):
                self.assertEqual(precision, "fp32")
                m = TTCDQwen3ForCausalLM(
                    baseline_config(model.config, 4096 if mode == "u_full" else 128)
                )
                with torch.no_grad():
                    for p in m.parameters():
                        p.zero_()
                return m.eval(), tok, {"checkpoint": "cpu-bare", "tokenizer": "cpu"}

            request = dict(
                name="cpu-qa1-transfer",
                dataset_sha256="a" * 64,
                source_sha256="b" * 64,
                suite="varied-answer-eos",
                hours=0.25,
                attempts=1,
            )

            def workspace(_):
                if not (root / "output").exists():
                    (root / "artifacts").mkdir()
                    (root / "output").symlink_to(
                        root / "artifacts", target_is_directory=True
                    )

            with (
                chdir(root),
                patch.object(worker, "prepare_workspace", side_effect=workspace),
                patch.object(worker, "initial_checkpoint_source", return_value=source),
                patch.object(worker, "executions", MagicMock()),
                patch.object(worker, "artifacts", MagicMock()),
                patch.object(
                    worker.modal, "current_function_call_id", return_value="cpu"
                ),
                patch.object(worker, "load_baseline", side_effect=baseline),
            ):
                for mode, panel in [
                    (m, d)
                    for d in (dataset, cued)
                    for m in ("trained", "u_full", "u_sw128")
                ]:
                    result = worker.evaluate.local(
                        dict(
                            request,
                            name="cpu-qa1-" + mode.replace("_", "-") + "-" + panel.name,
                        ),
                        str(source),
                        file_sha256(source / "training_metadata.json"),
                        str(panel),
                        file_sha256(panel / "manifest.json"),
                        mode,
                        "cpu",
                    )
                    self.assertTrue(result["complete"])
                    self.assertEqual(result["completed"], 32)
                    self.assertEqual(
                        sum(v["count"] for v in result["visibility_strata"].values()),
                        32,
                    )
                with self.assertRaisesRegex(ValueError, "panel changed"):
                    worker.evaluate.local(
                        request,
                        str(source),
                        "x",
                        str(dataset),
                        "0" * 64,
                        "trained",
                        "cpu",
                    )
            self.assertEqual(
                before,
                {p.name: file_sha256(p) for p in source.iterdir() if p.is_file()},
            )


if __name__ == "__main__":
    unittest.main()
