"""Actual-tokenizer data contracts and tiny-model end-to-end recovery workers."""

from contextlib import chdir
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import types
import sys
import unittest
from unittest.mock import MagicMock, patch

import torch
from transformers import AutoTokenizer, PreTrainedTokenizerFast
from tokenizers import Tokenizer, models, pre_tokenizers
from evaluation.storage import atomic_json, file_sha256
from scripts.external_retrieval_panel_data import MODEL_REVISION
from scripts.ruler_word_recovery_data import build, VALUES
import scripts.modal_word_recovery as worker
from test_acquisition32 import fixture

P = (
    Path(__file__).resolve().parents[1]
    / "experiment_results/taal/64_multiepoch_retrieval_2026-12-01"
)


class RecoveryTests(unittest.TestCase):
    def test_actual_qwen_dataset_contract(self):
        tokenizer = AutoTokenizer.from_pretrained(
            "Qwen/Qwen3-0.6B-Base", revision=MODEL_REVISION, local_files_only=True
        )
        src = P / "word-recovery/prepared-final"
        with TemporaryDirectory() as tmp:
            rows, manifest = worker.prepare_data(
                src, file_sha256(src / "manifest.json"), Path(tmp) / "data", tokenizer
            )
            self.assertEqual(
                [len(rows[x]) for x in ("train", "val", "regression")], [32, 128, 8]
            )
            self.assertFalse((Path(tmp) / "data/test.jsonl").exists())
            self.assertEqual(
                {
                    r["metadata"]["query_start_token"]
                    - r["metadata"]["value_token_span"][1]
                    for r in rows["val"]
                },
                {160},
            )
            self.assertEqual(
                {
                    len(r["input_ids"]) - len(r["prompt_input_ids"])
                    for r in rows["train"]
                },
                {2},
            )
            self.assertEqual(set(r["answer"] for r in rows["train"]), set(VALUES))
            self.assertFalse(
                {r["metadata"]["query_key"] for r in rows["train"]}
                & {r["metadata"]["query_key"] for r in rows["val"]}
            )

    def test_actual_cpu_workers_both_parent_conditions(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent, _, _, _ = fixture(root)
            vocab = {"[UNK]": 0, "[EOS]": 1}
            for token in list(VALUES) + [
                "A",
                "special",
                "magic",
                "word",
                "is",
                "hidden",
                "within",
                "the",
                "following",
                "text",
                ".",
                "One",
                "of",
                "words",
                "for",
                ":",
                "The",
                "passage",
                "describes",
                "a",
                "quiet",
                "room",
                "person",
                "sits",
                "beside",
                "table",
                "and",
                "opens",
                "book",
                "Nothing",
                "else",
                "happens",
                "What",
                "mentioned",
                "in",
                "provided",
                "?",
                "train",
                "val",
                "test",
            ]:
                if token not in vocab:
                    vocab[token] = len(vocab)
            raw = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
            raw.pre_tokenizer = pre_tokenizers.Whitespace()
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_object=raw,
                unk_token="[UNK]",
                eos_token="[EOS]",
                pad_token="[UNK]",
            )
            tokenizer.save_pretrained(parent)
            original = json.loads((parent / "training_metadata.json").read_text())
            import shutil

            parents = {}
            for name, step in [("successful-word", 1920), ("numeric-adapted", 256)]:
                path = root / name
                shutil.copytree(parent, path)
                metadata = json.loads((path / "training_metadata.json").read_text())
                metadata["progress"]["step"] = step
                state = torch.load(path / "trainer_state.pt", weights_only=False)
                state["progress"]["step"] = step
                torch.save(state, path / "trainer_state.pt")
                cfg = json.loads((path / "config.json").read_text())
                cfg["eos_token_id"] = 1
                cfg["pad_token_id"] = 0
                atomic_json(path / "config.json", cfg)
                metadata["files"] = {
                    p.name: file_sha256(p)
                    for p in path.iterdir()
                    if p.is_file() and p.name != "training_metadata.json"
                }
                atomic_json(path / "training_metadata.json", metadata)
                parents[name] = path
            phrases = root / "phrases.json"
            atomic_json(
                phrases,
                {
                    "regression": json.loads(
                        (P / "broader-components/prepared/cohorts.json").read_text()
                    )["regression"][:8]
                },
            )
            # Regression controls use this test tokenizer, while retaining original phrase text.
            phrase = json.loads(phrases.read_text())
            for r in phrase["regression"]:
                ids = tokenizer.encode(r["prompt"], add_special_tokens=False)
                answer = tokenizer.encode(
                    " " + r["answer"], add_special_tokens=False
                ) + [1]
                r.update(
                    prompt_input_ids=ids,
                    input_ids=ids + answer,
                    labels=[-100] * len(ids) + answer,
                )
            atomic_json(phrases, phrase)
            dataset = root / "recovery-data"
            build(
                tokenizer,
                parents["successful-word"] / "training_metadata.json",
                parents["numeric-adapted"] / "training_metadata.json",
                phrases,
                dataset,
            )
            (dataset / "test.jsonl").write_text("SEALED POISON")

            def cpu_train(
                recipe,
                name,
                output,
                deadline,
                attempt,
                initial_checkpoint=None,
                probe_policy="recipe",
            ):
                state = torch.load(
                    initial_checkpoint / "trainer_state.pt", weights_only=False
                )
                self.assertEqual(state["optimizer"]["state"], {})
                self.assertEqual(state["progress"]["step"], 0)
                import training.train as cli

                cuda = types.SimpleNamespace(
                    is_available=lambda: True,
                    set_device=lambda _: None,
                    is_bf16_supported=lambda: True,
                    get_device_name=lambda _: "CPU",
                )

                class CpuTorch:
                    def __getattr__(self, key):
                        if key == "cuda":
                            return cuda
                        if key == "device":
                            return lambda *a, **k: torch.device("cpu")
                        return getattr(torch, key)

                fake = MagicMock()
                fake.id = name
                with (
                    patch.object(
                        cli.AutoTokenizer, "from_pretrained", return_value=tokenizer
                    ),
                    patch.object(cli, "torch", CpuTorch()),
                    patch.object(
                        cli.wandb,
                        "init",
                        return_value=MagicMock(
                            __enter__=lambda _: fake, __exit__=lambda *a: False
                        ),
                    ),
                    patch.object(
                        sys,
                        "argv",
                        [
                            "training.train",
                            "--config",
                            str(recipe),
                            "--resume",
                            str(initial_checkpoint),
                            "--probe-policy",
                            "recipe",
                            "--checkpoint-retention",
                            "rolling",
                        ],
                    ),
                    patch.dict("os.environ", {"CHECKPOINT_RUN_ID": name}),
                ):
                    cli.main()
                return {"returncode": 0}

            for condition, parent in parents.items():
                request = dict(
                    name="cpu-" + condition,
                    dataset_sha256="a" * 64,
                    source_sha256="b" * 64,
                    suite="varied-answer-eos",
                    hours=2,
                    attempts=1,
                )
                with (
                    chdir(root),
                    patch.object(worker, "prepare_workspace"),
                    patch.object(
                        worker, "initial_checkpoint_source", return_value=parent
                    ),
                    patch.object(worker, "artifacts", MagicMock()),
                    patch.object(worker, "cache", MagicMock()),
                    patch.object(worker, "executions", MagicMock()),
                    patch.object(
                        worker.modal, "current_function_call_id", return_value="cpu"
                    ),
                    patch.object(worker, "train_until_deadline", side_effect=cpu_train),
                    patch("scripts.modal_ruler_numeric.artifacts", MagicMock()),
                ):
                    result = worker.learn.local(
                        request,
                        str(parent),
                        file_sha256(parent / "training_metadata.json"),
                        str(dataset),
                        file_sha256(dataset / "manifest.json"),
                        condition,
                        "cpu",
                    )
                self.assertTrue(result["complete"], result)
                self.assertEqual(result["progress"]["examples_seen"], 512)
                self.assertEqual(
                    sum(c["completed"] for c in result["audit"]["conditions"].values()),
                    200,
                )
                self.assertEqual(
                    len(
                        list(
                            (root / "output" / request["name"] / "audit-step128").glob(
                                "*/*/memory_traces/episodes/*.gz"
                            )
                        )
                    ),
                    200,
                )
