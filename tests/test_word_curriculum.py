"""Actual-tokenizer data contracts and tiny-model end-to-end recovery workers."""

import json
import sys
import types
import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import torch
from test_acquisition32 import fixture
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoTokenizer, PreTrainedTokenizerFast

import scripts.modal_word_curriculum as worker
from evaluation.storage import atomic_json, file_sha256
from scripts.ruler_recovery_transfer_data import RULER_NOISE, TRANSFER_DESIGN, transform
from scripts.ruler_word_curriculum_data import build as build_curriculum
from scripts.ruler_word_recovery_data import VALUES, build

P = (
    Path(__file__).resolve().parents[1]
    / "experiment_results/taal/64_multiepoch_retrieval_2026-12-01"
)


class CurriculumTests(unittest.TestCase):
    def test_actual_qwen_matched_curricula_and_sealed_test(self):
        from collections import Counter

        from scripts.external_retrieval_panel_data import MODEL_REVISION

        tokenizer = AutoTokenizer.from_pretrained(
            "Qwen/Qwen3-0.6B-Base", revision=MODEL_REVISION, local_files_only=True
        )
        source = P / "word-recovery"
        with TemporaryDirectory() as tmp:
            all_rows = {}
            for condition in ("controlled", "noise-mixture"):
                destination = Path(tmp) / condition
                build_curriculum(
                    tokenizer,
                    source / "prepared-final",
                    source / "transfer-prepared",
                    source / "successful-word/immutable-metadata.json",
                    destination,
                    condition,
                )
                (destination / "test.jsonl").write_text("SEALED POISON")
                rows, manifest = worker.prepare_data(
                    destination,
                    file_sha256(destination / "manifest.json"),
                    Path(tmp) / (condition + "-runtime"),
                    tokenizer,
                )
                self.assertFalse(
                    (Path(tmp) / (condition + "-runtime/test.jsonl")).exists()
                )
                self.assertEqual(
                    manifest["parent_metadata_sha256"],
                    "7dd69eb43a5c0b717689b6aa88058d3c3a94c32eef1299014d7c4f98a503c0ac",
                )
                for gap in (160, 256, 384, 512):
                    selected = [
                        row
                        for row in rows["train"]
                        if row["metadata"]["verified_gap_tokens"] == gap
                    ]
                    self.assertEqual(
                        Counter(row["answer"] for row in selected),
                        Counter({value: 4 for value in VALUES}),
                    )
                    if condition == "noise-mixture":
                        self.assertEqual(
                            Counter(
                                row["answer"]
                                for row in selected
                                if row["metadata"]["filler_kind"] == "ruler-noise"
                            ),
                            Counter({value: 2 for value in VALUES}),
                        )
                all_rows[condition] = rows
            for left, right in zip(
                all_rows["controlled"]["train"], all_rows["noise-mixture"]["train"]
            ):
                self.assertEqual(
                    (left["example_id"], left["answer"], len(left["input_ids"])),
                    (right["example_id"], right["answer"], len(right["input_ids"])),
                )
            self.assertEqual(
                all_rows["controlled"]["val"], all_rows["noise-mixture"]["val"]
            )

    def test_actual_cpu_workers_both_conditions(self):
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
            json.loads((parent / "training_metadata.json").read_text())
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

            transfer = root / "transfer"
            transfer.mkdir()
            val = [
                json.loads(line)
                for line in (dataset / "val.jsonl").read_text().splitlines()
            ][:32]
            atomic_json(
                transfer / "cohorts.json",
                {
                    "controlled512": [
                        transform(
                            row, tokenizer, row["metadata"]["filler_text"] + " ", 512
                        )
                        for row in val
                    ],
                    "ruler_noise160": [
                        transform(row, tokenizer, RULER_NOISE, 160) for row in val
                    ],
                },
            )
            atomic_json(
                transfer / "manifest.json",
                {
                    "design_version": TRANSFER_DESIGN,
                    "source_manifest_sha256": file_sha256(dataset / "manifest.json"),
                    "cohorts_sha256": file_sha256(transfer / "cohorts.json"),
                },
            )
            parent = parents["successful-word"]
            metadata = json.loads((parent / "training_metadata.json").read_text())
            state = torch.load(parent / "trainer_state.pt", weights_only=False)
            state["progress"]["step"] = 128
            metadata["progress"]["step"] = 128
            torch.save(state, parent / "trainer_state.pt")
            metadata["files"]["trainer_state.pt"] = file_sha256(
                parent / "trainer_state.pt"
            )
            atomic_json(parent / "training_metadata.json", metadata)
            for case in (
                "controlled",
                "noise-mixture",
                "prefix-diversity",
                "continuation-control",
                "small-prefix-mixture",
                "medium-after-small",
                "large-prefix-mixture",
            ):
                condition = (
                    "small-prefix-mixture" if case == "medium-after-small" else case
                )
                prefix = condition in (
                    "prefix-diversity",
                    "continuation-control",
                    "small-prefix-mixture",
                    "large-prefix-mixture",
                )
                small_prefix = condition in (
                    "small-prefix-mixture",
                    "large-prefix-mixture",
                )
                curriculum = root / ("curriculum-" + case)
                build_curriculum(
                    tokenizer,
                    dataset,
                    transfer,
                    parent / "training_metadata.json",
                    curriculum,
                    "noise-mixture" if prefix else condition,
                )
                if prefix:
                    import copy

                    manifest = json.loads((curriculum / "manifest.json").read_text())
                    source_sha = file_sha256(curriculum / "manifest.json")
                    controls = json.loads((curriculum / "cohorts.json").read_text())
                    base = [
                        json.loads(x)
                        for x in (curriculum / "val.jsonl").read_text().splitlines()
                    ]
                    controls.update(
                        base128=base,
                        late_fact_0=controls["ruler_noise160"],
                        late_fact_1=controls["controlled512"],
                        early_noise512=controls["controlled512"],
                    )
                    probes = {}
                    validation = []
                    for panel, originals in [
                        ("early160", controls["ruler_noise160"]),
                        ("early512", controls["controlled512"]),
                        ("late160", controls["late_fact_0"]),
                        ("late512", controls["late_fact_1"]),
                    ]:
                        probes[panel] = originals[:8]
                        for original in originals[:8]:
                            row = copy.deepcopy(original)
                            row["example_id"] += "-" + panel
                            row["index"] = row["example_id"]
                            row["group_id"] += "-" + panel
                            row["metadata"].update(
                                family_id=row["group_id"], probe_panel=panel
                            )
                            validation.append(row)
                    (curriculum / "val.jsonl").write_text(
                        "".join(json.dumps(r) + "\n" for r in validation)
                    )
                    if small_prefix:
                        for name, source in (
                            ("late3841608", "late_fact_0"),
                            ("late3845128", "late_fact_1"),
                        ):
                            controls[name] = (
                                controls[source][:4] + controls[source][20:24]
                            )
                    atomic_json(curriculum / "cohorts.json", controls)
                    atomic_json(curriculum / "probes.json", probes)
                    state = torch.load(parent / "trainer_state.pt", weights_only=False)
                    state["data"]["identity"]["manifest_sha256"] = source_sha
                    torch.save(state, parent / "trainer_state.pt")
                    metadata = json.loads(
                        (parent / "training_metadata.json").read_text()
                    )
                    metadata["files"]["trainer_state.pt"] = file_sha256(
                        parent / "trainer_state.pt"
                    )
                    atomic_json(parent / "training_metadata.json", metadata)
                    manifest.update(
                        design_version=worker.PREFIX_DESIGN,
                        condition=condition,
                        source_manifest_sha256=source_sha,
                        parent_metadata_sha256=file_sha256(
                            parent / "training_metadata.json"
                        ),
                        cohorts_sha256=file_sha256(curriculum / "cohorts.json"),
                        probes_sha256=file_sha256(curriculum / "probes.json"),
                    )
                    if small_prefix:
                        manifest.update(
                            prefixes=[0, 32, 64, 96], pretraining_parent_probe=True
                        )
                    if case == "medium-after-small":
                        manifest.update(
                            prefixes=[0, 64, 128, 192],
                            stage_purpose="medium-after-small",
                            parent_training_manifest_sha256=source_sha,
                            source_manifest_sha256="c" * 64,
                        )
                    if case == "large-prefix-mixture":
                        manifest.update(
                            prefixes=[0, 128, 256, 384],
                            stage_purpose="large-after-medium",
                            parent_training_manifest_sha256=source_sha,
                            source_manifest_sha256="c" * 64,
                        )
                    manifest["files"]["val"] = {
                        "rows": 32,
                        "sha256": file_sha256(curriculum / "val.jsonl"),
                    }
                    atomic_json(curriculum / "manifest.json", manifest)
                (curriculum / "test.jsonl").write_text("SEALED POISON")
                request = {
                    "name": "cpu-" + case,
                    "dataset_sha256": "a" * 64,
                    "source_sha256": "b" * 64,
                    "suite": "varied-answer-eos",
                    "hours": 2,
                    "attempts": 1,
                }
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
                    if prefix:
                        with self.assertRaisesRegex(
                            ValueError, "Wrong immutable recovery parent"
                        ):
                            worker.learn.local(
                                request | {"name": request["name"] + "-bad-parent"},
                                str(parent),
                                "0" * 64,
                                str(curriculum),
                                file_sha256(curriculum / "manifest.json"),
                                condition,
                                "cpu",
                            )
                        original_manifest = (curriculum / "manifest.json").read_bytes()
                        bad_manifest = json.loads(original_manifest)
                        identity_key = (
                            "parent_training_manifest_sha256"
                            if case in ("medium-after-small", "large-prefix-mixture")
                            else "source_manifest_sha256"
                        )
                        bad_manifest[identity_key] = "0" * 64
                        atomic_json(curriculum / "manifest.json", bad_manifest)
                        with self.assertRaisesRegex(
                            ValueError, "parent dataset differs"
                        ):
                            worker.learn.local(
                                request | {"name": request["name"] + "-bad-source"},
                                str(parent),
                                file_sha256(parent / "training_metadata.json"),
                                str(curriculum),
                                file_sha256(curriculum / "manifest.json"),
                                condition,
                                "cpu",
                            )
                        (curriculum / "manifest.json").write_bytes(original_manifest)
                    result = worker.learn.local(
                        request,
                        str(parent),
                        file_sha256(parent / "training_metadata.json"),
                        str(curriculum),
                        file_sha256(curriculum / "manifest.json"),
                        condition,
                        "cpu",
                    )
                self.assertTrue(result["complete"], result)
                if small_prefix:
                    parent_audit = result["parent_probe"]["conditions"]["parent/val"]
                    self.assertTrue(parent_audit["complete"])
                    self.assertEqual(parent_audit["completed"], 32)
                    baseline_dir = (
                        root / "output" / request["name"] / "parent-probe/parent/val"
                    )
                    self.assertEqual(
                        len(
                            list((baseline_dir / "memory_traces/episodes").glob("*.gz"))
                        ),
                        32,
                    )
                    examples = json.loads((baseline_dir / "examples.json").read_text())
                    self.assertEqual(
                        [r["prompt"]["token_ids"] for r in examples],
                        [r["prompt_input_ids"] for r in validation],
                    )
                self.assertEqual(result["progress"]["examples_seen"], 512)
                if prefix:
                    for step in ("64", "128"):
                        probe = result["generated_validation_probes"][step]
                        self.assertTrue(probe["complete"])
                        self.assertTrue(
                            (
                                root
                                / "output"
                                / request["name"]
                                / "probes"
                                / f"step-{step}"
                                / "val"
                                / "predictions.jsonl"
                            ).exists()
                        )
                        self.assertEqual(
                            sum(v["completed"] for v in probe["panels"].values()), 32
                        )
                    self.assertFalse(
                        (
                            root / "output" / request["name"] / "dataset/test.jsonl"
                        ).exists()
                    )
                self.assertEqual(
                    sum(c["completed"] for c in result["audit"]["conditions"].values()),
                    80 if small_prefix else 64 if prefix else 256,
                )
                self.assertEqual(
                    len(
                        list(
                            (root / "output" / request["name"] / "audit-step128").glob(
                                "*/*/memory_traces/episodes/*.gz"
                            )
                        )
                    ),
                    80 if small_prefix else 64 if prefix else 256,
                )
