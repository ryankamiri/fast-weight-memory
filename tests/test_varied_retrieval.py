"""Split integrity, controlled edits, open-value scoring and cloud recipe checks."""

from collections import Counter
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tokenizers.decoders import ByteLevel
from jaxtyping import Int
import torch
import yaml

from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from data.retrieval import load_retrieval_splits
from data.legacy.taal_workshop import SOURCES
from data.legacy.varied_retrieval import VariedRetrievalConfig, build_bundle, write_bundle
from scripts.cloud_training import CloudRun, stage_command, stage_environment
from scripts import modal_training
from scripts.retrieval_exposure_audit import Allocation
from scripts.varied_retrieval import compare_epochs, epoch_checkpoint_ready, generation, pipeline, retain_best_epoch
from scripts.varied_retrieval_preflight import EPOCH_PHASES, EPOCH_STEPS, check_inputs, check_recipes, validate_row
from scripts.varied_retrieval_scoring import VariedRetrievalBenchmark, accuracy_summary, gap_summary, intervention_summary, leading_value_correct, paired_comparison
from training.config import load_config
from training.retrieval_validation import select_probe_families
from training.train import configure_trainable_parameters
from tests import test_taal_qwen_causal_lm
from test_balanced_retrieval import tiny_tokenizer
from test_cloud_training import FakeExecutions


def fixture_pools(tokenizer):
    pools = {}
    rng = random.Random(123)
    for source in SOURCES:
        documents = []
        for index in range(24):
            text = " ".join("".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=8)) for _ in range(450))
            documents.append({"source": source, "source_record": index, "document_index": index,
                              "document_sha256": hashlib.sha256(text.encode()).hexdigest(),
                              "input_ids": tokenizer.encode(text, add_special_tokens=False)})
        pools[source] = documents
    return pools


class VariedRetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = tiny_tokenizer()
        cls.tokenizer.backend_tokenizer.decoder = ByteLevel()
        cls.config = VariedRetrievalConfig(train_examples=256, val_examples=128, test_examples=128,
                                          diagnostic_families=8, max_sequence_tokens=2048)
        cls.pools = fixture_pools(cls.tokenizer)
        cls.bundle, cls.documents = build_bundle(cls.tokenizer, cls.config, cls.pools)

    def test_generation_is_deterministic_and_preserves_adjacent_remapped_training_pairs(self):
        repeated, _ = build_bundle(self.tokenizer, self.config, self.pools)
        self.assertEqual(self.bundle, repeated)
        train = self.bundle["train"]
        for index in range(0, len(train), 2):
            first, second = train[index:index + 2]
            self.assertEqual(first["metadata"]["query_key"], second["metadata"]["query_key"])
            self.assertNotEqual(first["answer"], second["answer"])
            self.assertNotEqual(first["metadata"]["filler_text"], second["metadata"]["filler_text"])
        probes = select_probe_families(train, 8)
        self.assertEqual(probes, train[:16])

    def test_novel_values_templates_and_layouts_vary_independently(self):
        for split in ("val", "test"):
            cells = Counter(tuple(row["metadata"][field] for field in (
                "answer_kind", "value_exposure", "template_exposure", "requested_gap_tokens", "requested_prefix_tokens"))
                for row in self.bundle[split])
            self.assertEqual(len(cells), 128)
            self.assertEqual(set(cells.values()), {1})
        train_values = {row["answer"] for row in self.bundle["train"]}
        for split in ("val", "test"):
            for row in self.bundle[split]:
                self.assertEqual(row["answer"] in train_values, row["metadata"]["value_exposure"] == "familiar")

    def test_export_preflight_and_training_loader_keep_test_locked(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "dataset"
            write_bundle(self.tokenizer, self.config, self.pools, root)
            manifest = check_inputs(root)
            self.assertEqual(manifest["files"]["val_diagnostics"]["rows"], 32)
            config = load_config("training/configs/taal/varied_retrieval_answer_only.yaml")
            config.data.manifest_path = str(root / "manifest.json")
            config.data.split_files = {name: str(root / f"{name}.jsonl") for name in ("train", "val")}
            config.data.seq_len = 2048
            (root / "test.jsonl").unlink()
            rows, _ = load_retrieval_splits(config.data)
            self.assertEqual(set(rows), {"train", "val"})
            self.assertEqual(len(rows["train"]), 256)
            with self.assertRaisesRegex(ValueError, "never overwrite"):
                write_bundle(self.tokenizer, self.config, self.pools, root)

    def test_preflight_recomputes_span_and_supervision_instead_of_trusting_metadata(self):
        row = json.loads(json.dumps(self.bundle["val"][0]))
        validate_row(row, self.config, self.tokenizer)
        row["metadata"]["verified_gap_tokens"] += 1
        with self.assertRaisesRegex(ValueError, "measured fact span"):
            validate_row(row, self.config, self.tokenizer)
        row = json.loads(json.dumps(self.bundle["val"][0]))
        row["labels"][-2] = -100
        with self.assertRaisesRegex(ValueError, "supervision"):
            validate_row(row, self.config, self.tokenizer)

    def test_missing_fact_requires_explicit_abstention_not_empty_generation(self):
        benchmark = VariedRetrievalBenchmark()
        missing = next(row for row in self.bundle["val_diagnostics"] if row["metadata"]["variant"] == "missing")
        self.assertEqual(missing["answer"], "no answer")
        self.assertEqual(missing["metadata"]["bindings"], {})
        example = benchmark.prepare(missing, self.tokenizer)
        self.assertEqual(benchmark.score(example, "no answer")["correct_abstention_rate"], 1)
        self.assertEqual(benchmark.score(example, "")["correct_abstention_rate"], 0)
        self.assertEqual(benchmark.score(example, "12345")["correct_abstention_rate"], 0)

    def test_complete_value_metric_is_open_vocabulary_and_does_not_reward_substrings(self):
        for hypothesis, reference, expected in (
            ("violet castle", "violet castle", True), ("violet castle extra", "violet castle", True),
            ("violet castles", "violet castle", False), ("not violet castle", "violet castle", False),
            ("12345", "12345", True), ("123456", "12345", False), ("12345.6", "12345", False),
            ("12345.", "12345", True), ("no answer", "no answer", True), ("", "no answer", False),
        ):
            self.assertEqual(leading_value_correct(hypothesis, reference), expected)
        row = self.bundle["val"][0]
        benchmark = VariedRetrievalBenchmark()
        example = benchmark.prepare(row, self.tokenizer)
        scores = benchmark.score(example, row["answer"] + " extra")
        self.assertEqual(scores["exact_match"], 0)
        self.assertEqual(scores["leading_value_correct"], 1)

    def test_diagnostic_denominators_and_paired_comparisons(self):
        rows = self.bundle["val_diagnostics"]
        predictions = {row["example_id"]: {"hypothesis": row["answer"], "stop_reason": "eos", "generated_tokens": 3} for row in rows}
        summary = intervention_summary(rows, predictions)
        self.assertEqual(summary["families"], 8)
        self.assertEqual(summary["remapping_both_correct"], 8)
        self.assertEqual(summary["missing_correct_abstention"], 8)
        self.assertEqual(accuracy_summary(rows, predictions)["strata"]["answerable=False"]["total"], 8)
        empty = {key: {"hypothesis": "", "stop_reason": "eos", "generated_tokens": 1} for key in predictions}
        comparison = paired_comparison(rows, predictions, empty)
        self.assertEqual(comparison["gains"], 32)
        self.assertEqual(accuracy_summary(rows, empty)["strata"]["all"]["immediate_eos"], 32)

    def test_configs_are_matched_and_cloud_commands_select_the_right_inputs(self):
        self.assertEqual(check_recipes()["changed_fields"], ["loss.eos_weight", "wandb.name"])
        for suite, arm in (("varied-answer-only", "answer_only"), ("varied-answer-eos", "answer_eos")):
            run = CloudRun(suite, "a" * 64, "b" * 64, suite, hours=3)
            self.assertEqual(run.dataset_kind, "varied-retrieval")
            self.assertEqual(run.phases, EPOCH_PHASES)
            self.assertEqual(stage_command(run, "epoch-1")[-2:], ["--arm", arm])
            config = load_config(f"training/configs/taal/varied_retrieval_{arm}.yaml")
            self.assertEqual(config.model.execution_precision, "fp32")
            self.assertEqual(config.training.max_steps, 6144)
            self.assertEqual(config.model.memory_max_write_grad_norm, 1.0)
            self.assertEqual(config.model.working_memory_size, 128)
            self.assertIsNone(config.training.initialize_from_checkpoint)
        baseline = CloudRun("varied-baselines", "a" * 64, "b" * 64, "varied-baselines")
        self.assertEqual(baseline.phases, ("baselines",))

    def test_multitoken_training_clipping_and_real_traces_on_cpu(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        config = test_taal_qwen_causal_lm.TaalQwen3CausalLMTests().config(
            vocab_size=len(self.tokenizer), eos_token_id=self.tokenizer.eos_token_id,
            working_memory_size=128, max_persistent_kv_tokens=0,
            execution_precision="fp32", memory_max_write_grad_norm=1.0,
        )
        model = TaalQwen3ForCausalLM(config)
        model.model.layers[0].taal.residual_gate.data.fill_(0.05)
        parameters = configure_trainable_parameters(model, "taal_only")
        row = min(self.bundle["train"], key=lambda item: len(item["input_ids"]))
        ids: Int[torch.Tensor, "1 S"] = torch.tensor([row["input_ids"]])
        labels: Int[torch.Tensor, "1 S"] = torch.tensor([row["labels"]])
        optimizer = torch.optim.AdamW(parameters, lr=3e-4)
        for eos_weight in (0.0, 1.0):
            optimizer.zero_grad()
            result = model(ids, labels=labels, eos_loss_weight=eos_weight)
            self.assertTrue(torch.isfinite(result.loss))
            result.loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            self.assertGreater(float(norm), 0)
            optimizer.step()
        provenance = {"checkpoint": "tiny-varied", "tokenizer": "fixture", "precision": "fp32"}
        with TemporaryDirectory() as directory:
            output = Path(directory)
            with patch("scripts.varied_retrieval.file_sha256", return_value="fixture"):
                self.assertTrue(generation(model, self.tokenizer, provenance, [row], output, Allocation()))
                saved = (output / "predictions.jsonl").read_bytes()
                self.assertTrue(generation(model, self.tokenizer, provenance, [row], output, Allocation()))
                self.assertEqual(saved, (output / "predictions.jsonl").read_bytes())
            self.assertTrue(list((output / "memory_traces/episodes").glob("*.json.gz")))
            self.assertTrue(list((output / "token_traces").glob("*.json")))

    def test_cloud_dependent_audit_waits_for_training(self):
        run = CloudRun("varied-eos-test", "a" * 64, "b" * 64, "varied-answer-eos", hours=3)
        events = []
        with patch.object(modal_training, "executions", FakeExecutions()), \
             patch.object(modal_training.modal, "current_function_call_id", return_value="test"), \
             patch.object(modal_training, "prepare_workspace"), \
             patch.object(modal_training, "stage_call", side_effect=lambda run, phase: events.append(("start", phase)) or phase), \
             patch.object(modal_training, "wait_for_stage", side_effect=lambda phase: events.append(("finish", phase))), \
             patch.object(modal_training, "completed_stage", return_value=True), \
             patch.object(modal_training, "artifacts"), \
             patch.object(modal_training, "atomic_json"):
            modal_training.run_experiment.local(asdict(run))
        expected = []
        for phase in EPOCH_PHASES:
            expected.extend([("start", phase), ("finish", phase)])
        self.assertEqual(events, expected)

    def test_epoch_checkpoints_share_one_recipe_and_scheduler(self):
        for arm in ("answer_only", "answer_eos"):
            config = load_config(f"training/configs/taal/varied_retrieval_{arm}.yaml")
            self.assertEqual(config.training.max_steps, 6144)
            self.assertEqual(config.scheduler.schedule_steps, 6144)
            self.assertTrue(set(EPOCH_STEPS).issubset(config.checkpoints.save_steps))

    def test_epoch_attempts_keep_wandb_identity_and_separate_timing_logs(self):
        run = CloudRun("varied-epoch-test", "a" * 64, "b" * 64, "varied-answer-only", hours=3)
        first = stage_environment(run, "epoch-1", 0)
        second = stage_environment(run, "epoch-2", 1)
        self.assertEqual(first["WANDB_RUN_ID"], second["WANDB_RUN_ID"])
        self.assertNotEqual(first["FWM_TRAINING_METRICS"], second["FWM_TRAINING_METRICS"])
        self.assertEqual(first["TAAL_TIMING_FIRST_BATCH"], "1")
        self.assertEqual(run.plan()["maximum_gpu_hours"], 18)
        with self.assertRaisesRegex(ValueError, "22 hours"):
            CloudRun("varied-over-budget", "a" * 64, "b" * 64, "varied-answer-only", hours=4)

    def test_gap_categories_have_one_denominator_and_trace_links(self):
        rows = json.loads(json.dumps(self.bundle["val"][:7]))
        hypotheses = [rows[0]["answer"], "", "", "no answer", rows[4]["answer"] + " extra", rows[5]["answer"][:2], "wrong"]
        predictions = {}
        for index, row in enumerate(rows):
            predictions[row["example_id"]] = {
                "hypothesis": hypotheses[index], "stop_reason": "length" if index == 2 else "eos",
                "generated_tokens": 1 if index == 1 else 3, "seconds": index + 1,
                "peak_allocated_bytes": 100 + index,
                "artifacts": [{"path": "trace.json", "kind": "token_trace"}],
            }
        summary = gap_summary(rows, predictions)
        self.assertEqual(summary["counts"], {
            "correct": 1, "immediate_eos": 1, "empty_output": 1, "false_abstention": 1,
            "correct_value_extra_text": 1, "answer_prefix_then_eos": 1, "wrong_value_or_other_text": 1,
        })
        self.assertEqual(sum(summary["counts"].values()), len(rows))
        self.assertEqual(summary["performance"]["generation_seconds_p95"], 7)
        self.assertEqual(summary["records"][0]["artifacts"][0]["path"], "trace.json")

    def test_next_epoch_refuses_to_train_before_previous_audit(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            with patch("scripts.varied_retrieval.check_inputs", return_value={"files": {"train": {"rows": 2048}}}), \
                 patch("scripts.varied_retrieval.run_segment") as train:
                with self.assertRaises(FileNotFoundError):
                    pipeline(output, "epoch-2", "answer_only", "fixture", 0, torch.device("cpu"))
            train.assert_not_called()

    def test_interrupted_epoch_audit_resumes_without_repeating_training(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "run"
            recipe_root = root / "recipes"
            recipe_root.mkdir()
            recipe = yaml.safe_load(Path("training/configs/taal/varied_retrieval_answer_only.yaml").read_text())
            recipe["checkpoints"]["output_dir"] = str(root / "checkpoints")
            (recipe_root / "varied_retrieval_answer_only.yaml").write_text(yaml.safe_dump(recipe))
            checkpoint = root / "checkpoints/run-train/step-2048"
            config = SimpleNamespace(execution_precision="fp32")
            model = Mock()
            model.to.return_value = model
            completed = False

            def audit(model, tokenizer, provenance, destination, allocation, trained):
                if not completed:
                    allocation.timed_out = True
                    return False
                for name in ("val", "seen64"):
                    folder = destination / name
                    folder.mkdir(parents=True, exist_ok=True)
                    (folder / "accuracy.json").write_text(json.dumps({"strata": {"all": {"exact_correct": 1}}}))
                (destination / "val_diagnostics").mkdir()
                (destination / "val_diagnostics/interventions.json").write_text("{}")
                (destination / "reads-on-vs-off.json").write_text("{}")
                for cohort in ("seen64", "val64"):
                    folder = destination / f"{cohort}-loss"
                    folder.mkdir()
                    (folder / "summary.json").write_text(json.dumps({"label_nll": 1, "eos_nll": 2, "combined_nll": 1.5}))
                return True

            with patch("scripts.varied_retrieval.RECIPE_ROOT", recipe_root), \
                 patch("scripts.varied_retrieval.check_inputs", return_value={"files": {"train": {"rows": 2048}}}), \
                 patch("scripts.varied_retrieval.run_segment", side_effect=lambda *args, **kwargs: checkpoint.mkdir(parents=True)) as train, \
                 patch("scripts.varied_retrieval.validate_checkpoint", return_value={"progress": {"step": 2048, "examples_seen": 2049, "skipped_updates": 1}}), \
                 patch("scripts.varied_retrieval.AutoTokenizer.from_pretrained"), \
                 patch("scripts.varied_retrieval.TaalQwen3Config.from_pretrained", return_value=config), \
                 patch("scripts.varied_retrieval.load_model", return_value=model), \
                 patch("scripts.varied_retrieval.checkpoint_fingerprint", return_value="weights"), \
                 patch("scripts.varied_retrieval.tokenizer_fingerprint", return_value="tokenizer"), \
                 patch("scripts.varied_retrieval.source_fingerprint", return_value="source"), \
                 patch("scripts.varied_retrieval.audit", side_effect=audit), \
                 patch("scripts.varied_retrieval.compare_epochs"), \
                 patch("scripts.retrieval_exposure_audit.Execution.current") as execution:
                execution.return_value.resume_later.side_effect = SystemExit(75)
                with self.assertRaises(SystemExit) as interrupted:
                    pipeline(output, "epoch-1", "answer_only", "fixture", 0, torch.device("cpu"))
                self.assertEqual(interrupted.exception.code, 75)
                self.assertFalse((output / "jobs/epoch-1/complete.json").exists())
                completed = True
                pipeline(output, "epoch-1", "answer_only", "fixture", 1, torch.device("cpu"))
                self.assertEqual(train.call_count, 1)
            receipt = json.loads((output / "jobs/epoch-1/training.json").read_text())
            self.assertEqual(receipt["progress"]["skipped_updates"], 1)
            self.assertGreater(receipt["actual_dataset_passes"], 1)
            self.assertTrue(json.loads((output / "jobs/epoch-1/complete.json").read_text())["save_traces"])

    def test_target_step_with_interrupted_probe_resumes_before_loading_epoch_snapshot(self):
        for retention in ("snapshots", "rolling"):
            with self.subTest(retention=retention), patch.dict(os.environ, {"FWM_CHECKPOINT_RETENTION": retention}), TemporaryDirectory() as directory:
                root = Path(directory)
                output = root / "run"
                recipe_root = root / "recipes"
                recipe_root.mkdir()
                recipe = yaml.safe_load(Path("training/configs/taal/varied_retrieval_answer_only.yaml").read_text())
                recipe["checkpoints"]["output_dir"] = str(root / "checkpoints")
                (recipe_root / "varied_retrieval_answer_only.yaml").write_text(yaml.safe_dump(recipe))
                checkpoint_root = root / "checkpoints/run-train"
                epoch_checkpoint = checkpoint_root / ("final" if retention == "rolling" else "step-2048")
                progress = {"step": 2048, "examples_seen": 2049, "skipped_updates": 1}
                events = []

                def segment(config, run_id, job_id, restart, max_allocations, stop_after_step):
                    self.assertEqual(stop_after_step, progress["step"])
                    final = checkpoint_root / "final/training_metadata.json"
                    if not final.exists():
                        final.parent.mkdir(parents=True)
                        final.write_text(json.dumps({"progress": progress, "reason": "signal"}))
                        events.append("probe_interrupted_at_target")
                        return True
                    self.assertEqual(json.loads(final.read_text())["progress"], progress)
                    # The trainer resumes its pending validation at the same update,
                    # then publishes the immutable snapshot without another update.
                    epoch_checkpoint.mkdir(exist_ok=True)
                    metadata = {"progress": progress, "reason": "epoch_boundary"}
                    (epoch_checkpoint / "training_metadata.json").write_text(json.dumps(metadata))
                    final.write_text(json.dumps(metadata))
                    events.append("probe_completed_at_target")
                    return False

                def validate(recipe, checkpoint, expected_step):
                    metadata = json.loads((checkpoint / "training_metadata.json").read_text())
                    self.assertEqual(metadata["progress"]["step"], expected_step)
                    return metadata

                with patch("scripts.varied_retrieval.RECIPE_ROOT", recipe_root), \
                     patch("scripts.varied_retrieval.check_inputs", return_value={"files": {"train": {"rows": 2048}}}), \
                     patch("scripts.varied_retrieval.run_segment", side_effect=segment) as train, \
                     patch("scripts.varied_retrieval.validate_checkpoint", side_effect=validate), \
                     patch("scripts.varied_retrieval.AutoTokenizer.from_pretrained", side_effect=RuntimeError("epoch audit may load now")) as load, \
                     patch("scripts.retrieval_exposure_audit.Execution.current") as execution:
                    execution.return_value.resume_later.side_effect = SystemExit(75)
                    with self.assertRaises(SystemExit) as interrupted:
                        pipeline(output, "epoch-1", "answer_only", "fixture", 0, torch.device("cpu"))
                    self.assertEqual(interrupted.exception.code, 75)
                    self.assertFalse(epoch_checkpoint_ready(epoch_checkpoint, 2048, retention))
                    load.assert_not_called()
                    self.assertFalse((output / "jobs/epoch-1/complete.json").exists())

                    with self.assertRaisesRegex(RuntimeError, "epoch audit may load now"):
                        pipeline(output, "epoch-1", "answer_only", "fixture", 1, torch.device("cpu"))
                    self.assertEqual(train.call_count, 2)
                    self.assertEqual(events, ["probe_interrupted_at_target", "probe_completed_at_target"])
                    self.assertEqual(load.call_count, 1)

                    # Once the snapshot exists, further audit allocations skip training.
                    with self.assertRaisesRegex(RuntimeError, "epoch audit may load now"):
                        pipeline(output, "epoch-1", "answer_only", "fixture", 2, torch.device("cpu"))
                    self.assertEqual(train.call_count, 2)
                    self.assertEqual(load.call_count, 2)
                    execution.return_value.resume_later.assert_called_once()
                receipt = json.loads((output / "jobs/epoch-1/training.json").read_text())
                self.assertEqual(receipt["progress"], progress)
                self.assertGreater(receipt["actual_dataset_passes"], 1)


    def test_rolling_epoch_best_uses_full_validation_and_keeps_earliest_tie(self):
        from test_retrieval_segments import save_checkpoint
        with TemporaryDirectory() as directory:
            source = Path(directory) / "final"
            save_checkpoint(source, 2048, "epoch_boundary")
            first = {"phase": "epoch-1", "validation": {"total": 512, "exact_correct": 12, "exact_accuracy": 12 / 512}}
            retain_best_epoch(source, first)
            best = Path(directory) / "best/training_metadata.json"
            initial = best.read_bytes()
            self.assertEqual(json.loads(initial)["selection_scope"], "full_epoch_validation")
            save_checkpoint(source, 4096, "epoch_boundary")
            retain_best_epoch(source, first | {"phase": "epoch-2"})
            self.assertEqual(best.read_bytes(), initial)
            better = {"phase": "epoch-2", "validation": {"total": 512, "exact_correct": 20, "exact_accuracy": 20 / 512}}
            retain_best_epoch(source, better)
            self.assertEqual(json.loads(best.read_text())["progress"]["step"], 4096)
            self.assertEqual({p.name for p in Path(directory).iterdir()}, {"best", "final"})
            with self.assertRaisesRegex(ValueError, "population"):
                retain_best_epoch(source, {"phase": "epoch-3", "validation": {"total": 8, "exact_correct": 8}})

    def test_epoch_comparison_uses_full_validation_and_keeps_test_locked(self):
        rows = self.bundle["val"][:2]
        with TemporaryDirectory() as directory:
            output = Path(directory)
            for index, phase in enumerate(EPOCH_PHASES):
                job = output / "jobs" / phase
                job.mkdir(parents=True)
                (job / "summary.json").write_text(json.dumps({"phase": phase, "validation": {"exact_correct": min(index + 1, 2)}}))
                folder = output / "audits" / phase / "val"
                folder.mkdir(parents=True)
                predictions = []
                for question, row in enumerate(rows):
                    predictions.append({"example_id": row["example_id"], "hypothesis": row["answer"] if question <= index else "wrong"})
                (folder / "predictions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in predictions))
            with patch("scripts.varied_retrieval.load_rows", return_value=rows) as load:
                compare_epochs(output)
            self.assertEqual(load.call_count, 1)
            self.assertEqual(load.call_args.args[0].name, "val.jsonl")
            result = json.loads((output / "epoch-comparison.json").read_text())
            self.assertEqual(result["best_validation_epoch"], "epoch-2")
            self.assertEqual(result["paired_epoch_changes"][0]["gains"], 1)
            self.assertFalse(result["test_evaluated"])


if __name__ == "__main__":
    unittest.main()
