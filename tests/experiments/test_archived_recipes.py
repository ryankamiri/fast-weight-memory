"""Historical recipe matrices and site-specific launcher contracts."""

import unittest
from itertools import pairwise
from pathlib import Path

from training.config import (
    BridgeMemoryDataConfig,
    BridgeMemoryLossConfig,
    CausalLMDataConfig,
    CausalLMLossConfig,
    TaalModelConfig,
    TaalValidationConfig,
    load_config,
)


@unittest.skipUnless(
    (Path(__file__).resolve().parents[2] / "training/configs/taal").is_dir(),
    "Archived training configs unavailable",
)
class ArchivedRecipes(unittest.TestCase):
    def test_historical_launchers(self):
        from tests.test_taal_launchers import LauncherTests

        directory = Path(__file__).resolve().parents[2] / "training/sbatch/taal"
        training = directory / "fs_qwen_workshop_short.sbatch"
        harness = LauncherTests()
        for arg, expected in (
            ("narrow", "--config training/configs/taal/workshop_narrow.yaml"),
            ("diverse", "--arm diverse"),
        ):
            result = harness.run_launcher(training, arg)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(expected, result.stdout)
            self.assertIn("commit=new-runtime-commit", result.stdout)
        for args in ((), ("typo",)):
            result = harness.run_launcher(training, *args)
            self.assertEqual(result.returncode, 2)
            self.assertNotIn("PYTHON", result.stdout)
        capacity = (directory / "fs_qwen_capacity_short.sbatch").read_text()
        for required in (
            "#SBATCH --partition=gpu-short",
            "#SBATCH --gres=gpu:h200:1",
            "#SBATCH --time=02:00:00",
            "evaluation.legacy.explorer_preflight",
            "git rev-parse HEAD",
            "http_proxy",
        ):
            self.assertIn(required, capacity)

    def test_conflict_ablations_change_one_setting_each(self):
        folder = Path(__file__).resolve().parents[2] / "training/configs/taal"
        baseline = load_config(folder / "qwen3_0_6b_conflict_control.yaml")
        low_forget = load_config(folder / "qwen3_0_6b_conflict_low_forget.yaml")
        gate_start = load_config(folder / "qwen3_0_6b_conflict_gate_start.yaml")

        expected_forget = load_config(folder / "qwen3_0_6b_conflict_control.yaml")
        expected_forget.model.memory_initial_forget = 0.0001
        expected_forget.wandb.name = low_forget.wandb.name
        self.assertEqual(low_forget, expected_forget)

        expected_gate = load_config(folder / "qwen3_0_6b_conflict_control.yaml")
        expected_gate.training.initial_taal_gate = 0.05
        expected_gate.wandb.name = gate_start.wandb.name
        self.assertEqual(gate_start, expected_gate)
        self.assertEqual(baseline.model.memory_chunk_size, 1)

    def test_taal_short_chunk_experiments_change_only_cadence_and_run_name(self):
        root = Path(__file__).resolve().parents[2]
        folder = root / "training/configs/taal"
        original = load_config(folder / "qwen3_0_6b_delayed_recall_overfit_chunk1.yaml")
        self.assertEqual(original.model.memory_chunk_size, 1)
        for C in (4, 8):
            with self.subTest(C=C):
                filename = f"qwen3_0_6b_delayed_recall_overfit_chunk{C}.yaml"
                experiment = load_config(folder / filename)
                expected = load_config(
                    folder / "qwen3_0_6b_delayed_recall_overfit_chunk1.yaml"
                )
                expected.model.memory_chunk_size = C
                expected.wandb.name = (
                    expected.wandb.name.removesuffix("-chunk1") + f"-chunk{C}"
                )
                self.assertEqual(experiment, expected)
                launcher = (
                    root
                    / "training/sbatch/taal"
                    / f"fs_qwen_delayed_recall_chunk{C}_short.sbatch"
                ).read_text()
                for setting in (
                    "#SBATCH --partition=gpu-short",
                    "#SBATCH --gres=gpu:h200:1",
                    "#SBATCH --time=02:00:00",
                    "#SBATCH --signal=B:TERM@900",
                    "python -m evaluation.legacy.explorer_preflight",
                    "exec python -m training.train",
                    "export TAAL_TIMING_FIRST_BATCH=1",
                    "export TAAL_KERNEL_SAMPLE=1",
                    f'export CHECKPOINT_RUN_ID="taal-pilot1a-chunk{C}-${{SLURM_JOB_ID}}"',
                ):
                    self.assertIn(setting, launcher)
                self.assertEqual(
                    launcher.count(f"--config training/configs/taal/{filename}"), 2
                )

    def test_pending_h200_runtime_recipe_selects_chunk8(self):
        folder = Path(__file__).resolve().parents[2] / "training/configs/taal"
        runtime = load_config(folder / "qwen3_0_6b_delayed_recall_overfit.yaml")
        explicit = load_config(folder / "qwen3_0_6b_delayed_recall_overfit_chunk8.yaml")
        self.assertEqual(runtime, explicit)
        self.assertEqual(runtime.model.memory_chunk_size, 8)

    def test_2k_chunk_changes_only_chunk_size_and_run_name(self):
        folder = Path(__file__).resolve().parents[2] / "training/configs/ttcd"
        original = load_config(folder / "qwen3_0_6b_cpt_fw_swa_4k_2k_1k.yaml")
        larger_chunk = load_config(folder / "qwen3_0_6b_cpt_fw_swa_4k_2k_2k.yaml")
        self.assertEqual(larger_chunk.model.chunk_size, 2048)
        self.assertEqual(larger_chunk.data.batch_size, 1)
        original.model.chunk_size = 2048
        original.wandb.name = "qwen3-0.6b-cpt-fw-swa-4k-2k-2k-64k"
        self.assertEqual(larger_chunk, original)

    def test_native_4k_swa_matches_fw_training_recipe(self):
        folder = Path(__file__).resolve().parents[2] / "training/configs/ttcd"
        swa = load_config(folder / "qwen3_0_6b_cpt_swa_4k.yaml")
        fw = load_config(folder / "qwen3_0_6b_cpt_fw_swa_4k_2k_1k.yaml")
        self.assertEqual(swa.model.teacher_window_size, 4096)
        self.assertEqual(swa.model.fast_weight_layers, [])
        self.assertEqual(swa.data.batch_size, 1)
        self.assertEqual(swa.validation.fast_weight_read_scales, [1.0])
        fw.model.fast_weight_layers = []
        fw.validation.fast_weight_read_scales = [1.0]
        fw.wandb.name = "qwen3-0.6b-cpt-swa-4k-64k"
        self.assertEqual(swa, fw)

    def test_2k_chunk_batch_two_variant(self):
        folder = Path(__file__).resolve().parents[2] / "training/configs/ttcd"
        original = load_config(folder / "qwen3_0_6b_cpt_fw_swa_4k_2k_2k.yaml")
        batch_two = load_config(folder / "qwen3_0_6b_cpt_fw_swa_4k_2k_2k_bs2.yaml")
        self.assertEqual(batch_two.data.batch_size, 2)
        original.data.batch_size = 2
        original.wandb.name += "-bs2"
        self.assertEqual(batch_two, original)

    def test_window_decomposition_configs_change_only_named_windows(self):
        folder = Path(__file__).resolve().parents[2] / "training/configs/ttcd"
        teacher_8k = load_config(folder / "qwen3_0_6b_cpt_fw_swa_8k_2k_2k.yaml")
        expected_teacher_8k = load_config(
            folder / "qwen3_0_6b_cpt_fw_swa_4k_2k_2k.yaml"
        )
        expected_teacher_8k.model.teacher_window_size = 8192
        expected_teacher_8k.wandb.name = "qwen3-0.6b-cpt-fw-swa-8k-2k-2k-64k"
        self.assertEqual(teacher_8k, expected_teacher_8k)

        student_4k = load_config(folder / "qwen3_0_6b_cpt_fw_swa_8k_4k_2k.yaml")
        expected_student_4k = load_config(
            folder / "qwen3_0_6b_cpt_fw_swa_4k_2k_2k.yaml"
        )
        expected_student_4k.model.teacher_window_size = 8192
        expected_student_4k.model.student_window_size = 4096
        expected_student_4k.wandb.name = "qwen3-0.6b-cpt-fw-swa-8k-4k-2k-64k"
        self.assertEqual(student_4k, expected_student_4k)

    def test_small_window_configs_change_one_variable_per_transition(self):
        folder = Path(__file__).resolve().parents[2] / "training/configs/ttcd"
        recipes = [
            ("qwen3_0_6b_cpt_fw_swa_4k_2k_1k.yaml", 4096, 2048, 1024),
            ("qwen3_0_6b_cpt_fw_swa_4k_1k_1k.yaml", 4096, 1024, 1024),
            ("qwen3_0_6b_cpt_fw_swa_2k_1k_1k.yaml", 2048, 1024, 1024),
            ("qwen3_0_6b_cpt_fw_swa_2k_1k_512.yaml", 2048, 1024, 512),
        ]
        configs = [load_config(folder / filename) for filename, *_ in recipes]

        for config, (_, teacher, student, chunk) in zip(configs, recipes, strict=True):
            self.assertEqual(
                (
                    config.model.teacher_window_size,
                    config.model.student_window_size,
                    config.model.chunk_size,
                ),
                (teacher, student, chunk),
            )
            self.assertEqual(config.data.batch_size, 1)
            self.assertEqual(config.training.gradient_accumulation_steps, 16)

        for previous, current in pairwise(configs):
            previous_values = previous.to_dict()
            current_values = current.to_dict()
            previous_values["wandb"]["name"] = current_values["wandb"]["name"]
            changed_model_fields = {
                key
                for key in previous_values["model"]
                if previous_values["model"][key] != current_values["model"][key]
            }
            self.assertEqual(len(changed_model_fields), 1)
            for key in changed_model_fields:
                previous_values["model"][key] = current_values["model"][key]
            self.assertEqual(previous_values, current_values)

    def test_confirmation_experiment_configs(self):
        folder = Path(__file__).resolve().parents[2] / "training/configs/ttcd"
        bounded = load_config(folder / "qwen3_0_6b_cpt_fw_swa_4k_2k_1k.yaml")
        full_teacher = load_config(folder / "qwen3_0_6b_cpt_fw_full_65k_2k_1k.yaml")

        expected = bounded.to_dict()
        expected["model"]["teacher_window_size"] = 65536
        expected["wandb"]["name"] = "qwen3-0.6b-cpt-fw-full-65k-2k-1k"
        self.assertEqual(full_teacher.to_dict(), expected)

        overfit = load_config(folder / "qwen3_0_6b_bridge_overfit.yaml")
        self.assertEqual(overfit.data.record_format, "bridge_memory")
        self.assertIsInstance(overfit.data, BridgeMemoryDataConfig)
        self.assertIsInstance(overfit.loss, BridgeMemoryLossConfig)
        self.assertTrue(overfit.data.allow_train_val_overlap)
        self.assertEqual(overfit.loss, BridgeMemoryLossConfig(0.0, 1.0))
        self.assertEqual(overfit.training.trainable_parameters, "ttcd_only")
        self.assertEqual(overfit.checkpoints.selection_mode, "max")

        curriculum = load_config(folder / "qwen3_0_6b_bridge_curriculum.yaml")
        self.assertEqual(curriculum.loss, BridgeMemoryLossConfig(1.0, 1.0))
        self.assertEqual(
            (curriculum.data.train.start, curriculum.data.train.end), (0, 96)
        )
        self.assertEqual(
            (curriculum.data.val.start, curriculum.data.val.end), (96, 128)
        )
        self.assertFalse(curriculum.data.allow_train_val_overlap)
        self.assertEqual(curriculum.training.trainable_parameters, "all")

        self.assertIsInstance(full_teacher.data, CausalLMDataConfig)
        self.assertIsInstance(full_teacher.loss, CausalLMLossConfig)

    def test_taal_delayed_recall_overfit_config(self):
        path = (
            Path(__file__).resolve().parents[2]
            / "training/configs/taal/qwen3_0_6b_delayed_recall_overfit_chunk1.yaml"
        )
        config = load_config(path)

        self.assertIsInstance(config.model, TaalModelConfig)
        self.assertIsInstance(config.validation, TaalValidationConfig)
        self.assertEqual(config.model.architecture, "taal")
        self.assertEqual(
            config.model.revision, "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
        )
        self.assertEqual(config.model.working_memory_size, 2048)
        self.assertEqual(config.model.memory_dim, 128)
        self.assertEqual(config.model.memory_depth, 2)
        self.assertEqual(config.model.memory_chunk_size, 1)
        self.assertEqual(config.data.train.conditions, ["no_bridge"])
        self.assertEqual((config.data.train.start, config.data.train.end), (0, 64))
        self.assertEqual((config.data.val.start, config.data.val.end), (0, 32))
        self.assertEqual(config.data.batch_size, 1)
        self.assertEqual(config.loss, BridgeMemoryLossConfig(0.0, 1.0))
        self.assertEqual(config.training.gradient_accumulation_steps, 8)
        self.assertEqual(config.training.max_steps, 500)
        self.assertEqual(config.scheduler.schedule_steps, 500)
        self.assertEqual(config.scheduler.warmup_steps, 20)
        self.assertEqual(config.training.eval_every_steps, 25)
        self.assertEqual(config.training.trainable_parameters, "taal_only")
        self.assertEqual(config.validation.memory_read_scales, [1.0, 0.5, 0.0])

    def test_diagnostic_launchers_request_short_h200_and_preflight(self):
        root = Path(__file__).resolve().parents[2]
        for domain in ("training", "evaluation/legacy"):
            launcher = (
                root / domain / "sbatch/taal/fs_qwen_delayed_recall_timing_short.sbatch"
            ).read_text()
            self.assertIn("#SBATCH --partition=gpu-short", launcher)
            self.assertIn("#SBATCH --gres=gpu:h200:1", launcher)
            self.assertIn("#SBATCH --time=02:00:00", launcher)
            self.assertIn("python -m evaluation.legacy.explorer_preflight", launcher)
            self.assertIn("export TAAL_TIMING_FIRST_BATCH=1", launcher)
            self.assertIn("export TAAL_KERNEL_SAMPLE=1", launcher)
            for name in (
                "HF_HOME",
                "TRANSFORMERS_CACHE",
                "HF_DATASETS_CACHE",
                "http_proxy",
                "https_proxy",
            ):
                self.assertIn(f"export {name}=", launcher)

    def test_cadence_launchers_keep_full_budget_and_explicit_config(self):
        root = Path(__file__).resolve().parents[2]
        for domain, filename in (
            ("training", "fs_qwen_delayed_recall_overfit.sbatch"),
            ("evaluation/legacy", "fs_qwen_delayed_recall_scores.sbatch"),
        ):
            launcher = (root / domain / "sbatch/taal" / filename).read_text()
            for setting in (
                "#SBATCH --partition=gpu",
                "#SBATCH --gres=gpu:h200:1",
                "#SBATCH --time=08:00:00",
                "python -m evaluation.legacy.explorer_preflight",
            ):
                self.assertIn(setting, launcher)
            for name in (
                "HF_HOME",
                "TRANSFORMERS_CACHE",
                "HF_DATASETS_CACHE",
                "http_proxy",
                "https_proxy",
            ):
                self.assertIn(f"export {name}=", launcher)
        training = (
            root / "training/sbatch/taal/fs_qwen_delayed_recall_overfit.sbatch"
        ).read_text()
        self.assertIn(
            'TRAIN_CONFIG="${1:-training/configs/taal/qwen3_0_6b_delayed_recall_overfit.yaml}"',
            training,
        )
        self.assertEqual(training.count('--config "${TRAIN_CONFIG}"'), 2)
        timing = (
            root / "training/sbatch/taal/fs_qwen_delayed_recall_timing_short.sbatch"
        ).read_text()
        self.assertEqual(
            timing.count(
                "--config training/configs/taal/qwen3_0_6b_delayed_recall_overfit_chunk1.yaml"
            ),
            2,
        )
