"""Actual CPU stage2 restoration,256updates and160 traced generations."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from evaluation.storage import atomic_json, file_sha256
import scripts.modal_word_stage2_resume as worker
from scripts.modal_word_stage2 import COHORTS
from scripts.modal_acquisition32 import fork_acquisition_state
from test_acquisition32 import fixture
from tests.experiments.continuation import check_cohorts, run_stage
from test_word_stage2_runner import dataset_fixture


class Stage2ResumeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_actual_worker_preserves_cursor_adam_and_exports_five_cohorts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            parent, data, _, tokenizer = fixture(root)
            source = root / "stage2"
            dataset_fixture(tokenizer, json.loads((data / "manifest.json").read_text()), source)
            branch = root / "step1152"
            fork_acquisition_state(parent, branch, source, root / "branch.yaml", preserve_order=True)
            parent = branch
            state = torch.load(parent / "trainer_state.pt", weights_only=False)
            state["progress"].update(step=1152, epoch=7)
            state["data"].update(epoch=7, cursor=12)
            state["recipe"]["model"]["working_memory_size"] = 128
            torch.save(state, parent / "trainer_state.pt")
            metadata = json.loads((parent / "training_metadata.json").read_text())
            metadata["progress"] = state["progress"]
            metadata["training_config"]["model"]["working_memory_size"] = 128
            model_config = json.loads((parent / "config.json").read_text())
            model_config["working_memory_size"] = 128
            atomic_json(parent / "config.json", model_config)
            metadata["files"]["config.json"] = file_sha256(parent / "config.json")
            metadata["files"]["trainer_state.pt"] = file_sha256(parent / "trainer_state.pt")
            atomic_json(parent / "training_metadata.json", metadata)
            request = {
                "name": "cpu-word-stage2-resume",
                "dataset_sha256": "a" * 64,
                "source_sha256": "b" * 64,
                "suite": "varied-answer-eos",
                "hours": 1.5,
                "attempts": 1,
            }
            result = run_stage(
                self, worker, root, parent, source, tokenizer, request, 1408, 128, resume=True
            )
            self.assertEqual(set(result["audit"]["cohorts"]), set(COHORTS))
            audit = root / "output" / request["name"] / "audit-step1408"
            check_cohorts(audit, dict.fromkeys(COHORTS, 32))
