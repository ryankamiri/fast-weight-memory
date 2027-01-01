"""Bounded CPU-only, cross-container checkpoint durability check on isolated scratch data."""

from dataclasses import asdict
import json
from pathlib import Path
import socket
from types import SimpleNamespace
import time
import uuid

import modal
from jaxtyping import UInt8
import torch
from torch.utils.data import DataLoader

from data.dataloader import CausalLMCollator
from data.retrieval import RetrievalDataset
from scripts.cloud_layout import ARTIFACT_VOLUME
from scripts.cloud_training import source_fingerprint
from scripts.modal_training import ROOT, artifacts, image
from training.checkpoint_storage import checkpoint_metadata, resume_checkpoint
from training.checkpoints import ModelCheckpoints
from training.config import load_config
from training.engine import Progress, build_scheduler, train
from training.resume import TrainingState


app = modal.App("taal-checkpoint-durability-cpu-smoke", include_source=False)


class TinyMemoryModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.5))

    def forward(self, input_ids, labels, state=None, use_cache=False):
        return SimpleNamespace(loss=(self.weight * torch.rand(()) - input_ids.float().mean()).square())

    def save_pretrained(self, path, safe_serialization=True):
        torch.save(self.state_dict(), path / "weights.pt")


def tiny_training(config):
    model = TinyMemoryModel()
    rows = [{"input_ids": [i + 1, 2, 3], "labels": [-100, 2, 3]} for i in range(5)]
    dataset = RetrievalDataset(rows, 19, True, {"fixture": "durability-cpu"})
    loader = DataLoader(dataset, batch_size=1, collate_fn=CausalLMCollator(),
                        generator=torch.Generator().manual_seed(19))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.optimizer.lr)
    return model, loader, optimizer, build_scheduler(optimizer, config)


@app.function(image=image, cpu=1, memory=2048, volumes={"/artifacts": artifacts},
              timeout=300, retries=0, single_use_containers=True)
def checkpoint_smoke(source_sha256, namespace, phase):
    started = time.time()
    if source_fingerprint(ROOT) != source_sha256:
        raise ValueError("Uploaded source differs from smoke receipt")
    if not namespace.startswith("durability-smoke-") or Path(namespace).name != namespace:
        raise ValueError("Use an isolated scratch namespace")
    artifacts.reload()
    config = load_config("training/configs/taal/retrieval_acquisition.yaml")
    config.checkpoints.output_dir = f"/artifacts/checkpoint-smoke/{namespace}"
    config.checkpoints.save_steps = []
    config.training.max_steps = 4
    config.training.gradient_accumulation_steps = 2
    config.training.eval_every_steps = 100
    config.training.eval_at_end = False
    torch.manual_seed(88)
    model, loader, optimizer, scheduler = tiny_training(config)
    state = TrainingState(optimizer, scheduler, loader)
    checkpoints = ModelCheckpoints(config, "tiny", state, retention="rolling",
                                   sync_directory="/artifacts", modal_volume=ARTIFACT_VOLUME)
    progress = Progress()
    if phase == "write":
        checkpoints.save(model, progress, "current", reason="CPU smoke initial state")
        train(model, loader, [], optimizer, scheduler, config, torch.device("cpu"),
              lambda _: None, lambda: progress.step >= 2, progress=progress, training_state=state)
        checkpoints.save(model, progress, "current", reason="CPU smoke committed state")
        result = {"step": progress.step, "explicit_commit_completed": True}
    elif phase in ("read_and_interrupt", "recover"):
        source = resume_checkpoint(checkpoints.directory)
        if checkpoint_metadata(source)["progress"]["step"] != 2:
            raise AssertionError("Second container did not find durable step2")
        model.load_state_dict(torch.load(source / "weights.pt", weights_only=True))
        state.restore(source, config, model, progress, checkpoints)
        if phase == "read_and_interrupt":
            # Persist a process-loss state halfway through directory replacement:
            # the old full snapshot exists; the new target is incomplete.
            source.rename(source.parent / ".current-previous")
            source.mkdir()
            (source / "training_metadata.json").write_text("{truncated")
            artifacts.commit()
            result = {"step": progress.step, "independent_read_passed": True,
                      "interrupted_replacement_persisted": True}
        else:
            train(model, loader, [], optimizer, scheduler, config, torch.device("cpu"),
                  lambda _: None, lambda: False, progress=progress, training_state=state)
            resumed_rng: UInt8[torch.Tensor, "N_rng"] = torch.get_rng_state()
            torch.manual_seed(88)
            reference, full_loader, full_optimizer, full_scheduler = tiny_training(config)
            expected = train(reference, full_loader, [], full_optimizer, full_scheduler,
                             config, torch.device("cpu"), lambda _: None, lambda: False)
            torch.testing.assert_close(model.weight, reference.weight, atol=0, rtol=0)
            torch.testing.assert_close(resumed_rng, torch.get_rng_state(), atol=0, rtol=0)
            if asdict(progress) != asdict(expected) or loader.dataset.state_dict() != full_loader.dataset.state_dict():
                raise AssertionError("Resumed progress or data cursor differs")
            if scheduler.state_dict() != full_scheduler.state_dict():
                raise AssertionError("Resumed scheduler differs")
            for key, value in full_optimizer.state_dict()["state"][0].items():
                torch.testing.assert_close(optimizer.state_dict()["state"][0][key], value, atol=0, rtol=0)
            checkpoints.save(model, progress, "final", reason="CPU smoke recovered exact state")
            result = {"step": progress.step, "interrupted_replacement_recovered": True,
                      "exact_model_optimizer_scheduler_rng_data_parity": True}
    else:
        raise ValueError("Unknown smoke phase")
    return {"phase": phase, "container_hostname": socket.gethostname(),
            "source_sha256": source_sha256, "namespace": namespace,
            "wall_seconds": time.time() - started, **result}


@app.local_entrypoint()
def main(output: str):
    namespace = "durability-smoke-" + uuid.uuid4().hex[:12]
    source = source_fingerprint(ROOT)
    receipt = {"source_sha256": source, "namespace": namespace, "gpu": None,
               "cpu": 1, "memory_mib": 2048, "timeout_seconds": 300, "retries": 0, "phases": []}
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    for phase in ("write", "read_and_interrupt", "recover"):
        receipt["phases"].append(checkpoint_smoke.remote(source, namespace, phase))
        destination.write_text(json.dumps(receipt, indent=2))
    receipt["passed"] = True
    destination.write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt, indent=2))
