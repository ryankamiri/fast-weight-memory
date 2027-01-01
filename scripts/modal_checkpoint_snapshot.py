"""Make an immutable, checksum-verified full-state checkpoint copy on CPU."""

import copy
import json
from pathlib import Path
import time

import modal
import torch

from evaluation.storage import file_sha256
from scripts.cloud_layout import ARTIFACT_VOLUME
from scripts.cloud_training import source_fingerprint
from scripts.modal_training import ROOT, artifacts, image
from training.checkpoint_storage import checkpoint_metadata, copy_checkpoint


app = modal.App("taal-checkpoint-snapshot-cpu", include_source=False)


@app.function(image=image, cpu=1, memory=4096, volumes={"/artifacts": artifacts},
              timeout=300, retries=0, single_use_containers=True)
def snapshot(source_sha256, run_name, step, expected_weights_sha256, source_kind="final"):
    started = time.time()
    if source_fingerprint(ROOT) != source_sha256:
        raise ValueError("Uploaded source differs from snapshot receipt")
    if Path(run_name).name != run_name or not run_name.startswith(("varied-", "rms-tiny-", "ruler-native-", "ruler-eight-value-", "presentation-word-recovery-", "presentation-word-curriculum-", "presentation-word-prefix-", "staged-pressure-", "hillclimb-")) or step <= 0:
        raise ValueError("Expected an allowed named retrieval checkpoint and positive step")
    if source_kind not in ("best", "final"):
        raise ValueError("Snapshot a completed best or final checkpoint")
    artifacts.reload()
    directory = Path("/artifacts/checkpoints") / run_name
    source = directory / source_kind
    destination = directory / f"step-{step}-immutable"
    metadata, state, created = snapshot_checkpoint(source, destination, step, expected_weights_sha256)
    copied = metadata
    return {"source_sha256": source_sha256, "run_name": run_name, "step": step,
            "source": str(source.relative_to('/artifacts')),
            "checkpoint": str(destination.relative_to('/artifacts')),
            "model_sha256": expected_weights_sha256,
            "metadata_sha256": file_sha256(destination / "training_metadata.json"),
            "trainer_state_sha256": copied["files"]["trainer_state.pt"],
            "progress": copied["progress"], "data_state": state["data"],
            "training_config": copied["training_config"],
            "created": created, "verified": True, "wall_seconds": time.time() - started}


def snapshot_checkpoint(source, destination, step, expected_weights_sha256, sync_directory='/artifacts', modal_volume=ARTIFACT_VOLUME):
    """Validate and preserve a full training snapshot without rewriting its recipe."""
    metadata = checkpoint_metadata(source)
    if metadata["progress"]["step"] != step or metadata["files"]["model.safetensors"] != expected_weights_sha256:
        raise ValueError("Source step or model checksum differs from requested parent")
    state = torch.load(source / "trainer_state.pt", map_location="cpu", weights_only=False)
    recipe = copy.deepcopy(metadata["training_config"])
    recipe.pop("wandb")
    recipe["checkpoints"].pop("output_dir")
    recipe["training"].pop("max_steps")
    if state["schema"] != "training-resume/v1" or state["recipe"] != recipe:
        raise ValueError("Trainer recipe differs from checkpoint metadata")
    if state["progress"] != metadata["progress"]:
        raise ValueError("Trainer progress differs from checkpoint metadata")
    for field in ("optimizer", "scheduler", "rng", "data", "loader_rng", "trainable_parameters"):
        if field not in state:
            raise ValueError(f"Missing full-state field: {field}")
    if destination.exists():
        if checkpoint_metadata(destination) != metadata:
            raise ValueError("Immutable target already contains a different snapshot")
        created = False
    else:
        copy_checkpoint(source, destination, sync_directory=sync_directory, modal_volume=modal_volume)
        created = True
    copied = checkpoint_metadata(destination)
    if copied != metadata or file_sha256(destination / "training_metadata.json") != file_sha256(source / "training_metadata.json"):
        raise ValueError("Immutable copy differs from source")
    return copied, state, created


@app.local_entrypoint()
def main(run_name: str, step: int, expected_weights_sha256: str, output: str):
    receipt = snapshot.remote(source_fingerprint(ROOT), run_name, step, expected_weights_sha256)
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt, indent=2))
