"""Create Modal storage and upload verified data without starting compute."""

import argparse
import hashlib
import io
import json
import netrc
from pathlib import Path

import modal

from evaluation.storage import atomic_json, file_sha256
from scripts.cloud_layout import ARTIFACT_VOLUME, CACHE_VOLUME
from scripts.cloud_training import DATASET_VOLUME, EXECUTION_DICT, WANDB_SECRET
from scripts.single_fact_preflight import check_inputs
from scripts.varied_retrieval_preflight import check_inputs as check_varied_inputs


def setup(root=Path("data/single_fact"), create_wandb_secret=False):
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("generator_version") == "varied-single-fact-v1":
        check_varied_inputs(root)
        dataset_kind = "varied-retrieval"
    else:
        check_inputs(root)
        dataset_kind = "single-fact"
    for name in (DATASET_VOLUME, ARTIFACT_VOLUME, CACHE_VOLUME):
        modal.Volume.objects.create(name, version=2, allow_existing=True)
    modal.Dict.from_name(EXECUTION_DICT, create_if_missing=True).hydrate()
    if create_wandb_secret:
        existing = {secret.name for secret in modal.Secret.objects.list()}
        if WANDB_SECRET not in existing:
            credentials = netrc.netrc().authenticators("api.wandb.ai")
            if credentials is None or not credentials[2]:
                raise ValueError("Sign into W&B locally before creating the Modal training secret")
            modal.Secret.objects.create(WANDB_SECRET, {"WANDB_API_KEY": credentials[2]})
        print(f"W&B secret available: {WANDB_SECRET}")

    volume = modal.Volume.from_name(DATASET_VOLUME)
    digest = file_sha256(root / "manifest.json")
    destination = f"/{dataset_kind}/{digest}"
    files = [path for path in sorted(root.rglob("*")) if path.is_file() and path.suffix in (".json", ".jsonl")]
    for path in files:
        remote = f"{destination}/{path.relative_to(root)}"
        try:
            saved = hashlib.sha256()
            for chunk in volume.read_file(remote):
                saved.update(chunk)
        except FileNotFoundError:
            with volume.batch_upload() as upload:
                upload.put_file(path, remote)
        else:
            if saved.hexdigest() != file_sha256(path):
                raise ValueError(f"Immutable dataset differs on Modal: {remote}")
    fingerprints = {}
    for path in files:
        remote = f"{destination}/{path.relative_to(root)}"
        saved = hashlib.sha256()
        for chunk in volume.read_file(remote):
            saved.update(chunk)
        if saved.hexdigest() != file_sha256(path):
            raise ValueError(f"Upload verification failed: {remote}")
        fingerprints[str(path.relative_to(root))] = saved.hexdigest()
    receipt = {"dataset_sha256": digest, "files": fingerprints, "verified": True}
    with volume.batch_upload(force=True) as upload:
        upload.put_file(io.BytesIO(json.dumps(receipt).encode()), f"{destination}/upload.json")
    atomic_json(Path("output/modal-setup") / dataset_kind / "receipt.json", receipt)
    print(f"Verified {len(files)} files at {DATASET_VOLUME}:{destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wandb", action="store_true", help="Create the named W&B secret from the local login")
    parser.add_argument("--root", type=Path, default=Path("data/single_fact"))
    args = parser.parse_args()
    setup(args.root, args.wandb)
