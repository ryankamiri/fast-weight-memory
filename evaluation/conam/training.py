"""Audit appendix configuration and training stages using the two selected checkpoint chains."""

import hashlib
import json
from pathlib import Path

from evaluation.conam.archive import HERE, Archive
from evaluation.conam.metrics import require

# Boundaries are names of actual runs, not target step counts. Study 189 is cumulative.
STAGES = {
    "RULER-F-17408": (
        ("Initial associations", "189_continue/wide-V-360-to-576-s17201"),
        (
            "Vocabulary and paired values",
            "194_partners/fresh-2048-to1024",
            "195_objective/paired-decoder-5way",
        ),
        (
            "Addressing, order and length",
            "196_identity/identity-address",
            "197_curriculum/curriculum-mixed",
            "199_scale/broader-fixed",
            "201_invariance/order-reversal",
            "206_joint/wide-joint-binary",
        ),
        ("Seven-digit values", "209_ruler/f-qwen-qv-a"),
        ("Compounds", "211_words/b-single-f", "211_words/e-mastery", "212_replay/e-replay-2-to-4"),
        ("Endpoint and paired queries", "213_specialists/words-endpoint", "214_binding/binding-paired"),
        (
            "Diversity and backgrounds",
            "216_diversity/b-broad",
            "217_nouns/new-noun-coverage",
            "218_binding/shared-adjectives",
            "220_stress/f-mixed",
        ),
        ("Mixed word lengths", "222_length/task-extended-80gb"),
    ),
    "BABILong-ObjectSlow-2736": (
        (
            "Location and order",
            "227_mastery/FreshContrast",
            "227_mastery/SelectionFact",
            "227_mastery/RandomOrder",
        ),
        ("Short stories", "228_original/Triples", "228_original/AllPeople", "228_original/MoreStories"),
        ("Restore background", "228_original/Restore64", "228_original/RawAll"),
        ("Mixed story lengths", "228_original/LongAll", "228_original/Extended"),
        ("QA2 with replay", "228_original/ObjectSlow"),
    ),
}


def checkpoint_shapes(directory: Path, frozen: dict) -> dict:
    """Optional independent check of the small, weight-free metadata snapshot."""
    import torch

    results = {}
    for name in STAGES:
        path = directory / f"{name}.pt"
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(2**20), b""):
                digest.update(chunk)
        require(digest.hexdigest() == frozen[name]["sha256"], f"Wrong checkpoint {name}")
        checkpoint = torch.load(path, map_location="meta", weights_only=True, mmap=True)
        weights = checkpoint["changed"]
        require(checkpoint["contract"] == frozen[name]["contract"], f"Wrong training path {name}")
        keys = ("0.initial.0", "0.initial.1", "0.lora.0.0.weight", "qwen.0.0.weight")
        shapes = {key: list(weights[key].shape) for key in keys}
        shapes["layers"] = sum(k.endswith(".initial.0") for k in weights)
        results[name] = {"sha256": digest.hexdigest(), "shapes": shapes}
    return results


def configuration(archive: Archive, frozen: dict, directory: Path | None) -> tuple[dict, int]:
    metadata = json.loads((HERE / "shapes.json").read_text())
    if directory is not None:
        require(checkpoint_shapes(directory, frozen) == metadata, "Checkpoint dimensions changed")
    qwen = archive.load("146_qwen3/config.json")
    ruler, story = STAGES
    for name in STAGES:
        require(metadata[name]["sha256"] == frozen[name]["sha256"], "Wrong shape snapshot")
    dims = metadata[ruler]["shapes"]
    require(dims == metadata[story]["shapes"], "Specialist shapes differ")
    layers = qwen["num_hidden_layers"]
    recipe = archive.load("188_selection/wide-V-s17201.json")["contract"]["recipe"]
    require(layers == dims["layers"] == recipe["levels"] and recipe["wide"], "Wrong memory recipe")
    heads, dm, base_width = dims["0.initial.0"]
    require(dims["0.initial.1"] == [heads, base_width, dm], "Incompatible memory matrices")
    # modal_review1217.Neural.init concatenates a rolled copy of each learned matrix.
    width = 2 * base_width
    # Fixed operators in modal_identity196.address and modal_review1217.Neural.
    # Window, inverse temperature, local mixing and logit scales are not learned weights.
    window, inverse_temperature, alpha = 12, 10, 0.15
    vocabulary_scale, stopping_scale = 32, 16
    rows = {
        "Layers": [layers],
        "Query / KV heads": [qwen["num_attention_heads"], qwen["num_key_value_heads"]],
        "Head dimension": [qwen["head_dim"]],
        "Memory heads": [heads],
        "Memory dimensions": [dm, width],
        "Tokens per update": [recipe["chunk"]],
        "Adapter ranks": [dims["qwen.0.0.weight"][0], dims["0.lora.0.0.weight"][0]],
        "Local addressing": [window, 1 / inverse_temperature, alpha],
        "Logit scales": [vocabulary_scale, stopping_scale],
    }
    return rows, 2 * layers * heads * dm * width


def curriculum(archive: Archive, frozen: dict) -> dict:
    rows = {}
    for name, stages in STAGES.items():
        parent = frozen[name]["contract"]
        lineage = {}
        while isinstance(parent, dict):
            lineage[parent["name"]] = parent
            parent = parent.get("parent") or parent.get("origin") or parent.get("base") or parent.get("ref")
        offset = 0
        rate = None
        for label, *runs in stages:
            completed = 0
            rates = set()
            for run in runs:
                result = archive.load(run + ".json")
                contract = lineage[run.split("/")[-1]]
                require(contract == result["contract"], f"Off-path stage {run}")
                require(result.get("offset", contract.get("offset", offset)) == offset, f"Step gap at {run}")
                # Studies 194/195 restore AdamW. Study 196 sets its new rate, carried to 209.
                if run.startswith("194_"):
                    rate = contract["lr"]
                elif run.startswith("196_"):
                    rate = 0.00015
                if "rates" in result:
                    recorded = result["rates"]
                    rate = recorded["head"] if isinstance(recorded, dict) else recorded[0]
                rates.add(rate)
                completed += len(result["logs"])
                if rate is not None:  # decoder step numbering starts after the initial fit
                    offset += len(result["logs"])
            require(len(rates) == 1, f"Rate changed within {label}")
            require(label not in rows, f"Duplicate stage {label}")
            rows[label] = [completed, None if rate is None else float(f"{rate:.3g}")]
        require(offset == frozen[name]["step"], f"Final step mismatch for {name}")
    return rows
