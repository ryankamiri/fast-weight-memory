"""Build small test variants without the private cluster recipe tree."""

from pathlib import Path

import yaml

from training.config import TrainingConfig, parse_config

ROOT = Path(__file__).parent / "fixtures/training"


def overlay(base, changes):
    for key, value in changes.items():
        if value is None:
            base.pop(key, None)
        elif isinstance(value, dict):
            overlay(base.setdefault(key, {}), value)
        else:
            base[key] = value


def fixture(name: str) -> TrainingConfig:
    settings = yaml.safe_load((ROOT / "capacity.yaml").read_text())
    variants = yaml.safe_load((ROOT / "variants.yaml").read_text())
    if name.startswith("stability_"):
        overlay(settings, variants["norm_baseline"])
    overlay(settings, variants[name])
    return parse_config(settings)
