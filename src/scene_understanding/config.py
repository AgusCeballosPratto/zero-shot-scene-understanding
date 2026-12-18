"""Configuration loading, seeding and device selection.

Replaces the global ``CONFIG`` dict of the original notebook. ``load_config()`` returns a plain
``dict`` with exactly the same structure, so every migrated function reads its parameters the
same way it did in the notebook (``config["detect"]["score_threshold"]``, etc.).
"""

from __future__ import annotations

import copy
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

SEED = 42

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _cuda_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return bool(os.environ.get("COLAB_GPU")) or os.path.exists("/opt/bin/nvidia-smi")


def _deep_update(base: dict, overrides: dict) -> dict:
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> dict:
    """Load a YAML config (default: ``configs/default.yaml``) and resolve ``device: auto``.

    ``overrides`` is deep-merged on top, e.g. ``{"detect": {"score_threshold": 0.25}}``.
    """
    path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if overrides:
        config = _deep_update(copy.deepcopy(config), overrides)
    if config.get("device", "auto") == "auto":
        config["device"] = "cuda" if _cuda_available() else "cpu"
    return config
