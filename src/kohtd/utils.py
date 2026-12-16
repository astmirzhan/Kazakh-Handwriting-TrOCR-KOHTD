"""Config loading, seeding and mixed precision."""

from __future__ import annotations

import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import yaml


def load_config(path: str | Path) -> dict:
    """Read a YAML config. A config may start from another one with `base: other.yaml`
    (a path relative to its own folder); its own values then replace those of the base."""
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    base = config.pop("base", None)
    if base:
        config = _merge(load_config(path.parent / base), config)
    return config


def _merge(base: dict, override: dict) -> dict:
    """Nested dict merge: values in `override` win, sub-dicts are merged key by key."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch so a run can be repeated."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast(precision: str, device: torch.device):
    """Mixed-precision context: "fp16" (T4, V100), "bf16" (A100, H100) or "fp32"."""
    if precision == "fp32" or device.type != "cuda":
        return nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def gpu_name() -> str:
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
