"""Reproducibility, hardware device/AMP selection, and Weights & Biases helpers."""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = False) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Return the best available compute device."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_amp_dtype(precision: str, device: torch.device) -> torch.dtype | None:
    """Resolve AMP autocast dtype cleanly across RTX 3070, Colab T4, and HPC GPUs."""
    if device.type != "cuda":
        return None
    precision = precision.lower()
    if precision == "fp32":
        return None
    if precision == "bf16":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    if precision == "fp16":
        return torch.float16
    raise ValueError(f"Unsupported precision '{precision}'. Choose from fp32, fp16, bf16.")


def init_wandb(
    cfg: dict[str, Any],
    run_name: str | None = None,
    enabled: bool = True,
    offline: bool = False,
):
    """Initialize Weights & Biases gracefully (supports --no-wandb and HPC offline mode)."""
    wandb_cfg = cfg.get("wandb", {})
    if not enabled or not wandb_cfg.get("enabled", True):
        return None

    import wandb

    mode = "offline" if offline else os.environ.get("WANDB_MODE", wandb_cfg.get("mode", "online"))
    serializable_cfg = {k: v for k, v in cfg.items() if k != "resolved_paths"}
    return wandb.init(
        project=wandb_cfg.get("project", "hoi-aml-2026"),
        entity=wandb_cfg.get("entity"),
        name=run_name or cfg.get("experiment", {}).get("name"),
        config=serializable_cfg,
        mode=mode,
    )
