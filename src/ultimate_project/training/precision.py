"""Mixed-precision autocast and GradScaler utilities across CPU, MPS, and CUDA."""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from typing import Any

import torch


def autocast_context(device: torch.device | str, precision: str) -> AbstractContextManager[Any]:
    """Return the appropriate autocast context manager for ``device`` and ``precision``."""
    dev = torch.device(device)
    if precision == "fp32" or dev.type == "cpu":
        return nullcontext()
    if dev.type == "cuda":
        if precision == "fp16":
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        if precision == "bf16":
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        raise ValueError(f"Unsupported precision {precision!r}; expected 'fp32', 'fp16', or 'bf16'.")
    if dev.type == "mps":
        if precision == "bf16":
            return torch.autocast(device_type="mps", dtype=torch.bfloat16)
        if precision in ("fp16", "fp32"):
            return nullcontext()
        raise ValueError(f"Unsupported precision {precision!r}; expected 'fp32', 'fp16', or 'bf16'.")
    return nullcontext()


def make_scaler(device: torch.device | str, precision: str) -> torch.amp.GradScaler:
    """Create a ``GradScaler`` enabled only for ``fp16`` on CUDA."""
    dev = torch.device(device)
    enabled = dev.type == "cuda" and precision == "fp16"
    return torch.amp.GradScaler("cuda", enabled=enabled)


__all__ = [
    "autocast_context",
    "make_scaler",
]
