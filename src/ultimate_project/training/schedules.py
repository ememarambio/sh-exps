"""Learning-rate schedule math and LR-range CSV window helpers."""

from __future__ import annotations

import csv
import math
import os
from typing import Any


def compute_update_counts(steps_per_epoch: int, epochs: int, grad_accum: int) -> tuple[int, int]:
    """Compute ``(updates_per_epoch, total_updates)`` for gradient accumulation.

    Uses ``updates_per_epoch = ceil(steps_per_epoch / grad_accum)`` and
    ``total_updates = updates_per_epoch * epochs`` without dividing by ``grad_accum`` twice.
    """
    if steps_per_epoch <= 0:
        raise ValueError(f"steps_per_epoch must be positive, got {steps_per_epoch}")
    if epochs <= 0:
        raise ValueError(f"epochs must be positive, got {epochs}")
    if grad_accum <= 0:
        raise ValueError(f"grad_accum must be positive, got {grad_accum}")

    updates_per_epoch = math.ceil(steps_per_epoch / grad_accum)
    total_updates = updates_per_epoch * epochs
    return updates_per_epoch, total_updates


def linear_warmup_lr(
    step_idx: int,
    warmup_steps: int,
    lr_start: float,
    lr_target: float,
) -> float:
    """Linearly interpolate learning rate from ``lr_start`` to ``lr_target`` over ``warmup_steps``."""
    if warmup_steps <= 1:
        return float(lr_target)
    t = min(max(step_idx, 0), warmup_steps - 1) / float(warmup_steps - 1)
    return float(lr_start + t * (lr_target - lr_start))


def linear_cooldown_lr(
    total_updates: int,
    global_step: int,
    cooldown_steps: int,
    lr_peak: float = 1e-6,
    lr_end: float = 1e-12,
) -> float:
    """Linearly cool learning rate from ``lr_peak`` to ``lr_end`` over the final ``cooldown_steps``."""
    if cooldown_steps <= 1:
        return float(lr_end)
    cooldown_start = max(0, total_updates - cooldown_steps)
    step_idx = max(0, global_step - cooldown_start)
    t = min(step_idx, cooldown_steps - 1) / float(cooldown_steps - 1)
    return float(lr_peak + t * (lr_end - lr_peak))


def exp_lr(step_idx: int, total_steps: int, lr_min: float, lr_max: float) -> float:
    """Exponentially sweep learning rate from ``lr_min`` to ``lr_max`` over ``total_steps``."""
    if total_steps <= 1:
        return float(lr_max)
    ratio = step_idx / float(total_steps - 1)
    return float(lr_min * ((lr_max / lr_min) ** ratio))


def _maybe_float(value: str) -> float | None:
    if value in ("", "None", "nan", "NaN"):
        return None
    return float(value)


def load_lr_test_records(csv_path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Load LR-range test records from CSV."""
    records: list[dict[str, Any]] = []
    with open(csv_path, "r", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            records.append(
                {
                    "step": int(row["step"]),
                    "lr": float(row["lr"]),
                    "train_loss": float(row["train_loss"]),
                    "smooth_train_loss": float(row["smooth_train_loss"]),
                    "val_loss": _maybe_float(row["val_loss"]),
                }
            )
    return records


def suggest_lr_window(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Infer an anchor LR and candidate Sobol sweep window from LR-range records."""
    valid = [r for r in records if math.isfinite(r["smooth_train_loss"])]
    if len(valid) < 10:
        return None

    with_val = [r for r in valid if r["val_loss"] is not None and math.isfinite(r["val_loss"])]
    anchor = (
        min(with_val, key=lambda r: r["val_loss"])
        if with_val
        else min(valid, key=lambda r: r["smooth_train_loss"])
    )

    center = float(anchor["lr"])
    low = center / 4.0
    high = center * 2.0
    return {
        "anchor_lr": center,
        "test_lrs": [low, center / 2.0, center, min(high, float(valid[-1]["lr"]))],
    }


def resolve_qr_lr_bounds(
    args: Any = None,
    *,
    lr_min: float | None = None,
    lr_max: float | None = None,
    outdir: str | os.PathLike[str] | None = None,
    lr_log_csv: str = "lr_range_test.csv",
) -> tuple[float, float]:
    """Resolve Sobol LR bounds from explicit flags or an existing LR-range CSV."""
    if args is not None:
        if lr_min is None:
            lr_min = getattr(args, "qr_lr_min", None)
        if lr_max is None:
            lr_max = getattr(args, "qr_lr_max", None)
        if outdir is None:
            outdir = getattr(args, "outdir", None)
        lr_log_csv = getattr(args, "lr_log_csv", lr_log_csv)

    if lr_min is not None and lr_max is not None:
        return float(lr_min), float(lr_max)

    csv_path = os.path.join(os.fspath(outdir) if outdir is not None else ".", lr_log_csv)
    if not os.path.exists(csv_path):
        raise ValueError(
            f"Could not find LR-range CSV at {csv_path}. "
            "Run lr-range first, or pass --qr-lr-min/--qr-lr-max."
        )

    records = load_lr_test_records(csv_path)
    suggestion = suggest_lr_window(records)
    if suggestion is None:
        raise ValueError(
            f"Could not infer an LR window from {csv_path}. "
            "Pass --qr-lr-min/--qr-lr-max manually."
        )

    lr_low = float(min(suggestion["test_lrs"]))
    lr_high = float(max(suggestion["test_lrs"]))
    return lr_low, lr_high


__all__ = [
    "compute_update_counts",
    "linear_warmup_lr",
    "linear_cooldown_lr",
    "exp_lr",
    "load_lr_test_records",
    "suggest_lr_window",
    "resolve_qr_lr_bounds",
]
