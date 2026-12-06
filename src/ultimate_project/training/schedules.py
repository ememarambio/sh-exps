"""Learning-rate schedule math and LR-range CSV window helpers."""

from __future__ import annotations

import csv
import math
import os
from typing import Any
import warnings

import torch

PSFR_SCHEDULE_CHOICES: tuple[str, str] = ("wsd", "cosine")


def sobol_sample_adamw(
    draws: int,
    lr_low: float,
    lr_high: float,
    beta1_low: float,
    beta1_high: float,
    weight_decay_low: float,
    weight_decay_high: float,
    seed: int,
) -> list[dict[str, float | int]]:
    """Sample ``draws`` points from a 3D scrambled Sobol sequence over log-hyperparameters."""
    if isinstance(draws, bool) or int(draws) <= 0:
        raise ValueError(f"draws must be positive, got {draws!r}")
    if not (0.0 < float(lr_low) <= float(lr_high) and math.isfinite(float(lr_low)) and math.isfinite(float(lr_high))):
        raise ValueError(f"Expected finite 0 < lr_low <= lr_high, got ({lr_low}, {lr_high})")
    if not (0.0 < float(beta1_low) < float(beta1_high) < 1.0):
        raise ValueError(f"Expected 0 < beta1_low < beta1_high < 1, got ({beta1_low}, {beta1_high})")
    if not (
        0.0 < float(weight_decay_low) <= float(weight_decay_high)
        and math.isfinite(float(weight_decay_low))
        and math.isfinite(float(weight_decay_high))
    ):
        raise ValueError(
            f"Expected finite 0 < weight_decay_low <= weight_decay_high, got ({weight_decay_low}, {weight_decay_high})"
        )

    engine = torch.quasirandom.SobolEngine(dimension=3, scramble=True, seed=int(seed))
    pts = engine.draw(int(draws)).cpu().numpy()

    log_lr_low = math.log(float(lr_low))
    log_lr_high = math.log(float(lr_high))
    log_om_low = math.log(1.0 - float(beta1_high))
    log_om_high = math.log(1.0 - float(beta1_low))
    log_wd_low = math.log(float(weight_decay_low))
    log_wd_high = math.log(float(weight_decay_high))

    configs: list[dict[str, float | int]] = []
    for trial_idx, (u_lr, u_b1, u_wd) in enumerate(pts):
        lr = math.exp(log_lr_low + float(u_lr) * (log_lr_high - log_lr_low))
        one_minus_beta1 = math.exp(log_om_low + float(u_b1) * (log_om_high - log_om_low))
        beta1 = 1.0 - one_minus_beta1
        weight_decay = math.exp(log_wd_low + float(u_wd) * (log_wd_high - log_wd_low))

        configs.append(
            {
                "trial": trial_idx,
                "lr": lr,
                "beta1": beta1,
                "weight_decay": weight_decay,
            }
        )
    return configs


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


def validate_psfr_schedule(
    schedule: str = "wsd",
    *,
    lr: float = 2e-4,
    warmup_fraction: float = 0.05,
    cooldown_fraction: float = 0.20,
    min_lr_ratio: float = 0.1,
    warn_on_cosine: bool = True,
) -> str:
    """Validate closed-loop schedule settings and warn when fixed-horizon ``cosine`` is selected."""
    mode = str(schedule).strip().lower()
    if mode not in PSFR_SCHEDULE_CHOICES:
        raise ValueError(f"Unsupported schedule {schedule!r}; expected one of {PSFR_SCHEDULE_CHOICES}")
    if isinstance(lr, bool) or not math.isfinite(float(lr)) or float(lr) <= 0.0:
        raise ValueError("lr must be a finite positive float")
    if (
        isinstance(warmup_fraction, bool)
        or not math.isfinite(float(warmup_fraction))
        or not (0.0 <= float(warmup_fraction) <= 1.0)
    ):
        raise ValueError("warmup_fraction must be in [0.0, 1.0]")
    if (
        isinstance(cooldown_fraction, bool)
        or not math.isfinite(float(cooldown_fraction))
        or not (0.0 <= float(cooldown_fraction) <= 1.0)
    ):
        raise ValueError("cooldown_fraction must be in [0.0, 1.0]")
    if (
        isinstance(min_lr_ratio, bool)
        or not math.isfinite(float(min_lr_ratio))
        or not (0.0 <= float(min_lr_ratio) <= 1.0)
    ):
        raise ValueError("min_lr_ratio must be in [0.0, 1.0]")
    if mode == "wsd" and float(warmup_fraction) + float(cooldown_fraction) > 1.0 + 1e-12:
        raise ValueError("warmup_fraction + cooldown_fraction must not exceed 1.0 for 'wsd' schedule")
    if mode == "cosine" and warn_on_cosine:
        warnings.warn(
            "schedule='cosine' couples learning-rate decay to a fixed total update horizon and "
            "prevents seamless --resume horizon extension; prefer schedule='wsd'.",
            UserWarning,
            stacklevel=2,
        )
    return mode


def psfr_schedule_bounds(
    total_updates: int,
    *,
    schedule: str = "wsd",
    warmup_fraction: float = 0.05,
    cooldown_fraction: float = 0.20,
) -> tuple[int, int]:
    """Return ``(warmup_steps, cooldown_start)`` update indices for closed-loop PSFR scheduling."""
    if isinstance(total_updates, bool) or int(total_updates) < 1:
        raise ValueError(f"total_updates must be a positive integer, got {total_updates!r}")
    mode = validate_psfr_schedule(
        schedule,
        warmup_fraction=warmup_fraction,
        cooldown_fraction=cooldown_fraction,
        warn_on_cosine=False,
    )
    n_total = int(total_updates)
    warmup_steps = min(n_total, max(0, round(float(warmup_fraction) * n_total)))
    if mode == "wsd":
        cooldown_steps = min(n_total - warmup_steps, max(0, round(float(cooldown_fraction) * n_total)))
        cooldown_start = n_total - cooldown_steps
    else:
        cooldown_start = n_total
    return warmup_steps, cooldown_start


def psfr_schedule_lr(
    step_idx: int,
    total_updates: int,
    *,
    lr: float = 2e-4,
    schedule: str = "wsd",
    warmup_fraction: float = 0.05,
    cooldown_fraction: float = 0.20,
    min_lr_ratio: float = 0.1,
    warn_on_cosine: bool = True,
) -> float:
    """Evaluate closed-loop ``wsd`` (``1 - sqrt(tau)`` cooldown) or ``cosine`` learning rate at ``step_idx``."""
    mode = validate_psfr_schedule(
        schedule,
        lr=lr,
        warmup_fraction=warmup_fraction,
        cooldown_fraction=cooldown_fraction,
        min_lr_ratio=min_lr_ratio,
        warn_on_cosine=warn_on_cosine,
    )
    if isinstance(total_updates, bool) or int(total_updates) < 1:
        raise ValueError(f"total_updates must be a positive integer, got {total_updates!r}")
    n_total = int(total_updates)
    step = min(max(int(step_idx), 0), n_total - 1)
    lr_peak = float(lr)
    lr_min = lr_peak * float(min_lr_ratio)

    warmup_steps, cooldown_start = psfr_schedule_bounds(
        n_total,
        schedule=mode,
        warmup_fraction=warmup_fraction,
        cooldown_fraction=cooldown_fraction,
    )

    if step < warmup_steps:
        return float(lr_peak * float(step + 1) / float(warmup_steps))

    if mode == "wsd":
        if step < cooldown_start:
            return lr_peak
        cooldown_steps = n_total - cooldown_start
        tau = float(step - cooldown_start + 1) / float(cooldown_steps)
        return float(lr_min + (lr_peak - lr_min) * (1.0 - math.sqrt(tau)))

    # mode == "cosine"
    if n_total == 1:
        return lr_peak
    decay_steps = n_total - warmup_steps
    if warmup_steps > 0:
        progress = float(step - warmup_steps + 1) / float(decay_steps)
    else:
        progress = float(step) / float(n_total - 1)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(lr_min + (lr_peak - lr_min) * cosine)


__all__ = [
    "PSFR_SCHEDULE_CHOICES",
    "compute_update_counts",
    "linear_warmup_lr",
    "linear_cooldown_lr",
    "exp_lr",
    "load_lr_test_records",
    "psfr_schedule_bounds",
    "psfr_schedule_lr",
    "sobol_sample_adamw",
    "suggest_lr_window",
    "resolve_qr_lr_bounds",
    "validate_psfr_schedule",
]
