# src/ultimate_project/lr_schedules.py

import csv
import math
import os

def _maybe_float(x):
    if x in ("", "None", "nan", "NaN"):
        return None
    return float(x)

def load_lr_test_records(csv_path):
    records = []
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append({
                "step": int(row["step"]),
                "lr": float(row["lr"]),
                "train_loss": float(row["train_loss"]),
                "smooth_train_loss": float(row["smooth_train_loss"]),
                "val_loss": _maybe_float(row["val_loss"]),
            })
    return records

def resolve_qr_lr_bounds(args):
    if args.qr_lr_min is not None and args.qr_lr_max is not None:
        return args.qr_lr_min, args.qr_lr_max

    csv_path = os.path.join(args.outdir, args.lr_log_csv)
    if not os.path.exists(csv_path):
        raise ValueError(
            f"Could not find LR-range CSV at {csv_path}. "
            "Run --mode lr_range_test first, or pass --qr-lr-min/--qr-lr-max."
        )

    records = load_lr_test_records(csv_path)
    suggestion = suggest_lr_window(records)
    if suggestion is None:
        raise ValueError(
            f"Could not infer an LR window from {csv_path}. "
            "Pass --qr-lr-min/--qr-lr-max manually."
        )

    lr_low = min(suggestion["test_lrs"])
    lr_high = max(suggestion["test_lrs"])
    print(f"LR bounds :[{lr_low:.2e}, {lr_high:.2e}]")
    return lr_low, lr_high

def linear_warmup_lr(step_idx, warmup_steps, lr_start, lr_target):
    if warmup_steps <= 0:
        return lr_target
    if warmup_steps == 1:
        return lr_target
    t = min(step_idx, warmup_steps - 1) / float(warmup_steps - 1)
    return lr_start + t * (lr_target - lr_start)

def linear_cooldown_lr(total_updates, global_step, cooldown_steps, lr_peak, lr_end):
    step_idx = global_step - (max(0, total_updates - cooldown_steps)) 
    if cooldown_steps <= 0:
        return lr_end
    t = min(step_idx, cooldown_steps - 1) / float(max(cooldown_steps - 1, 1))
    return lr_peak + t * (lr_end - lr_peak)  # lr_peak → lr_end

def exp_lr(step_idx, total_steps, lr_min, lr_max):
    if total_steps <= 1:
        return lr_max
    ratio = step_idx / (total_steps - 1)
    return lr_min * ((lr_max / lr_min) ** ratio)

def suggest_lr_window(records):
    valid = [r for r in records if math.isfinite(r["smooth_train_loss"])]
    if len(valid) < 10:
        return None

    # best validation point if available, else best train-loss point
    with_val = [r for r in valid if r["val_loss"] is not None and math.isfinite(r["val_loss"])]
    anchor = min(with_val, key=lambda r: r["val_loss"]) if with_val else min(valid, key=lambda r: r["smooth_train_loss"])

    center = anchor["lr"]
    low = center / 4.0
    high = center * 2.0
    return {
        "anchor_lr": center,
        "test_lrs": [low, center / 2.0, center, min(high, valid[-1]["lr"])],
    } 

