"""Exponential LR-range finder and 3D scrambled Sobol hyperparameter sweep."""

from __future__ import annotations

import csv
import math
import os
from typing import Any, Callable

import torch
from tqdm.auto import tqdm

from ultimate_project.data.loaders import build_train_loader, build_val_loader
from ultimate_project.evaluation.metrics import pupil_masked_mse
from ultimate_project.training.distributed import (
    make_batched_pupil,
    resolve_device,
    seed_everything,
)
from ultimate_project.training.optimizers import (
    build_optimizers,
    set_all_lrs,
    step_optimizers,
    zero_optimizers,
)
from ultimate_project.training.precision import autocast_context, make_scaler
from ultimate_project.training.schedules import (
    exp_lr,
    linear_warmup_lr,
    resolve_qr_lr_bounds,
    suggest_lr_window,
)
from ultimate_project.training.trainer import (
    LOG_SCALARS_EVERY,
    _build_dl_model,
    _cfg_get,
    _resolve_model_type,
    _resolve_n_subaps,
    _resolve_pupil,
    _resolve_stats,
    evaluate_validation,
    forward_dl_model,
)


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
    assert draws > 0
    assert 0.0 < lr_low <= lr_high
    assert 0.0 < beta1_low < beta1_high < 1.0
    assert 0.0 < weight_decay_low <= weight_decay_high

    engine = torch.quasirandom.SobolEngine(dimension=3, scramble=True, seed=int(seed))
    pts = engine.draw(draws).cpu().numpy()

    log_lr_low = math.log(lr_low)
    log_lr_high = math.log(lr_high)
    log_om_low = math.log(1.0 - beta1_high)
    log_om_high = math.log(1.0 - beta1_low)
    log_wd_low = math.log(weight_decay_low)
    log_wd_high = math.log(weight_decay_high)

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


def run_lr_range_test(
    cfg_or_args: Any,
    *,
    model: torch.nn.Module | None = None,
    pupil: torch.Tensor | None = None,
    optimizers: tuple[torch.optim.Optimizer | None, torch.optim.Optimizer]
    | torch.optim.Optimizer
    | None = None,
    device: torch.device | str | None = None,
) -> list[dict[str, Any]]:
    """Run an exponential LR-range test using pupil-masked MSE and write CSV records."""
    dev = resolve_device(_cfg_get(cfg_or_args, "device", "auto")) if device is None else torch.device(device)
    seed = int(_cfg_get(cfg_or_args, "seed", 1337))
    seed_everything(seed, rank=0)

    model_type = _resolve_model_type(cfg_or_args)
    n_subaps = _resolve_n_subaps(cfg_or_args)
    stats = _resolve_stats(cfg_or_args)
    pupil_dev = _resolve_pupil(cfg_or_args, device=dev) if pupil is None else pupil.to(dev)

    if model is None:
        model = _build_dl_model(
            cfg_or_args,
            model_type=model_type,
            n_subaps=n_subaps,
            pupil=pupil_dev,
            device=dev,
        )
    else:
        model = model.to(dev)

    lr_min = float(_cfg_get(cfg_or_args, "lr_min", 1e-6))
    lr_max = float(_cfg_get(cfg_or_args, "lr_max", 3e-2))
    lr_test_steps = int(_cfg_get(cfg_or_args, "lr_test_steps", 800))
    beta = float(_cfg_get(cfg_or_args, "lr_beta", 0.98))
    diverge_factor = float(_cfg_get(cfg_or_args, "diverge_factor", 4.0))
    precision = str(_cfg_get(cfg_or_args, "precision", "bf16"))
    clip_grad = float(_cfg_get(cfg_or_args, "clip_grad", 0.0))

    if optimizers is None:
        muon_optimizer, adamw_optimizer, _, _ = build_optimizers(
            model=model,
            model_type=model_type,
            lr=lr_min,
            beta1=float(_cfg_get(cfg_or_args, "beta1", 0.9)),
            beta2=float(_cfg_get(cfg_or_args, "adamw_beta2", 0.999)),
            eps=float(_cfg_get(cfg_or_args, "adamw_eps", 1e-8)),
            weight_decay=float(_cfg_get(cfg_or_args, "weight_decay", 1e-4)),
        )
    elif isinstance(optimizers, tuple):
        muon_optimizer, adamw_optimizer = optimizers
    else:
        muon_optimizer, adamw_optimizer = None, optimizers

    shards = _cfg_get(cfg_or_args, "shards", None)
    if shards is None:
        raise ValueError("Configuration must specify 'shards'.")
    val_shards = _cfg_get(cfg_or_args, "val_shards", None)
    batch_size = int(_cfg_get(cfg_or_args, "batch_size", 32))
    val_batch_size = int(_cfg_get(cfg_or_args, "val_batch_size", 4))
    num_workers = int(_cfg_get(cfg_or_args, "num_workers", 4))
    shuffle = int(_cfg_get(cfg_or_args, "shuffle", 10000))
    shardshuffle = _cfg_get(cfg_or_args, "shardshuffle", 64)
    pin_memory = _cfg_get(cfg_or_args, "pin_memory", None)
    val_every = int(_cfg_get(cfg_or_args, "val_every", 50))
    val_batches = _cfg_get(cfg_or_args, "val_batches", 20)

    train_loader = build_train_loader(
        shards=shards,
        stats=stats,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        shardshuffle=shardshuffle,
        distributed=False,
        pin_memory=pin_memory,
    )
    val_loader = (
        build_val_loader(
            shards=val_shards,
            stats=stats,
            batch_size=val_batch_size,
            num_workers=num_workers,
            distributed=False,
            partial=True,
            pin_memory=pin_memory,
        )
        if val_shards is not None
        else None
    )
    train_iter = iter(train_loader)
    scaler = make_scaler(dev, precision)

    model.train()
    zero_optimizers(muon_optimizer, adamw_optimizer)
    set_all_lrs(lr_min, muon_optimizer, adamw_optimizer)

    avg_loss = 0.0
    best_smooth = float("inf")
    records: list[dict[str, Any]] = []

    outdir = os.fspath(_cfg_get(cfg_or_args, "outdir", "checkpoints"))
    lr_log_csv = str(_cfg_get(cfg_or_args, "lr_log_csv", "lr_range_test.csv"))
    os.makedirs(outdir, exist_ok=True)
    csv_path = os.path.join(outdir, lr_log_csv)

    with open(csv_path, "w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["step", "lr", "train_loss", "smooth_train_loss", "val_loss"],
        )
        writer.writeheader()

        for step in range(lr_test_steps):
            lr = exp_lr(step, lr_test_steps, lr_min, lr_max)
            set_all_lrs(lr, muon_optimizer, adamw_optimizer)

            frame, phase = next(train_iter)
            frame = frame.to(dev, non_blocking=dev.type == "cuda")
            phase = phase.to(dev, non_blocking=dev.type == "cuda")
            pupil_batch = make_batched_pupil(pupil_dev, frame.shape[0])

            with autocast_context(dev, precision):
                pred = forward_dl_model(model, model_type, frame, pupil_batch)
            loss = pupil_masked_mse(pred, phase, pupil_dev)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            step_optimizers(
                model=model,
                muon_optimizer=muon_optimizer,
                adamw_optimizer=adamw_optimizer,
                scaler=scaler,
                clip_grad=clip_grad,
            )

            raw_loss = float(loss.detach().float().item())
            avg_loss = beta * avg_loss + (1.0 - beta) * raw_loss
            smooth = avg_loss / (1.0 - beta ** (step + 1))
            best_smooth = min(best_smooth, smooth)

            val_stats = None
            if val_loader is not None and (step % val_every == 0 or step == lr_test_steps - 1):
                val_stats = evaluate_validation(
                    model=model,
                    model_type=model_type,
                    pupil=pupil_dev,
                    val_loader=val_loader,
                    device=dev,
                    precision=precision,
                    max_batches=val_batches,
                    main_process=True,
                    distributed=False,
                )

            val_loss = None if val_stats is None else val_stats["val_loss"]
            row = {
                "step": step,
                "lr": lr,
                "train_loss": raw_loss,
                "smooth_train_loss": smooth,
                "val_loss": val_loss,
            }
            writer.writerow(row)
            records.append(row)

            if step % 50 == 0:
                mem_str = (
                    f" mem={torch.cuda.max_memory_allocated(dev) / 1e9:.2f} GB"
                    if dev.type == "cuda"
                    else ""
                )
                print(
                    f"step={step:04d} lr={lr:.3e} "
                    f"train={raw_loss:.8f} smooth={smooth:.8f} "
                    f"val={val_loss if val_loss is not None else float('nan'):.8f}{mem_str}",
                    flush=True,
                )

            if step > 30:
                if not math.isfinite(smooth):
                    print("Stopping LR test: non-finite smoothed loss.", flush=True)
                    break
                if smooth > diverge_factor * best_smooth:
                    print("Stopping LR test: loss diverged.", flush=True)
                    break

    suggestion = suggest_lr_window(records)
    print(f"\nSaved LR test log to: {csv_path}")
    if suggestion is not None:
        print(f"Anchor LR: {suggestion['anchor_lr']:.3e}")
        print(
            "Suggested Sobol sweep window:",
            " ".join(f"{x:.3e}" for x in suggestion["test_lrs"]),
        )
    else:
        print("Not enough stable points to suggest an LR window yet.")

    return records


def run_short_trial(
    cfg_or_args: Any,
    *,
    lr: float,
    beta1: float,
    weight_decay: float,
    device: torch.device | str | None = None,
    model_ctor: Callable[[], tuple[torch.nn.Module, torch.Tensor]] | None = None,
) -> dict[str, Any]:
    """Run one short hyperparameter trial with pupil-masked MSE and sampled optimizer params."""
    dev = resolve_device(_cfg_get(cfg_or_args, "device", "auto")) if device is None else torch.device(device)
    trial_seed = _cfg_get(cfg_or_args, "trial_seed", None)
    seed = int(trial_seed if trial_seed is not None else _cfg_get(cfg_or_args, "seed", 1337))
    seed_everything(seed, rank=0)
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    model_type = _resolve_model_type(cfg_or_args)
    n_subaps = _resolve_n_subaps(cfg_or_args)
    stats = _resolve_stats(cfg_or_args)

    if model_ctor is not None:
        model, pupil = model_ctor()
        model = model.to(dev)
        pupil_dev = pupil.to(dev)
    else:
        pupil_dev = _resolve_pupil(cfg_or_args, device=dev)
        model = _build_dl_model(
            cfg_or_args,
            model_type=model_type,
            n_subaps=n_subaps,
            pupil=pupil_dev,
            device=dev,
        )

    qr_warmup_steps = int(_cfg_get(cfg_or_args, "qr_warmup_steps", 0))
    qr_warmup_init_lr = float(_cfg_get(cfg_or_args, "qr_warmup_init_lr", 1e-6))
    initial_lr = qr_warmup_init_lr if qr_warmup_steps > 0 else lr

    muon_optimizer, adamw_optimizer, _, _ = build_optimizers(
        model=model,
        model_type=model_type,
        lr=initial_lr,
        beta1=float(beta1),
        beta2=float(_cfg_get(cfg_or_args, "adamw_beta2", 0.999)),
        eps=float(_cfg_get(cfg_or_args, "adamw_eps", 1e-8)),
        weight_decay=float(weight_decay),
    )

    precision = str(_cfg_get(cfg_or_args, "precision", "bf16"))
    scaler = make_scaler(dev, precision)

    shards = _cfg_get(cfg_or_args, "shards", None)
    if shards is None:
        raise ValueError("Configuration must specify 'shards'.")
    val_shards = _cfg_get(cfg_or_args, "val_shards", None)
    batch_size = int(_cfg_get(cfg_or_args, "batch_size", 32))
    val_batch_size = int(_cfg_get(cfg_or_args, "val_batch_size", 4))
    num_workers = int(_cfg_get(cfg_or_args, "num_workers", 4))
    shuffle = int(_cfg_get(cfg_or_args, "shuffle", 10000))
    shardshuffle = _cfg_get(cfg_or_args, "shardshuffle", 64)
    pin_memory = _cfg_get(cfg_or_args, "pin_memory", None)
    sweep_steps = int(_cfg_get(cfg_or_args, "sweep_steps", 800))
    clip_grad = float(_cfg_get(cfg_or_args, "clip_grad", 0.0))
    diverge_factor = float(_cfg_get(cfg_or_args, "diverge_factor", 4.0))
    val_batches = _cfg_get(cfg_or_args, "val_batches", 20)
    no_tqdm = bool(_cfg_get(cfg_or_args, "no_tqdm", False))
    tqdm_mininterval = float(_cfg_get(cfg_or_args, "tqdm_mininterval", 5.0))

    train_loader = build_train_loader(
        shards=shards,
        stats=stats,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        shardshuffle=shardshuffle,
        distributed=False,
        pin_memory=pin_memory,
    )
    val_loader = (
        build_val_loader(
            shards=val_shards,
            stats=stats,
            batch_size=val_batch_size,
            num_workers=num_workers,
            distributed=False,
            partial=True,
            pin_memory=pin_memory,
        )
        if val_shards is not None
        else None
    )
    train_iter = iter(train_loader)

    model.train()
    zero_optimizers(muon_optimizer, adamw_optimizer)
    ema: float | None = None
    ema_beta = 0.98
    records: list[dict[str, Any]] = []
    best_smooth = float("inf")

    pbar = tqdm(
        total=sweep_steps,
        desc=f"trial lr={lr:.3e}|beta1={beta1:.2f}|wd={weight_decay:.2e}",
        disable=no_tqdm,
        dynamic_ncols=True,
        mininterval=tqdm_mininterval,
        leave=True,
    )

    for step in range(sweep_steps):
        step_lr = linear_warmup_lr(
            step_idx=step,
            warmup_steps=qr_warmup_steps,
            lr_start=qr_warmup_init_lr,
            lr_target=lr,
        )
        set_all_lrs(step_lr, muon_optimizer, adamw_optimizer)

        frame, phase = next(train_iter)
        frame = frame.to(dev, non_blocking=dev.type == "cuda")
        phase = phase.to(dev, non_blocking=dev.type == "cuda")
        pupil_batch = make_batched_pupil(pupil_dev, frame.shape[0])

        with autocast_context(dev, precision):
            pred = forward_dl_model(model, model_type, frame, pupil_batch)
        loss = pupil_masked_mse(pred, phase, pupil_dev)

        if scaler.is_enabled():
            scaler.scale(loss).backward()
        else:
            loss.backward()
        step_optimizers(
            model=model,
            muon_optimizer=muon_optimizer,
            adamw_optimizer=adamw_optimizer,
            scaler=scaler,
            clip_grad=clip_grad,
        )

        raw_loss = float(loss.detach().float().item())
        ema = raw_loss if ema is None else ema_beta * ema + (1.0 - ema_beta) * raw_loss

        postfix: dict[str, str] = {
            "upd": f"{step}",
            "loss": f"{raw_loss:.4e}",
            "lr": f"{step_lr:.2e}",
        }
        if dev.type == "cuda":
            postfix["mem"] = f"{torch.cuda.max_memory_allocated(dev) / 1e9:.2f} GB"
        pbar.set_postfix(**postfix, refresh=False)
        pbar.update(1)

        smooth = ema / (1.0 - ema_beta ** (step + 1))
        best_smooth = min(best_smooth, smooth)

        if step > 100:
            if not math.isfinite(smooth) or smooth > diverge_factor * best_smooth:
                reason = "non-finite smoothed loss" if not math.isfinite(smooth) else "loss diverged"
                print(f"Stopping trial test: {reason}.", flush=True)
                records.append(
                    {
                        "step": step,
                        "lr": step_lr,
                        "target_lr": lr,
                        "beta1": beta1,
                        "weight_decay": weight_decay,
                        "trainloss": raw_loss,
                        "smoothtrainloss": ema,
                        "valloss": 1e5,
                    }
                )
                break

        if (step + 1) % LOG_SCALARS_EVERY == 0 or (step + 1) == sweep_steps:
            val_pbar = tqdm(
                total=val_batches,
                desc=f"val {step + 1}/{sweep_steps}",
                disable=no_tqdm,
                dynamic_ncols=True,
                mininterval=tqdm_mininterval,
                leave=True,
            )
            val_stats = evaluate_validation(
                model=model,
                model_type=model_type,
                pupil=pupil_dev,
                val_loader=val_loader,
                device=dev,
                precision=precision,
                max_batches=val_batches,
                pbar=val_pbar,
                main_process=True,
                distributed=False,
            )
            val_pbar.close()
            val_loss = None if val_stats is None else val_stats["val_loss"]

            records.append(
                {
                    "step": step,
                    "lr": step_lr,
                    "target_lr": lr,
                    "beta1": beta1,
                    "weight_decay": weight_decay,
                    "trainloss": raw_loss,
                    "smoothtrainloss": ema,
                    "valloss": val_loss,
                }
            )

    pbar.close()

    return {
        "lr": lr,
        "beta1": beta1,
        "weight_decay": weight_decay,
        "trainlossema": ema,
        "valloss": None if not records else records[-1]["valloss"],
        "records": records,
    }


def run_sobol_sweep(
    cfg_or_args: Any,
    *,
    model_ctor: Callable[[], tuple[torch.nn.Module, torch.Tensor]] | None = None,
    device: torch.device | str | None = None,
) -> list[dict[str, Any]]:
    """Run ``qr_draws`` scrambled Sobol trials and write per-trial and ranked summary CSVs."""
    val_shards = _cfg_get(cfg_or_args, "val_shards", None)
    if val_shards is None:
        raise ValueError("val_shards is required for sobol-sweep.")

    dev = resolve_device(_cfg_get(cfg_or_args, "device", "auto")) if device is None else torch.device(device)
    lr_low, lr_high = resolve_qr_lr_bounds(cfg_or_args)

    draws = int(_cfg_get(cfg_or_args, "qr_draws", 25))
    beta1_low = float(_cfg_get(cfg_or_args, "qr_beta1_min", 0.85))
    beta1_high = float(_cfg_get(cfg_or_args, "qr_beta1_max", 0.99))
    wd_low = float(_cfg_get(cfg_or_args, "qr_weight_decay_min", 1e-6))
    wd_high = float(_cfg_get(cfg_or_args, "qr_weight_decay_max", 1e-1))
    seed = int(_cfg_get(cfg_or_args, "seed", 1337))

    configs = sobol_sample_adamw(
        draws=draws,
        lr_low=lr_low,
        lr_high=lr_high,
        beta1_low=beta1_low,
        beta1_high=beta1_high,
        weight_decay_low=wd_low,
        weight_decay_high=wd_high,
        seed=seed,
    )

    outdir = os.fspath(_cfg_get(cfg_or_args, "outdir", "checkpoints"))
    qr_log_csv = str(_cfg_get(cfg_or_args, "qr_log_csv", "adamw_quasi_random_search.csv"))
    qr_trace_dir = str(_cfg_get(cfg_or_args, "qr_trace_dir", "adamw_quasi_random_search_traces"))

    os.makedirs(outdir, exist_ok=True)
    out_csv = os.path.join(outdir, qr_log_csv)
    trace_dir = os.path.join(outdir, qr_trace_dir)
    os.makedirs(trace_dir, exist_ok=True)

    results: list[dict[str, Any]] = []
    for cfg in configs:
        trial_idx = int(cfg["trial"])
        result = run_short_trial(
            cfg_or_args,
            lr=float(cfg["lr"]),
            beta1=float(cfg["beta1"]),
            weight_decay=float(cfg["weight_decay"]),
            device=dev,
            model_ctor=model_ctor,
        )

        summary_row = {
            "trial": trial_idx,
            "lr": result["lr"],
            "beta1": result["beta1"],
            "weight_decay": result["weight_decay"],
            "trainlossema": result["trainlossema"],
            "valloss": result["valloss"],
        }
        results.append(summary_row)

        trial_csv = os.path.join(trace_dir, f"trial-{trial_idx:03d}.csv")
        with open(trial_csv, "w", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "step",
                    "lr",
                    "target_lr",
                    "beta1",
                    "weight_decay",
                    "trainloss",
                    "smoothtrainloss",
                    "valloss",
                ],
            )
            writer.writeheader()
            writer.writerows(result["records"])

        ranked_results = sorted(
            results,
            key=lambda row: (
                float("inf")
                if row["valloss"] is None or not math.isfinite(float(row["valloss"]))
                else float(row["valloss"])
            ),
        )
        with open(out_csv, "w", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["trial", "lr", "beta1", "weight_decay", "trainlossema", "valloss"],
            )
            writer.writeheader()
            writer.writerows(ranked_results)

    ranked_results = sorted(
        results,
        key=lambda row: (
            float("inf")
            if row["valloss"] is None or not math.isfinite(float(row["valloss"]))
            else float(row["valloss"])
        ),
    )
    best = ranked_results[0]
    print(
        f"Best trial {best['trial']:02d} "
        f"lr={best['lr']:.3e} "
        f"beta1={best['beta1']:.5f} "
        f"weight_decay={best['weight_decay']:.3e} "
        f"valloss={best['valloss']:.6f}"
    )
    return ranked_results


run_short_adamw_trial = run_short_trial
run_const_lr_sweep = run_sobol_sweep

__all__ = [
    "sobol_sample_adamw",
    "run_lr_range_test",
    "run_short_trial",
    "run_short_adamw_trial",
    "run_sobol_sweep",
    "run_const_lr_sweep",
]
