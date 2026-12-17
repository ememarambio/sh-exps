"""Closed-loop PSFR exponential LR-range finder and Slurm-array 3D scrambled Sobol sweeps."""

from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict
import csv
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from ultimate_project.data.specula import (
    ExposureLike,
    SpeculaPretrainDataset,
    SpeculaSupervisedDataset,
    build_specula_dataloader,
    exposure_field_catalog,
    exposure_pupil,
    read_exposures,
    read_supervised_exposures,
    resolve_specula_num_workers,
    select_stratified_field_indices,
    subsample_validation_records,
    training_phase_rms,
    training_scales,
    validate_disjoint_exposure_splits,
)
from ultimate_project.models import (
    ExposureConfig,
    PSFReconstructionTransformer,
    TelemetryAdapter,
    TubeMaskPretrainer,
)
from ultimate_project.optics.pupil import SUBARU_DIAMETER_M
from ultimate_project.training.distributed import (
    cleanup_distributed,
    is_main_process,
    setup_distributed,
)
from ultimate_project.training.optimizers import (
    build_exposure_optimizers,
    build_pretrainer_optimizers,
    clip_psfr_grad_norms,
    freeze_encoder_for_step,
    set_all_lrs,
    zero_optimizers,
)
from ultimate_project.training.psfr_losses import (
    PSF_SHAPE_LOSS_CHOICES,
    supervised_losses,
    veran_parity_regularizers,
)
from ultimate_project.training.psfr_telemetry import (
    create_psfr_summary_writer,
    ensure_tensorboard_available,
)
from ultimate_project.training.psfr_runners import (
    COMMAND_MODE_CHOICES,
    _evaluate_pretrain_validation,
    _evaluate_supervised_validation,
    _move_telemetry_to_device,
    _parse_val_queries_spec,
    _reduce_source_counters,
    _resolve_psf_head,
    _resolve_psf_use_commands,
    _sdpa_backend_context,
    _shared_encoder_contract,
    _validate_telemetry_names,
    check_mps_bf16,
)
from ultimate_project.training.schedules import (
    exp_lr,
    load_lr_test_records,
    psfr_schedule_lr,
    sobol_sample_adamw,
    validate_psfr_schedule,
)

PSFR_SWEEP_OBJECTIVES: tuple[str, str] = ("supervised", "pretrain")
SOBOL_DIVERGED_METRIC_SENTINEL: float = 1e5


def _is_tb_finite_f32(value: float | None) -> bool:
    return value is not None and math.isfinite(float(value)) and abs(float(value)) <= 1e30


def _sanitize_hparam_metric(
    value: float | None,
    *,
    fallback: float = SOBOL_DIVERGED_METRIC_SENTINEL,
) -> float:
    if value is None:
        return float(fallback)
    vf = float(value)
    if not math.isfinite(vf):
        return float(fallback)
    return float(max(min(vf, 1e30), -1e30))


def _atomic_write_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_csv(rows: list[dict[str, Any]], fieldnames: list[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    os.replace(tmp, path)


def _sync_flag_max(flag: bool, device: torch.device, distributed: bool) -> bool:
    if not distributed or not dist.is_available() or not dist.is_initialized():
        return bool(flag)
    reduce_dev = device if device.type == "cuda" else torch.device("cpu")
    t = torch.tensor([1 if flag else 0], dtype=torch.int64, device=reduce_dev)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return int(t.item()) > 0


def _reduce_scalar_mean(val: float, device: torch.device, distributed: bool, world_size: int) -> float:
    if not distributed or not dist.is_available() or not dist.is_initialized() or world_size <= 1:
        return float(val)
    reduce_dev = device if device.type == "cuda" else torch.device("cpu")
    t = torch.tensor([float(val)], dtype=torch.float64, device=reduce_dev)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float(t.item() / float(world_size))


def _parse_optional_finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or stripped.lower() in ("none", "nan"):
            return None
        value = stripped
    try:
        vf = float(value)
    except (TypeError, ValueError):
        return None
    return vf if math.isfinite(vf) else None


def _suggest_psfr_lr_window(
    records: list[dict[str, Any]],
    *,
    lr_min: float,
    objective: str,
    diverged: bool,
) -> dict[str, Any]:
    valid: list[tuple[dict[str, Any], float, float]] = []
    for rec in records:
        lr_val = _parse_optional_finite_float(rec.get("lr"))
        if lr_val is None or lr_val <= 0.0:
            continue
        loss_val = _parse_optional_finite_float(rec.get("train_loss"))
        if loss_val is None:
            loss_val = _parse_optional_finite_float(rec.get("smooth_train_loss"))
        if loss_val is None:
            continue
        valid.append((rec, lr_val, loss_val))

    if not valid:
        low_fb = float(lr_min) / 4.0
        high_fb = float(lr_min)
        return {
            "objective": objective,
            "anchor_lr": float(lr_min),
            "lr_low": low_fb,
            "lr_high": high_fb,
            "test_lrs": [low_fb, float(lr_min) / 2.0, float(lr_min)],
            "num_steps_completed": 0,
            "diverged": True,
            "diverged_immediately": True,
        }

    m_steps = len(valid)
    lrs = np.asarray([item[1] for item in valid], dtype=np.float64)
    y = np.asarray([item[2] for item in valid], dtype=np.float64)
    x = np.log(lrs)

    diffs = np.diff(x)
    pos_diffs = diffs[diffs > 0.0]
    dx_med = float(np.median(pos_diffs)) if pos_diffs.size > 0 else 0.12 * math.log(10.0)
    sigma_x = max(0.12 * math.log(10.0), 1.25 * dx_med)

    scaled_diff = (x[:, None] - x[None, :]) / sigma_x
    weights = np.exp(-0.5 * (scaled_diff * scaled_diff))
    y_hat = (weights @ y) / np.sum(weights, axis=1)

    i_min = int(np.argmin(y_hat))
    y_min = float(y_hat[i_min])
    eta_min = float(lrs[i_min])

    with_val: list[tuple[float, float]] = []
    for rec, lr_val, _ in valid:
        val_v = _parse_optional_finite_float(rec.get("val_loss"))
        if val_v is not None:
            with_val.append((lr_val, val_v))
    if with_val:
        eta_val_min = float(min(with_val, key=lambda pair: pair[1])[0])
        eta_ceil = min(eta_min, eta_val_min)
    else:
        eta_ceil = eta_min

    y_init = float(np.mean(y_hat[: max(1, m_steps // 10)]))
    drop = y_init - y_min
    if m_steps < 10 or i_min < 2 or drop <= 1e-12 * max(1.0, abs(y_init)):
        lr_high = eta_ceil
        lr_low = eta_ceil / 4.0
        anchor_lr = math.sqrt(lr_low * lr_high)
    else:
        half_span = max(1, int(round(sigma_x / dx_med)))
        slopes = np.empty(i_min + 1, dtype=np.float64)
        for i in range(i_min + 1):
            lo = max(0, i - half_span)
            hi = min(i_min, i + half_span)
            slopes[i] = -(y_hat[hi] - y_hat[lo]) / max(float(x[hi] - x[lo]), 1e-15)
        i_steep = int(np.argmax(slopes))
        eta_steep = float(lrs[i_steep])

        y_thresh = y_min + 0.04 * drop
        i_knee = i_min
        for i in range(i_steep, i_min + 1):
            if float(y_hat[i]) <= y_thresh:
                i_knee = i
                break
        eta_knee = float(lrs[i_knee])

        lr_low = max(float(lrs[0]), eta_steep / math.sqrt(2.0))
        lr_high = min(eta_ceil, max(eta_knee, min(eta_min, lr_low * 4.0)))
        if lr_high < lr_low:
            lr_high = eta_ceil
            lr_low = max(float(lrs[0]) / 4.0, eta_ceil / 4.0)
            if lr_low > lr_high:
                lr_low = eta_ceil / 4.0
        anchor_lr = math.sqrt(lr_low * lr_high)

    test_lrs = sorted({float(v) for v in np.geomspace(lr_low, lr_high, 4)})
    return {
        "objective": objective,
        "anchor_lr": float(anchor_lr),
        "lr_low": float(lr_low),
        "lr_high": float(lr_high),
        "test_lrs": test_lrs,
        "num_steps_completed": m_steps,
        "diverged": bool(diverged),
    }


def _resolve_psfr_sobol_lr_bounds(args: Any, outdir: Path) -> tuple[float, float]:
    qr_lr_min = getattr(args, "qr_lr_min", None)
    qr_lr_max = getattr(args, "qr_lr_max", None)
    if qr_lr_min is not None and qr_lr_max is not None:
        low = float(qr_lr_min)
        high = float(qr_lr_max)
        if not (math.isfinite(low) and math.isfinite(high) and 0.0 < low <= high):
            raise ValueError(f"Expected finite 0 < qr-lr-min <= qr-lr-max, got ({low}, {high})")
        return low, high
    if (qr_lr_min is None) != (qr_lr_max is None):
        raise ValueError("Specify both --qr-lr-min and --qr-lr-max, or omit both to read LR-range output")

    suggestion_arg = getattr(args, "lr_suggestion_json", None)
    suggestion_path = (
        Path(suggestion_arg)
        if suggestion_arg is not None
        else outdir / "psfr_lr_suggestion.json"
    )
    if suggestion_path.is_file():
        payload = json.loads(suggestion_path.read_text(encoding="utf-8"))
        low = float(payload["lr_low"])
        high = float(payload["lr_high"])
        if math.isfinite(low) and math.isfinite(high) and 0.0 < low <= high:
            return low, high

    lr_log_csv = str(getattr(args, "lr_log_csv", "psfr_lr_range.csv"))
    csv_path = outdir / lr_log_csv
    if not csv_path.is_file():
        raise ValueError(
            f"Could not find {suggestion_path} or {csv_path}. "
            "Run 'psfr lr-range' first, or pass --qr-lr-min and --qr-lr-max."
        )
    records = load_lr_test_records(csv_path)
    inferred = _suggest_psfr_lr_window(
        records,
        lr_min=float(records[0]["lr"]) if records else 1e-6,
        objective=str(getattr(args, "objective", "supervised")),
        diverged=False,
    )
    return float(inferred["lr_low"]), float(inferred["lr_high"])


def _prepare_closedloop_context(
    args: Any,
    objective: str,
    *,
    require_val: bool,
    canonical_vref_only: bool = False,
) -> dict[str, Any]:
    manifest_raw = getattr(args, "manifest", None)
    if manifest_raw is None:
        raise ValueError("Training manifest CSV is required")
    manifest_path = Path(manifest_raw)
    val_manifest_raw = getattr(args, "val_manifest", None)
    if require_val and val_manifest_raw is None:
        raise ValueError("--val-manifest is required for psfr sobol-sweep")

    cadence_s = float(getattr(args, "cadence_s", 0.002))
    if isinstance(getattr(args, "cadence_s", 0.002), bool) or not math.isfinite(cadence_s) or cadence_s <= 0.0:
        raise ValueError("cadence-s must be positive")
    command_delay_steps = int(getattr(args, "command_delay_steps", 1))
    if isinstance(getattr(args, "command_delay_steps", 1), bool) or command_delay_steps < 0:
        raise ValueError("command-delay-steps must be nonnegative")

    raw_val_wpo = getattr(args, "val_windows_per_obs", None)
    if raw_val_wpo is not None and (isinstance(raw_val_wpo, bool) or int(raw_val_wpo) < 1):
        raise ValueError("val-windows-per-obs must be a positive integer")
    val_windows_per_obs: int | None = int(raw_val_wpo) if raw_val_wpo is not None else None

    raw_num_workers = getattr(args, "num_workers", None)
    if raw_num_workers is not None:
        resolve_specula_num_workers(raw_num_workers, "cpu")

    names = _validate_telemetry_names(getattr(args, "telemetry_source", []))
    psf_use_commands = _resolve_psf_use_commands(args)
    psf_head = _resolve_psf_head(args)
    overrides = {
        k: v
        for k, v in vars(args).items()
        if k
        in (
            "dim",
            "decoder_dim",
            "heads",
            "encoder_pairs",
            "phase_depth",
            "psf_depth",
            "frame_chunk",
            "otf_frame_chunk",
            "num_registers",
            "coherent_fourier_max_cycles",
            "zernike_max_order",
            "uncert_polar_rings",
        )
        and v is not None
    }
    if objective == "pretrain":
        for dec_only in (
            "decoder_dim",
            "phase_depth",
            "psf_depth",
            "psf_head",
            "otf_frame_chunk",
            "coherent_fourier_max_cycles",
            "zernike_max_order",
            "uncert_polar_rings",
        ):
            overrides.pop(dec_only, None)
        cfg = ExposureConfig(
            **overrides,
            encoder_attention=getattr(args, "encoder_attention", "interleaved"),
        )
    else:
        cfg = ExposureConfig(
            **overrides,
            encoder_attention=getattr(args, "encoder_attention", "interleaved"),
            psf_use_commands=psf_use_commands,
            psf_head=psf_head,
        )

    if objective == "pretrain":
        pitch_m = float(getattr(args, "subaperture_pitch_m", SUBARU_DIAMETER_M / 32.0))
        if not math.isfinite(pitch_m) or pitch_m <= 0.0:
            raise ValueError("subaperture-pitch-m must be positive")
        mask_fraction = float(getattr(args, "mask_fraction", 0.75))
        source_dropout = float(getattr(args, "source_dropout", 0.15))
        max_targets = int(getattr(args, "max_targets", 256))
        if max_targets < 1 or not (0.0 < mask_fraction < 1.0) or not (0.0 <= source_dropout <= 1.0):
            raise ValueError("Invalid pretrain mask-fraction, source-dropout, or max-targets")

        max_wind_mps = getattr(args, "max_wind_mps", None)
        train_records_pre = read_exposures(manifest_path, max_wind_mps)
        val_records_pre: list[tuple[ExposureLike, float]] | None = None
        if val_manifest_raw is not None:
            val_all = read_exposures(Path(val_manifest_raw), max_wind_mps)
            validate_disjoint_exposure_splits(train_records_pre, val_all)
            val_records_pre = subsample_validation_records(val_all, val_windows_per_obs)

        pupil = exposure_pupil(train_records_pre[0][0])
        scales = training_scales(
            train_records_pre,
            names,
            cfg.modes,
            cadence_s=cadence_s,
            delay_steps=command_delay_steps,
        )
        return {
            "objective": "pretrain",
            "cfg": cfg,
            "pupil": pupil,
            "names": names,
            "cadence_s": cadence_s,
            "command_delay_steps": command_delay_steps,
            "raw_num_workers": raw_num_workers,
            "records": train_records_pre,
            "val_records": val_records_pre,
            "scales": scales,
            "subaperture_pitch_m": pitch_m,
            "mask_fraction": mask_fraction,
            "source_dropout": source_dropout,
            "max_targets": max_targets,
            "term_keys": sorted({"spots", "dm", *names}),
        }

    # Supervised objective
    command_mode = str(getattr(args, "command_mode", "real")).strip().lower()
    if command_mode not in COMMAND_MODE_CHOICES:
        raise ValueError(f"Unsupported command-mode {command_mode!r}")
    psf_shape_loss = str(getattr(args, "psf_shape_loss", "hellinger")).strip().lower()
    if psf_shape_loss not in PSF_SHAPE_LOSS_CHOICES:
        raise ValueError(f"Unsupported psf-shape-loss {psf_shape_loss!r}")
    raw_phase_weight = getattr(args, "phase_weight", 1.0)
    raw_shape_weight = getattr(args, "shape_weight", 1.0)
    raw_flux_weight = getattr(args, "flux_weight", 1.0)
    raw_consistency_weight = getattr(args, "consistency_weight", 0.0)
    raw_veran_anchor = getattr(args, "veran_phase_anchor_weight", 0.0)
    raw_veran_fov = getattr(args, "veran_fov_smooth_weight", 0.0)
    if any(
        isinstance(v, bool)
        for v in (
            raw_phase_weight,
            raw_shape_weight,
            raw_flux_weight,
            raw_consistency_weight,
            raw_veran_anchor,
            raw_veran_fov,
        )
    ):
        raise ValueError("Supervised loss weights must be finite, nonnegative, and not all zero")
    phase_weight = float(raw_phase_weight)
    shape_weight = float(raw_shape_weight)
    flux_weight = float(raw_flux_weight)
    consistency_weight = float(raw_consistency_weight)
    veran_phase_anchor_weight = float(raw_veran_anchor)
    veran_fov_smooth_weight = float(raw_veran_fov)
    if (
        any(not math.isfinite(w) or w < 0.0 for w in (phase_weight, shape_weight, flux_weight, consistency_weight))
        or phase_weight + shape_weight + flux_weight + consistency_weight <= 0.0
    ):
        raise ValueError("Supervised loss weights must be finite, nonnegative, and not all zero")
    if not math.isfinite(veran_phase_anchor_weight) or veran_phase_anchor_weight < 0.0:
        raise ValueError("veran-phase-anchor-weight must be finite and nonnegative")
    if not math.isfinite(veran_fov_smooth_weight) or veran_fov_smooth_weight < 0.0:
        raise ValueError("veran-fov-smooth-weight must be finite and nonnegative")

    if canonical_vref_only:
        psf_shape_loss = "hellinger"
        phase_weight = 1.0
        shape_weight = 1.0
        flux_weight = 1.0
        consistency_weight = 0.0
        veran_phase_anchor_weight = 0.0
        veran_fov_smooth_weight = 0.0
        veran_parity_active = False
    else:
        veran_parity_active = (
            cfg.psf_head in ("veran_otf", "unified_otf")
            and phase_weight > 0.0
            and (veran_phase_anchor_weight > 0.0 or veran_fov_smooth_weight > 0.0)
        )

    encoder_lr_scale = float(getattr(args, "encoder_lr_scale", 1.0))
    if not math.isfinite(encoder_lr_scale) or encoder_lr_scale <= 0.0:
        raise ValueError("encoder-lr-scale must be positive")
    freeze_encoder_epochs = int(getattr(args, "freeze_encoder_epochs", 0))
    if freeze_encoder_epochs < 0:
        raise ValueError("freeze-encoder-epochs must be nonnegative")
    val_queries = _parse_val_queries_spec(getattr(args, "val_queries", 64))
    query_chunk = int(getattr(args, "query_chunk", 256))
    if query_chunk < 1:
        raise ValueError("query-chunk must be positive")

    train_records_sup = read_supervised_exposures(manifest_path, reject_long_psf=True)
    val_records_sup: list[ExposureLike] | None = None
    if val_manifest_raw is not None:
        val_all_sup = read_supervised_exposures(Path(val_manifest_raw), reject_long_psf=True)
        validate_disjoint_exposure_splits(train_records_sup, val_all_sup)
        val_records_sup = subsample_validation_records(val_all_sup, val_windows_per_obs)

    pupil = exposure_pupil(train_records_sup[0])
    if val_records_sup is not None:
        v_ids, v_xy = exposure_field_catalog(val_records_sup[0])
        select_stratified_field_indices(v_ids, v_xy, val_queries)

    pretrained_arg = getattr(args, "pretrained_encoder", None)
    pretrained_encoder_state: dict[str, Any] | None = None
    if pretrained_arg is not None:
        pretrained_path = Path(pretrained_arg)
        pre_saved = torch.load(pretrained_path, map_location="cpu", weights_only=True)
        if not isinstance(pre_saved, dict) or "encoder" not in pre_saved or "settings" not in pre_saved:
            raise ValueError(f"Checkpoint {pretrained_path} does not contain 'encoder' and 'settings'")
        pre_pupil = (
            pre_saved["pretrainer"]["registered_pupil"]
            if "pretrainer" in pre_saved and "registered_pupil" in pre_saved["pretrainer"]
            else pre_saved.get("registered_pupil", pre_saved.get("model", {}).get("pupil"))
        )
        if pre_pupil is None or not torch.equal(pre_pupil.cpu(), torch.as_tensor(pupil, dtype=torch.float32)):
            raise ValueError("Pretrained encoder pupil does not match training manifest pupil")
        pre_features = {
            str(k): int(v) for k, v in dict(pre_saved["settings"].get("telemetry_features", {})).items()
        }
        if sorted(pre_features) != names:
            raise ValueError(
                f"Pretrained encoder telemetry sources {sorted(pre_features)} differ from requested {names}"
            )
        telemetry_features = pre_features
        training_scales(
            train_records_sup,
            [],
            cfg.modes,
            cadence_s=cadence_s,
            delay_steps=command_delay_steps,
        )
        curr_contract = _shared_encoder_contract(
            {
                "config": asdict(cfg),
                "cadence_s": cadence_s,
                "command_delay_steps": command_delay_steps,
                "telemetry_features": telemetry_features,
            }
        )
        if _shared_encoder_contract(pre_saved["settings"]) != curr_contract:
            raise ValueError(
                "Pretrained encoder configuration, cadence, or command delay differs from requested settings"
            )
        encoder_sd = dict(pre_saved["encoder"])
        encoder_sd.setdefault("spatial.command_scale", torch.ones(cfg.modes, dtype=torch.float32))
        pretrained_encoder_state = encoder_sd
        adapter_scales: dict[str, torch.Tensor | float] = {name: 1.0 for name in names}
        dm_command_scale: torch.Tensor | float = 1.0
    else:
        scales_sup = training_scales(
            train_records_sup,
            names,
            cfg.modes,
            cadence_s=cadence_s,
            delay_steps=command_delay_steps,
        )
        telemetry_features = {name: int(len(scales_sup[name])) for name in names}
        adapter_scales = {name: scales_sup[name] for name in names}
        dm_command_scale = 1.0 if command_mode == "zero" else scales_sup["dm"]

    if val_records_sup is not None:
        training_scales(
            val_records_sup,
            [],
            cfg.modes,
            cadence_s=cadence_s,
            delay_steps=command_delay_steps,
        )
    phase_rms = training_phase_rms(train_records_sup, pupil)
    if canonical_vref_only:
        term_keys_sup = ["phase", "shape", "flux"]
    else:
        term_keys_sup = ["phase", "shape", "flux"]
        if consistency_weight > 0.0:
            term_keys_sup.append("consistency")
        if veran_parity_active and veran_phase_anchor_weight > 0.0:
            term_keys_sup.append("veran_phase_anchor")
        if veran_parity_active and veran_fov_smooth_weight > 0.0:
            term_keys_sup.append("veran_fov_smooth")

    return {
        "objective": "supervised",
        "cfg": cfg,
        "pupil": pupil,
        "names": names,
        "cadence_s": cadence_s,
        "command_delay_steps": command_delay_steps,
        "raw_num_workers": raw_num_workers,
        "records": train_records_sup,
        "val_records": val_records_sup,
        "telemetry_features": telemetry_features,
        "adapter_scales": adapter_scales,
        "command_scale": dm_command_scale,
        "pretrained_encoder_state": pretrained_encoder_state,
        "phase_rms": phase_rms,
        "command_mode": command_mode,
        "psf_shape_loss": psf_shape_loss,
        "phase_weight": phase_weight,
        "shape_weight": shape_weight,
        "flux_weight": flux_weight,
        "consistency_weight": consistency_weight,
        "veran_phase_anchor_weight": veran_phase_anchor_weight,
        "veran_fov_smooth_weight": veran_fov_smooth_weight,
        "veran_parity_active": veran_parity_active,
        "encoder_lr_scale": encoder_lr_scale,
        "freeze_encoder_epochs": freeze_encoder_epochs,
        "val_queries": val_queries,
        "query_chunk": query_chunk,
        "term_keys": term_keys_sup,
    }


def _instantiate_sweep_model_and_optimizers(
    ctx: dict[str, Any],
    *,
    seed: int,
    lr: float,
    beta1: float,
    muon_momentum: float,
    weight_decay: float,
    device: torch.device,
    distributed: bool,
    local_rank: int,
) -> tuple[torch.nn.Module, torch.nn.Module, torch.optim.Optimizer, torch.optim.Optimizer]:
    torch.manual_seed(int(seed))
    cfg: ExposureConfig = ctx["cfg"]
    pupil: np.ndarray = ctx["pupil"]
    names: list[str] = ctx["names"]

    if ctx["objective"] == "pretrain":
        scales = ctx["scales"]
        adapters = {
            name: TelemetryAdapter(len(scales[name]), cfg.dim, target_scale=scales[name])
            for name in names
        }
        science = PSFReconstructionTransformer(
            pupil,
            cfg,
            telemetry_adapters=adapters,
            command_scale=scales["dm"],
        )
        base_model: torch.nn.Module = TubeMaskPretrainer(science, command_scale=scales["dm"]).to(device).train()
        del science
        forward_model: torch.nn.Module = base_model
        if distributed:
            if device.type == "cuda":
                forward_model = DDP(
                    base_model,
                    device_ids=[local_rank],
                    output_device=local_rank,
                    find_unused_parameters=True,
                )
            else:
                forward_model = DDP(base_model, find_unused_parameters=True)
        muon, adamw = build_pretrainer_optimizers(
            base_model,
            lr=lr,
            momentum=muon_momentum,
            betas=(beta1, 0.95),
            weight_decay=weight_decay,
        )
        return base_model, forward_model, muon, adamw

    telemetry_features = ctx["telemetry_features"]
    adapter_scales = ctx["adapter_scales"]
    adapters_sup = {
        name: TelemetryAdapter(telemetry_features[name], cfg.dim, target_scale=adapter_scales[name])
        for name in names
    }
    sup_model = PSFReconstructionTransformer(
        pupil,
        cfg,
        telemetry_adapters=adapters_sup,
        command_scale=ctx["command_scale"],
    )
    if ctx["pretrained_encoder_state"] is not None:
        sup_model.encoder.load_state_dict(ctx["pretrained_encoder_state"], strict=True)
    sup_model = sup_model.to(device).train()
    need_unused = (
        bool(names)
        or ctx["phase_weight"] == 0.0
        or (
            ctx["shape_weight"] == 0.0
            and ctx["flux_weight"] == 0.0
            and ctx["consistency_weight"] == 0.0
        )
    )
    fwd_sup: torch.nn.Module = sup_model
    if distributed:
        if device.type == "cuda":
            fwd_sup = DDP(
                sup_model,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=need_unused,
            )
        else:
            fwd_sup = DDP(sup_model, find_unused_parameters=need_unused)
    muon_s, adamw_s = build_exposure_optimizers(
        sup_model,
        lr=lr,
        momentum=muon_momentum,
        betas=(beta1, 0.95),
        weight_decay=weight_decay,
        encoder_lr_scale=ctx["encoder_lr_scale"],
    )
    return sup_model, fwd_sup, muon_s, adamw_s


class _EpochCyclingWindowStream:
    """Deterministic multi-epoch microstep stream matching run_psfr_{pretrain,train} per-epoch shuffles."""

    def __init__(
        self,
        ctx: dict[str, Any],
        *,
        seed: int,
        rank: int,
        world_size: int,
        device: torch.device,
    ) -> None:
        self.ctx = ctx
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.device = device
        self.epoch = -1
        self._loader: Any = None
        self._iter: Any = None

    def _advance_epoch(self) -> None:
        self.close()
        self.epoch += 1
        records = self.ctx["records"]
        steps_per_epoch = math.ceil(len(records) / self.world_size)
        order = torch.randperm(
            len(records),
            generator=torch.Generator().manual_seed(self.seed + self.epoch),
        ).tolist()
        if self.world_size > 1:
            padded_len = steps_per_epoch * self.world_size
            padded_order = (order * math.ceil(padded_len / len(order)))[:padded_len]
            rank_indices = padded_order[self.rank :: self.world_size]
        else:
            rank_indices = order

        cfg: ExposureConfig = self.ctx["cfg"]
        if self.ctx["objective"] == "pretrain":
            ds: torch.utils.data.Dataset[dict[str, Any]] = SpeculaPretrainDataset(
                records,
                self.ctx["pupil"],
                self.ctx["names"],
                cfg.modes,
                command_tokens=cfg.command_tokens,
                patch_grid=cfg.patch_grid,
                subaperture_pitch_m=self.ctx["subaperture_pitch_m"],
                cadence_s=self.ctx["cadence_s"],
                command_delay_steps=self.ctx["command_delay_steps"],
                mask_fraction=self.ctx["mask_fraction"],
                source_dropout=self.ctx["source_dropout"],
                max_targets=self.ctx["max_targets"],
                seed=self.seed,
                epoch=self.epoch,
                indices=rank_indices,
            )
        else:
            ds = SpeculaSupervisedDataset(
                records,
                self.ctx["pupil"],
                self.ctx["names"],
                cfg.modes,
                cadence_s=self.ctx["cadence_s"],
                command_delay_steps=self.ctx["command_delay_steps"],
                command_mode=self.ctx["command_mode"],
                num_fields=16,
                seed=self.seed,
                epoch=self.epoch,
                indices=rank_indices,
            )
        self._loader = build_specula_dataloader(
            ds,
            num_workers=self.ctx["raw_num_workers"],
            device=self.device,
        )
        self._iter = iter(self._loader)

    def next_microbatch(self) -> tuple[dict[str, Any], int]:
        if self._iter is None:
            self._advance_epoch()
        try:
            item = next(self._iter)
        except StopIteration:
            self._advance_epoch()
            item = next(self._iter)
        return item, self.epoch

    def close(self) -> None:
        self._iter = None
        self._loader = None


def _run_accumulated_step(
    ctx: dict[str, Any],
    stream: _EpochCyclingWindowStream,
    base_model: torch.nn.Module,
    forward_model: torch.nn.Module,
    muon: torch.optim.Optimizer,
    adamw: torch.optim.Optimizer,
    *,
    lr: float,
    grad_accum: int,
    clip_grad: float,
    use_bf16: bool,
    device: torch.device,
    distributed: bool,
    world_size: int,
) -> dict[str, Any]:
    zero_optimizers(muon, adamw)
    set_all_lrs(lr, muon, adamw)

    nb = device.type == "cuda"
    term_totals: Counter[str] = Counter()
    term_counts: Counter[str] = Counter()
    micro_loss_sum = 0.0
    local_nonfinite = False
    active_epoch = max(0, stream.epoch)

    for micro_idx in range(grad_accum):
        is_last = micro_idx == grad_accum - 1
        sync_ctx = (
            forward_model.no_sync()
            if (isinstance(forward_model, DDP) and not is_last)
            else nullcontext()
        )
        batch_item, item_epoch = stream.next_microbatch()
        active_epoch = item_epoch
        frames = batch_item["frames"].to(device, non_blocking=nb)
        commands = batch_item["commands"].to(device, non_blocking=nb)
        telemetry = _move_telemetry_to_device(batch_item["telemetry"], device)

        with sync_ctx:
            if ctx["objective"] == "pretrain":
                speed = float(batch_item["max_wind_mps"])
                with _sdpa_backend_context(device), torch.autocast(
                    device.type, dtype=torch.bfloat16, enabled=use_bf16
                ):
                    result = forward_model(
                        frames,
                        speed,
                        dm_commands=commands,
                        telemetry=telemetry,
                        source_dropout=ctx["source_dropout"],
                        subaperture_pitch_m=ctx["subaperture_pitch_m"],
                        cadence_s=ctx["cadence_s"],
                        mask_fraction=ctx["mask_fraction"],
                        max_targets=ctx["max_targets"],
                        precomputed_mask=batch_item["mask"],
                    )
                micro_loss = result["loss"]
                for k_name, v_tensor in result["losses"].items():
                    vf = float(v_tensor.detach().float().item())
                    if math.isfinite(vf):
                        term_totals[k_name] += vf
                        term_counts[k_name] += 1
                    else:
                        local_nonfinite = True
            else:
                target_phase = batch_item["target_phase"].to(device, non_blocking=nb)
                queries = batch_item["queries"].to(device, non_blocking=nb)
                target_stamps = batch_item["target_stamps"].to(device, non_blocking=nb)
                veran_parity_active = bool(ctx.get("veran_parity_active", False))
                with _sdpa_backend_context(device), torch.autocast(
                    device.type, dtype=torch.bfloat16, enabled=use_bf16
                ):
                    if veran_parity_active:
                        outputs = forward_model(
                            frames,
                            commands,
                            queries,
                            telemetry=telemetry,
                            return_veran_parity_aux=True,
                        )
                    else:
                        outputs = forward_model(frames, commands, queries, telemetry=telemetry)
                assert isinstance(base_model, PSFReconstructionTransformer)
                l_phase, l_shape, l_flux = supervised_losses(
                    outputs,
                    target_phase,
                    target_stamps,
                    base_model.pupil,
                    phase_rms=ctx["phase_rms"],
                    shape_loss=ctx["psf_shape_loss"],
                )
                micro_loss = (
                    ctx["phase_weight"] * l_phase
                    + ctx["shape_weight"] * l_shape
                    + ctx["flux_weight"] * l_flux
                )
                for k_name, v_tensor in (("phase", l_phase), ("shape", l_shape), ("flux", l_flux)):
                    vf = float(v_tensor.detach().float().item())
                    if math.isfinite(vf):
                        term_totals[k_name] += vf
                        term_counts[k_name] += 1
                    else:
                        local_nonfinite = True
                if veran_parity_active:
                    l_anchor, l_fov_smooth = veran_parity_regularizers(
                        outputs.get("veran_parity_aux"),
                        target_phase,
                        base_model.pupil,
                        phase_rms=ctx["phase_rms"],
                    )
                    anchor_w = float(ctx.get("veran_phase_anchor_weight", 0.0))
                    fov_w = float(ctx.get("veran_fov_smooth_weight", 0.0))
                    if anchor_w > 0.0:
                        micro_loss = micro_loss + anchor_w * l_anchor
                        af = float(l_anchor.detach().float().item())
                        if math.isfinite(af):
                            term_totals["veran_phase_anchor"] += af
                            term_counts["veran_phase_anchor"] += 1
                        else:
                            local_nonfinite = True
                    if fov_w > 0.0:
                        micro_loss = micro_loss + fov_w * l_fov_smooth
                        ff = float(l_fov_smooth.detach().float().item())
                        if math.isfinite(ff):
                            term_totals["veran_fov_smooth"] += ff
                            term_counts["veran_fov_smooth"] += 1
                        else:
                            local_nonfinite = True
                if ctx["consistency_weight"] > 0.0:
                    l_cons = base_model.on_axis_consistency(
                        outputs,
                        queries,
                        detach_propagated=True,
                        shape_loss=ctx["psf_shape_loss"],
                    )
                    micro_loss = micro_loss + ctx["consistency_weight"] * l_cons
                    cf = float(l_cons.detach().float().item())
                    if math.isfinite(cf):
                        term_totals["consistency"] += cf
                        term_counts["consistency"] += 1
                    else:
                        local_nonfinite = True

            (micro_loss / float(grad_accum)).backward()
            ml_val = float(micro_loss.detach().float().item())
            if not math.isfinite(ml_val):
                local_nonfinite = True
            else:
                micro_loss_sum += ml_val / float(grad_accum)

    if ctx["objective"] == "supervised" and active_epoch < int(ctx["freeze_encoder_epochs"]):
        freeze_encoder_for_step(base_model)

    muon_norm = math.nan
    adamw_norm = math.nan
    if not local_nonfinite:
        try:
            muon_norm, adamw_norm = clip_psfr_grad_norms(muon, adamw, max_norm=clip_grad)
        except RuntimeError:
            local_nonfinite = True

    any_nonfinite = _sync_flag_max(local_nonfinite, device, distributed)
    if any_nonfinite:
        zero_optimizers(muon, adamw)
        return {
            "diverged": True,
            "train_loss": math.nan,
            "term_losses": {},
            "muon_grad_norm": muon_norm,
            "adamw_grad_norm": adamw_norm,
        }

    muon.step()
    adamw.step()

    raw_loss = _reduce_scalar_mean(micro_loss_sum, device, distributed, world_size)
    reduced_terms = _reduce_source_counters(
        term_totals, term_counts, ctx["term_keys"], device, distributed
    )
    term_means = {k: float(s / c) for k, (s, c) in reduced_terms.items() if c > 0}
    return {
        "diverged": not math.isfinite(raw_loss),
        "train_loss": raw_loss,
        "term_losses": term_means,
        "muon_grad_norm": float(muon_norm),
        "adamw_grad_norm": float(adamw_norm),
    }


def _evaluate_sweep_validation(
    ctx: dict[str, Any],
    base_model: torch.nn.Module,
    *,
    seed: int,
    use_bf16: bool,
    device: torch.device,
    rank: int,
    world_size: int,
    distributed: bool,
) -> float | None:
    val_records = ctx["val_records"]
    if val_records is None:
        return None
    cfg: ExposureConfig = ctx["cfg"]
    if ctx["objective"] == "pretrain":
        assert isinstance(base_model, TubeMaskPretrainer)
        _, mean_val = _evaluate_pretrain_validation(
            base_model,
            val_records,
            ctx["pupil"],
            ctx["names"],
            cfg.modes,
            subaperture_pitch_m=ctx["subaperture_pitch_m"],
            cadence_s=ctx["cadence_s"],
            command_delay_steps=ctx["command_delay_steps"],
            mask_fraction=ctx["mask_fraction"],
            source_dropout=ctx["source_dropout"],
            max_targets=ctx["max_targets"],
            seed=seed,
            device=device,
            use_bf16=use_bf16,
            rank=rank,
            world_size=world_size,
            distributed=distributed,
        )
        return float(mean_val)

    assert isinstance(base_model, PSFReconstructionTransformer)
    _, v_ref = _evaluate_supervised_validation(
        base_model,
        val_records,
        ctx["pupil"],
        ctx["names"],
        cfg.modes,
        cadence_s=ctx["cadence_s"],
        command_delay_steps=ctx["command_delay_steps"],
        command_mode=ctx["command_mode"],
        phase_rms=ctx["phase_rms"],
        val_queries=ctx["val_queries"],
        query_chunk=ctx["query_chunk"],
        device=device,
        use_bf16=use_bf16,
        rank=rank,
        world_size=world_size,
        distributed=distributed,
    )
    return float(v_ref)


def _recompute_psfr_lr_range_csv(
    args: Any,
    *,
    beta: float,
    tb_logdir: Any,
) -> dict[str, Any]:
    if getattr(args, "manifest", None) is not None:
        raise ValueError("psfr lr-range --recompute-only cannot be combined with a training manifest")

    outdir = Path(getattr(args, "outdir", "psfr_sweep"))
    csv_name = str(getattr(args, "lr_log_csv", "psfr_lr_range.csv"))
    json_name = str(getattr(args, "lr_suggestion_json", "psfr_lr_suggestion.json"))
    csv_path = outdir / csv_name
    json_path = outdir / json_name
    if not csv_path.is_file():
        raise ValueError(f"Could not find LR-range CSV at {csv_path}")

    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        raw_rows = list(reader)

    required_cols = {"step", "lr", "train_loss", "smooth_train_loss"}
    missing_cols = sorted(required_cols - set(fieldnames))
    if missing_cols:
        raise ValueError(f"LR-range CSV {csv_path} is missing required columns: {missing_cols}")

    existing_json: dict[str, Any] | None = None
    if json_path.is_file():
        try:
            loaded_json = json.loads(json_path.read_text(encoding="utf-8"))
            if isinstance(loaded_json, dict):
                existing_json = loaded_json
        except (OSError, ValueError):
            existing_json = None

    if hasattr(args, "_objective_explicit"):
        objective_explicit = bool(getattr(args, "_objective_explicit"))
    else:
        objective_explicit = hasattr(args, "objective") and getattr(args, "objective") is not None

    if objective_explicit:
        resolved_objective = str(getattr(args, "objective")).strip().lower()
        if resolved_objective not in PSFR_SWEEP_OBJECTIVES:
            raise ValueError(
                f"Unsupported objective {resolved_objective!r}; expected one of {PSFR_SWEEP_OBJECTIVES}"
            )
    elif (
        existing_json is not None
        and isinstance(existing_json.get("objective"), str)
        and existing_json["objective"].strip().lower() in PSFR_SWEEP_OBJECTIVES
    ):
        resolved_objective = existing_json["objective"].strip().lower()
    elif "spots_loss" in fieldnames or "dm_loss" in fieldnames:
        resolved_objective = "pretrain"
    else:
        resolved_objective = "supervised"

    avg_loss = 0.0
    finite_count = 0
    valid_count = 0
    first_valid_lr: float | None = None
    updated_rows: list[dict[str, Any]] = []
    for row in raw_rows:
        out_row: dict[str, Any] = {col: row.get(col, "") for col in fieldnames}
        lr_val = _parse_optional_finite_float(out_row.get("lr"))
        raw_loss = _parse_optional_finite_float(out_row.get("train_loss"))
        if raw_loss is not None:
            finite_count += 1
            avg_loss = beta * avg_loss + (1.0 - beta) * raw_loss
            smooth = avg_loss / (1.0 - beta**finite_count)
            out_row["smooth_train_loss"] = float(smooth)
            if lr_val is not None and lr_val > 0.0:
                valid_count += 1
                if first_valid_lr is None:
                    first_valid_lr = lr_val
        elif lr_val is not None and lr_val > 0.0:
            if _parse_optional_finite_float(out_row.get("smooth_train_loss")) is not None:
                valid_count += 1
                if first_valid_lr is None:
                    first_valid_lr = lr_val
        updated_rows.append(out_row)

    if existing_json is not None and isinstance(existing_json.get("diverged"), bool):
        resolved_diverged = bool(existing_json["diverged"])
    else:
        resolved_diverged = valid_count == 0

    raw_lr_min = float(getattr(args, "lr_min", 1e-6))
    if not (math.isfinite(raw_lr_min) and raw_lr_min > 0.0):
        raise ValueError("Expected finite lr-min > 0")
    lr_min_fb = first_valid_lr if first_valid_lr is not None else raw_lr_min

    suggestion = _suggest_psfr_lr_window(
        updated_rows,
        lr_min=lr_min_fb,
        objective=resolved_objective,
        diverged=resolved_diverged,
    )
    _atomic_write_csv(updated_rows, fieldnames, csv_path)
    _atomic_write_json(suggestion, json_path)

    if tb_logdir is not None:
        tb_writer = create_psfr_summary_writer(tb_logdir, is_rank_zero=True)
        if tb_writer is not None:
            try:
                summary_step = 0
                if updated_rows:
                    parsed_step = _parse_optional_finite_float(updated_rows[-1].get("step"))
                    if parsed_step is not None:
                        summary_step = int(parsed_step)
                tb_writer.add_scalar(
                    "lr_range/suggested_lr_low",
                    float(suggestion["lr_low"]),
                    global_step=summary_step,
                )
                tb_writer.add_scalar(
                    "lr_range/suggested_lr_high",
                    float(suggestion["lr_high"]),
                    global_step=summary_step,
                )
                tb_writer.add_scalar(
                    "lr_range/anchor_lr",
                    float(suggestion["anchor_lr"]),
                    global_step=summary_step,
                )
                tb_writer.add_scalar(
                    "lr_range/diverged",
                    float(1.0 if suggestion.get("diverged", False) else 0.0),
                    global_step=summary_step,
                )
                tb_writer.add_text(
                    "lr_range/suggestion",
                    json.dumps(suggestion, sort_keys=True),
                    global_step=summary_step,
                )
                tb_writer.flush()
            finally:
                tb_writer.close()

    print(
        f"Recomputed PSFR LR-range CSV at {csv_path} and suggestion JSON at {json_path} "
        f"(lr_low={suggestion['lr_low']:.3e}, lr_high={suggestion['lr_high']:.3e})",
        flush=True,
    )
    return {
        "objective": resolved_objective,
        "csv_path": str(csv_path),
        "suggestion_path": str(json_path),
        "records": updated_rows,
        "suggestion": suggestion,
    }


def run_psfr_lr_range(args: Any) -> dict[str, Any]:
    """Run an exponential LR-range sweep (or CPU ``--recompute-only`` CSV refresh) for closed-loop PSFR."""
    raw_beta = getattr(args, "lr_beta", 0.90)
    beta = float(raw_beta)
    if isinstance(raw_beta, bool) or not math.isfinite(beta) or not (0.0 < beta < 1.0):
        raise ValueError("lr-beta must be in (0, 1)")

    tb_logdir = getattr(args, "tb_logdir", None)
    if tb_logdir is not None:
        if not str(os.fspath(tb_logdir)).strip():
            raise ValueError("tb-logdir must be a non-empty path")
        ensure_tensorboard_available()

    if bool(getattr(args, "recompute_only", False)):
        return _recompute_psfr_lr_range_csv(args, beta=beta, tb_logdir=tb_logdir)

    objective = str(getattr(args, "objective", "supervised")).strip().lower()
    if objective not in PSFR_SWEEP_OBJECTIVES:
        raise ValueError(f"Unsupported objective {objective!r}; expected one of {PSFR_SWEEP_OBJECTIVES}")

    lr_min = float(getattr(args, "lr_min", 1e-6))
    lr_max = float(getattr(args, "lr_max", 3e-2))
    lr_test_steps = int(getattr(args, "lr_test_steps", 200))
    diverge_factor = float(getattr(args, "diverge_factor", 4.0))
    val_every = int(getattr(args, "val_every", 0))
    weight_decay = float(getattr(args, "weight_decay", 0.05))
    beta1 = float(getattr(args, "beta1", 0.9))
    muon_momentum = float(getattr(args, "muon_momentum", 0.95))
    clip_grad = float(getattr(args, "clip_grad", 1.0))
    raw_grad_accum = getattr(args, "grad_accum", None)
    seed = int(getattr(args, "seed", 19))

    if not (math.isfinite(lr_min) and math.isfinite(lr_max) and 0.0 < lr_min <= lr_max):
        raise ValueError("Expected finite 0 < lr-min <= lr-max")
    if isinstance(getattr(args, "lr_test_steps", 200), bool) or lr_test_steps < 1:
        raise ValueError("lr-test-steps must be positive")
    if not math.isfinite(diverge_factor) or diverge_factor <= 1.0:
        raise ValueError("diverge-factor must be > 1.0")
    if val_every < 0:
        raise ValueError("val-every must be nonnegative")
    if not math.isfinite(weight_decay) or weight_decay < 0.0:
        raise ValueError("weight-decay must be nonnegative")
    if not math.isfinite(clip_grad) or clip_grad < 0.0:
        raise ValueError("clip-grad must be nonnegative")
    if raw_grad_accum is not None and (isinstance(raw_grad_accum, bool) or int(raw_grad_accum) < 1):
        raise ValueError("grad-accum must be positive")

    ctx = _prepare_closedloop_context(args, objective, require_val=False, canonical_vref_only=True)
    outdir = Path(getattr(args, "outdir", "psfr_sweep"))
    csv_name = str(getattr(args, "lr_log_csv", "psfr_lr_range.csv"))
    json_name = str(getattr(args, "lr_suggestion_json", "psfr_lr_suggestion.json"))
    csv_path = outdir / csv_name
    json_path = outdir / json_name

    distributed, rank, local_rank, world_size, device = setup_distributed(getattr(args, "device", "auto"))
    main_process = is_main_process(rank)
    tb_writer: Any = None
    try:
        if device.type == "mps":
            check_mps_bf16()
        use_bf16 = device.type == "mps" or (
            device.type == "cuda" and torch.cuda.is_bf16_supported()
        )
        grad_accum = (
            int(raw_grad_accum)
            if raw_grad_accum is not None
            else max(1, math.ceil(16 / world_size))
        )

        base_model, forward_model, muon, adamw = _instantiate_sweep_model_and_optimizers(
            ctx,
            seed=seed,
            lr=lr_min,
            beta1=beta1,
            muon_momentum=muon_momentum,
            weight_decay=weight_decay,
            device=device,
            distributed=distributed,
            local_rank=local_rank,
        )
        stream = _EpochCyclingWindowStream(
            ctx,
            seed=seed,
            rank=rank,
            world_size=world_size,
            device=device,
        )

        term_cols = [f"{k}_loss" for k in ctx["term_keys"]]
        fieldnames = [
            "step",
            "lr",
            "train_loss",
            "smooth_train_loss",
            *term_cols,
            "muon_grad_norm",
            "adamw_grad_norm",
            "val_loss",
        ]

        avg_loss = 0.0
        best_smooth = math.inf
        diverged = False
        records: list[dict[str, Any]] = []
        min_diverge_step = min(10, max(1, lr_test_steps // 4))
        tb_writer = create_psfr_summary_writer(tb_logdir, is_rank_zero=main_process)

        try:
            for step in range(lr_test_steps):
                lr = exp_lr(step, lr_test_steps, lr_min, lr_max)
                step_out = _run_accumulated_step(
                    ctx,
                    stream,
                    base_model,
                    forward_model,
                    muon,
                    adamw,
                    lr=lr,
                    grad_accum=grad_accum,
                    clip_grad=clip_grad,
                    use_bf16=use_bf16,
                    device=device,
                    distributed=distributed,
                    world_size=world_size,
                )
                if step_out["diverged"]:
                    diverged = True
                    if tb_writer is not None and _is_tb_finite_f32(lr):
                        tb_writer.add_scalar("lr_range/lr", float(lr), global_step=step)
                    if main_process:
                        print(
                            f"Stopping psfr lr-range at step={step} (lr={lr:.3e}): non-finite loss or gradient norm.",
                            flush=True,
                        )
                    break

                raw_loss = float(step_out["train_loss"])
                avg_loss = beta * avg_loss + (1.0 - beta) * raw_loss
                smooth = avg_loss / (1.0 - beta ** (step + 1))
                best_smooth = min(best_smooth, smooth)

                val_loss: float | None = None
                if ctx["val_records"] is not None and val_every > 0 and (
                    step % val_every == 0 or step == lr_test_steps - 1
                ):
                    val_loss = _evaluate_sweep_validation(
                        ctx,
                        base_model,
                        seed=seed,
                        use_bf16=use_bf16,
                        device=device,
                        rank=rank,
                        world_size=world_size,
                        distributed=distributed,
                    )

                row: dict[str, Any] = {
                    "step": step,
                    "lr": lr,
                    "train_loss": raw_loss,
                    "smooth_train_loss": smooth,
                    "muon_grad_norm": step_out["muon_grad_norm"],
                    "adamw_grad_norm": step_out["adamw_grad_norm"],
                    "val_loss": val_loss,
                }
                for k_term in ctx["term_keys"]:
                    row[f"{k_term}_loss"] = step_out["term_losses"].get(k_term)
                records.append(row)

                if tb_writer is not None:
                    if _is_tb_finite_f32(lr):
                        tb_writer.add_scalar("lr_range/lr", float(lr), global_step=step)
                    if _is_tb_finite_f32(raw_loss):
                        tb_writer.add_scalar("lr_range/raw_train_loss", float(raw_loss), global_step=step)
                    if _is_tb_finite_f32(smooth):
                        tb_writer.add_scalar("lr_range/smooth_train_loss", float(smooth), global_step=step)
                    for k_term in ctx["term_keys"]:
                        term_v = step_out["term_losses"].get(k_term)
                        if _is_tb_finite_f32(term_v):
                            assert term_v is not None
                            tb_writer.add_scalar(f"lr_range/loss_{k_term}", float(term_v), global_step=step)
                    if _is_tb_finite_f32(step_out["muon_grad_norm"]):
                        tb_writer.add_scalar(
                            "lr_range/muon_grad_norm",
                            float(step_out["muon_grad_norm"]),
                            global_step=step,
                        )
                    if _is_tb_finite_f32(step_out["adamw_grad_norm"]):
                        tb_writer.add_scalar(
                            "lr_range/adamw_grad_norm",
                            float(step_out["adamw_grad_norm"]),
                            global_step=step,
                        )
                    if _is_tb_finite_f32(val_loss):
                        assert val_loss is not None
                        tb_writer.add_scalar("lr_range/val_loss", float(val_loss), global_step=step)

                stop_spike = (not math.isfinite(smooth)) or (
                    step >= min_diverge_step and smooth > diverge_factor * best_smooth
                )
                if _sync_flag_max(stop_spike, device, distributed):
                    diverged = True
                    if main_process:
                        print(
                            f"Stopping psfr lr-range at step={step} (lr={lr:.3e}): smoothed loss diverged.",
                            flush=True,
                        )
                    break
        finally:
            stream.close()

        suggestion = _suggest_psfr_lr_window(
            records,
            lr_min=lr_min,
            objective=objective,
            diverged=diverged,
        )
        if main_process:
            _atomic_write_csv(records, fieldnames, csv_path)
            _atomic_write_json(suggestion, json_path)
            if tb_writer is not None:
                summary_step = int(records[-1]["step"]) if records else 0
                tb_writer.add_scalar(
                    "lr_range/suggested_lr_low",
                    float(suggestion["lr_low"]),
                    global_step=summary_step,
                )
                tb_writer.add_scalar(
                    "lr_range/suggested_lr_high",
                    float(suggestion["lr_high"]),
                    global_step=summary_step,
                )
                tb_writer.add_scalar(
                    "lr_range/anchor_lr",
                    float(suggestion["anchor_lr"]),
                    global_step=summary_step,
                )
                tb_writer.add_scalar(
                    "lr_range/diverged",
                    float(1.0 if suggestion.get("diverged", False) else 0.0),
                    global_step=summary_step,
                )
                tb_writer.add_text(
                    "lr_range/suggestion",
                    json.dumps(suggestion, sort_keys=True),
                    global_step=summary_step,
                )
                tb_writer.flush()
            print(
                f"Saved PSFR LR-range CSV to {csv_path} and suggestion JSON to {json_path} "
                f"(lr_low={suggestion['lr_low']:.3e}, lr_high={suggestion['lr_high']:.3e})",
                flush=True,
            )
        if distributed:
            dist.barrier()

        return {
            "objective": objective,
            "csv_path": str(csv_path),
            "suggestion_path": str(json_path),
            "records": records,
            "suggestion": suggestion,
        }
    finally:
        if tb_writer is not None:
            try:
                tb_writer.flush()
            finally:
                tb_writer.close()
        cleanup_distributed(distributed)


def _rank_sobol_summaries(summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        summaries,
        key=lambda row: (
            1 if row.get("diverged", False) else 0,
            math.inf
            if row.get("val_loss") is None or not math.isfinite(float(row["val_loss"]))
            else float(row["val_loss"]),
            int(row["trial"]),
        ),
    )


def _aggregate_sobol_trial_jsons(outdir: Path, summary_csv_name: str) -> list[dict[str, Any]]:
    trials_dir = outdir / "trials"
    if not trials_dir.is_dir():
        raise ValueError(f"No trials directory found at {trials_dir}")
    trial_files = sorted(trials_dir.glob("trial_*.json"))
    if not trial_files:
        raise ValueError(f"No trial_*.json files found under {trials_dir}")

    loaded = [json.loads(p.read_text(encoding="utf-8")) for p in trial_files]
    ranked = _rank_sobol_summaries(loaded)
    fieldnames = [
        "trial",
        "objective",
        "lr",
        "beta1",
        "muon_momentum",
        "weight_decay",
        "steps_completed",
        "diverged",
        "train_loss_ema",
        "val_loss",
    ]
    summary_rows = [{k: row.get(k) for k in fieldnames} for row in ranked]
    _atomic_write_csv(summary_rows, fieldnames, outdir / summary_csv_name)
    return ranked


def run_psfr_sobol_sweep(args: Any) -> list[dict[str, Any]]:
    """Run 3D scrambled Sobol ``(lr, beta1, weight_decay)`` trials for closed-loop PSFR (single-trial or all-trials)."""
    outdir = Path(getattr(args, "outdir", "psfr_sweep"))
    summary_csv_name = str(getattr(args, "qr_log_csv", "psfr_sobol_summary.csv"))
    tb_logdir = getattr(args, "tb_logdir", None)
    if tb_logdir is not None:
        if not str(os.fspath(tb_logdir)).strip():
            raise ValueError("tb-logdir must be a non-empty path")
        ensure_tensorboard_available()

    if bool(getattr(args, "aggregate_only", False)):
        if getattr(args, "trial_index", None) is not None:
            raise ValueError("--aggregate-only and --trial-index are mutually exclusive")
        return _aggregate_sobol_trial_jsons(outdir, summary_csv_name)

    objective = str(getattr(args, "objective", "supervised")).strip().lower()
    if objective not in PSFR_SWEEP_OBJECTIVES:
        raise ValueError(f"Unsupported objective {objective!r}; expected one of {PSFR_SWEEP_OBJECTIVES}")

    qr_draws = int(getattr(args, "qr_draws", 16))
    sweep_steps = int(getattr(args, "sweep_steps", 200))
    raw_trial_index = getattr(args, "trial_index", None)
    beta1_low = float(getattr(args, "qr_beta1_min", 0.85))
    beta1_high = float(getattr(args, "qr_beta1_max", 0.98))
    wd_low = float(getattr(args, "qr_weight_decay_min", 1e-4))
    wd_high = float(getattr(args, "qr_weight_decay_max", 2e-1))
    muon_momentum = float(getattr(args, "muon_momentum", 0.95))
    schedule_raw = getattr(args, "schedule", "wsd")
    warmup_fraction = float(getattr(args, "warmup_fraction", 0.05))
    cooldown_fraction = float(getattr(args, "cooldown_fraction", 0.20))
    min_lr_ratio = float(getattr(args, "min_lr_ratio", 0.1))
    diverge_factor = float(getattr(args, "diverge_factor", 4.0))
    val_every = int(getattr(args, "val_every", 0))
    clip_grad = float(getattr(args, "clip_grad", 1.0))
    raw_grad_accum = getattr(args, "grad_accum", None)
    seed = int(getattr(args, "seed", 19))

    if isinstance(getattr(args, "qr_draws", 16), bool) or qr_draws < 1:
        raise ValueError("qr-draws must be positive")
    if isinstance(getattr(args, "sweep_steps", 200), bool) or sweep_steps < 1:
        raise ValueError("sweep-steps must be positive")
    trial_index: int | None = None
    if raw_trial_index is not None:
        if isinstance(raw_trial_index, bool) or not (0 <= int(raw_trial_index) < qr_draws):
            raise ValueError(f"trial-index must satisfy 0 <= trial-index < qr-draws ({qr_draws})")
        trial_index = int(raw_trial_index)
    if not (0.0 < muon_momentum < 1.0):
        raise ValueError("muon-momentum must be in (0, 1)")
    if not math.isfinite(diverge_factor) or diverge_factor <= 1.0:
        raise ValueError("diverge-factor must be > 1.0")
    if val_every < 0:
        raise ValueError("val-every must be nonnegative")
    if not math.isfinite(clip_grad) or clip_grad < 0.0:
        raise ValueError("clip-grad must be nonnegative")
    if raw_grad_accum is not None and (isinstance(raw_grad_accum, bool) or int(raw_grad_accum) < 1):
        raise ValueError("grad-accum must be positive")

    schedule_mode = validate_psfr_schedule(
        schedule_raw,
        lr=1e-4,
        warmup_fraction=warmup_fraction,
        cooldown_fraction=cooldown_fraction,
        min_lr_ratio=min_lr_ratio,
        warn_on_cosine=False,
    )
    lr_low, lr_high = _resolve_psfr_sobol_lr_bounds(args, outdir)
    all_configs = sobol_sample_adamw(
        draws=qr_draws,
        lr_low=lr_low,
        lr_high=lr_high,
        beta1_low=beta1_low,
        beta1_high=beta1_high,
        weight_decay_low=wd_low,
        weight_decay_high=wd_high,
        seed=seed,
    )
    selected_configs = [all_configs[trial_index]] if trial_index is not None else all_configs

    ctx = _prepare_closedloop_context(args, objective, require_val=True)
    traces_dir = outdir / "traces"
    trials_dir = outdir / "trials"

    distributed, rank, local_rank, world_size, device = setup_distributed(getattr(args, "device", "auto"))
    main_process = is_main_process(rank)
    try:
        if device.type == "mps":
            check_mps_bf16()
        use_bf16 = device.type == "mps" or (
            device.type == "cuda" and torch.cuda.is_bf16_supported()
        )
        grad_accum = (
            int(raw_grad_accum)
            if raw_grad_accum is not None
            else max(1, math.ceil(16 / world_size))
        )

        term_cols = [f"{k}_loss" for k in ctx["term_keys"]]
        trace_fieldnames = [
            "step",
            "lr",
            "target_lr",
            "beta1",
            "muon_momentum",
            "weight_decay",
            "train_loss",
            "smooth_train_loss",
            *term_cols,
            "muon_grad_norm",
            "adamw_grad_norm",
            "val_loss",
        ]

        trial_summaries: list[dict[str, Any]] = []
        min_diverge_step = min(15, max(1, sweep_steps // 4))
        ema_beta = 0.98

        for cfg_row in selected_configs:
            k_idx = int(cfg_row["trial"])
            target_lr = float(cfg_row["lr"])
            beta1_val = float(cfg_row["beta1"])
            wd_val = float(cfg_row["weight_decay"])
            trial_seed = seed + 10_000 * k_idx

            if device.type == "cuda":
                torch.cuda.empty_cache()

            base_model, forward_model, muon, adamw = _instantiate_sweep_model_and_optimizers(
                ctx,
                seed=trial_seed,
                lr=target_lr,
                beta1=beta1_val,
                muon_momentum=muon_momentum,
                weight_decay=wd_val,
                device=device,
                distributed=distributed,
                local_rank=local_rank,
            )
            stream = _EpochCyclingWindowStream(
                ctx,
                seed=trial_seed,
                rank=rank,
                world_size=world_size,
                device=device,
            )

            ema = 0.0
            best_smooth = math.inf
            best_val_loss_seen = math.inf
            diverged = False
            steps_completed = 0
            trace_rows: list[dict[str, Any]] = []
            final_val_loss: float | None = None
            trial_tb_dir = (Path(tb_logdir) / f"trial_{k_idx:04d}") if tb_logdir is not None else None
            trial_writer = create_psfr_summary_writer(trial_tb_dir, is_rank_zero=main_process)

            try:
                try:
                    for step in range(sweep_steps):
                        step_lr = psfr_schedule_lr(
                            step,
                            sweep_steps,
                            lr=target_lr,
                            schedule=schedule_mode,
                            warmup_fraction=warmup_fraction,
                            cooldown_fraction=cooldown_fraction,
                            min_lr_ratio=min_lr_ratio,
                            warn_on_cosine=False,
                        )
                        step_out = _run_accumulated_step(
                            ctx,
                            stream,
                            base_model,
                            forward_model,
                            muon,
                            adamw,
                            lr=step_lr,
                            grad_accum=grad_accum,
                            clip_grad=clip_grad,
                            use_bf16=use_bf16,
                            device=device,
                            distributed=distributed,
                            world_size=world_size,
                        )
                        if step_out["diverged"]:
                            diverged = True
                            final_val_loss = SOBOL_DIVERGED_METRIC_SENTINEL
                            if trial_writer is not None and _is_tb_finite_f32(step_lr):
                                trial_writer.add_scalar("sweep/lr", float(step_lr), global_step=step)
                            break

                        steps_completed = step + 1
                        raw_loss = float(step_out["train_loss"])
                        ema = ema_beta * ema + (1.0 - ema_beta) * raw_loss
                        smooth = ema / (1.0 - ema_beta ** (step + 1))
                        best_smooth = min(best_smooth, smooth)

                        stop_spike = (not math.isfinite(smooth)) or (
                            step >= min_diverge_step and smooth > diverge_factor * best_smooth
                        )
                        spike_synced = _sync_flag_max(stop_spike, device, distributed)

                        val_loss: float | None = None
                        should_val = (not spike_synced) and (
                            step == sweep_steps - 1 or (val_every > 0 and (step + 1) % val_every == 0)
                        )
                        if should_val:
                            val_loss = _evaluate_sweep_validation(
                                ctx,
                                base_model,
                                seed=trial_seed,
                                use_bf16=use_bf16,
                                device=device,
                                rank=rank,
                                world_size=world_size,
                                distributed=distributed,
                            )
                            final_val_loss = val_loss
                            if val_loss is not None and math.isfinite(val_loss):
                                best_val_loss_seen = min(best_val_loss_seen, float(val_loss))
                            else:
                                spike_synced = True

                        row_t: dict[str, Any] = {
                            "step": step,
                            "lr": step_lr,
                            "target_lr": target_lr,
                            "beta1": beta1_val,
                            "muon_momentum": muon_momentum,
                            "weight_decay": wd_val,
                            "train_loss": raw_loss,
                            "smooth_train_loss": smooth,
                            "muon_grad_norm": step_out["muon_grad_norm"],
                            "adamw_grad_norm": step_out["adamw_grad_norm"],
                            "val_loss": val_loss,
                        }
                        for k_term in ctx["term_keys"]:
                            row_t[f"{k_term}_loss"] = step_out["term_losses"].get(k_term)
                        trace_rows.append(row_t)

                        if trial_writer is not None:
                            if _is_tb_finite_f32(step_lr):
                                trial_writer.add_scalar("sweep/lr", float(step_lr), global_step=step)
                            if _is_tb_finite_f32(raw_loss):
                                trial_writer.add_scalar("sweep/train_loss", float(raw_loss), global_step=step)
                            if _is_tb_finite_f32(smooth):
                                trial_writer.add_scalar("sweep/smooth_train_loss", float(smooth), global_step=step)
                            for k_term in ctx["term_keys"]:
                                term_v = step_out["term_losses"].get(k_term)
                                if _is_tb_finite_f32(term_v):
                                    assert term_v is not None
                                    trial_writer.add_scalar(f"sweep/loss_{k_term}", float(term_v), global_step=step)
                            if _is_tb_finite_f32(step_out["muon_grad_norm"]):
                                trial_writer.add_scalar(
                                    "sweep/muon_grad_norm",
                                    float(step_out["muon_grad_norm"]),
                                    global_step=step,
                                )
                            if _is_tb_finite_f32(step_out["adamw_grad_norm"]):
                                trial_writer.add_scalar(
                                    "sweep/adamw_grad_norm",
                                    float(step_out["adamw_grad_norm"]),
                                    global_step=step,
                                )
                            if _is_tb_finite_f32(val_loss):
                                assert val_loss is not None
                                trial_writer.add_scalar("sweep/val_loss", float(val_loss), global_step=step)

                        if spike_synced:
                            diverged = True
                            final_val_loss = SOBOL_DIVERGED_METRIC_SENTINEL
                            break
                finally:
                    stream.close()
                    del base_model, forward_model, muon, adamw

                smooth_final = (
                    trace_rows[-1]["smooth_train_loss"]
                    if trace_rows and math.isfinite(float(trace_rows[-1]["smooth_train_loss"]))
                    else None
                )
                trial_summary = {
                    "trial": k_idx,
                    "objective": objective,
                    "lr": target_lr,
                    "beta1": beta1_val,
                    "muon_momentum": muon_momentum,
                    "weight_decay": wd_val,
                    "steps_completed": steps_completed,
                    "diverged": diverged,
                    "train_loss_ema": smooth_final,
                    "val_loss": final_val_loss,
                }
                trial_summaries.append(trial_summary)

                if main_process:
                    _atomic_write_csv(
                        trace_rows,
                        trace_fieldnames,
                        traces_dir / f"trial_{k_idx:04d}.csv",
                    )
                    _atomic_write_json(
                        trial_summary,
                        trials_dir / f"trial_{k_idx:04d}.json",
                    )
                    if trial_writer is not None:
                        best_val_metric = (
                            float(SOBOL_DIVERGED_METRIC_SENTINEL)
                            if diverged
                            else _sanitize_hparam_metric(
                                best_val_loss_seen if math.isfinite(best_val_loss_seen) else final_val_loss
                            )
                        )
                        final_train_metric = _sanitize_hparam_metric(smooth_final)
                        trial_writer.flush()
                        trial_writer.add_hparams(
                            {
                                "lr": float(target_lr),
                                "beta1": float(beta1_val),
                                "weight_decay": float(wd_val),
                                "objective": str(objective),
                            },
                            {
                                "hparam/best_val_loss": best_val_metric,
                                "hparam/final_train_loss": final_train_metric,
                                "hparam/diverged": float(1.0 if diverged else 0.0),
                            },
                            run_name=".",
                            global_step=max(0, steps_completed - 1),
                        )
                if distributed:
                    dist.barrier()
            finally:
                if trial_writer is not None:
                    try:
                        trial_writer.flush()
                    finally:
                        trial_writer.close()

        if trial_index is None:
            if main_process:
                ranked = _aggregate_sobol_trial_jsons(outdir, summary_csv_name)
            else:
                ranked = _rank_sobol_summaries(trial_summaries)
            if distributed:
                dist.barrier()
            return ranked

        return trial_summaries
    finally:
        cleanup_distributed(distributed)


__all__ = [
    "PSFR_SWEEP_OBJECTIVES",
    "run_psfr_lr_range",
    "run_psfr_sobol_sweep",
]
