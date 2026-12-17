"""Closed-loop PSFR MultiMAE pretraining, supervised exposure training, and profiling runners."""

from __future__ import annotations

from collections import Counter
from contextlib import AbstractContextManager, nullcontext
import csv
from dataclasses import asdict, replace
import json
import math
import numbers
import os
from pathlib import Path
import shutil
import signal
import statistics
import threading
import time
from typing import Any, Mapping

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from ultimate_project.data.specula import (
    ExposureLike,
    SpeculaPretrainDataset,
    SpeculaSupervisedDataset,
    build_specula_dataloader,
    coerce_exposure_ref,
    exposure_campaign,
    exposure_field_catalog,
    exposure_meta,
    exposure_phase_and_psf_queries,
    exposure_pupil,
    exposure_run_id,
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
    UnifiedVeranFieldPSFDecoder,
)
from ultimate_project.optics.propagation import (
    calibrated_amplitude,
    integrated_on_axis_psf,
)
from ultimate_project.training.distributed import (
    cleanup_distributed,
    is_main_process,
    optimizer_to_device,
    resolve_device,
    setup_distributed,
)
from ultimate_project.training.optimizers import (
    build_exposure_optimizers,
    build_pretrainer_optimizers,
    clip_psfr_grad_norms,
    freeze_encoder_for_step,
    partition_exposure_encoder_decoder_parameters,
    partition_exposure_parameters,
    set_all_lrs,
    zero_optimizers,
)
from ultimate_project.training.psfr_losses import (
    PSF_SHAPE_LOSS_CHOICES,
    supervised_losses,
    veran_parity_regularizers,
)
from ultimate_project.training.psfr_telemetry import (
    LAYERSCALE_LOG_INTERVAL,
    MAX_PROBES_DIR_BYTES,
    MAX_PROBE_SNAPSHOT_BYTES,
    _append_history_line,
    _atomic_save_probe_npz,
    _capture_pretrain_probe,
    _capture_supervised_probe,
    _load_exposure_inputs,
    _prepare_history_and_probes,
    _step_schedule_phase,
    build_probe_step_schedule,
    companion_history_path,
    companion_probes_dir,
    compute_layerscale_rms,
    create_psfr_summary_writer,
    ensure_tensorboard_available,
    log_pretrain_eval_to_tensorboard,
    log_pretrain_probe_to_tensorboard,
    log_supervised_probe_to_tensorboard,
)
from ultimate_project.training.schedules import (
    psfr_schedule_bounds,
    psfr_schedule_lr,
    validate_psfr_schedule,
)

COMMAND_MODE_CHOICES: tuple[str, str] = ("real", "zero")
PSF_HEAD_CHOICES: tuple[str, str, str] = ("pixel_softmax", "veran_otf", "unified_otf")


def _normalize_checkpoint_config_dict(raw_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Backfill legacy ExposureConfig fields with head-aware optical defaults."""
    cfg_dict = dict(raw_cfg)
    cfg_dict.setdefault("num_registers", 4)
    head = str(cfg_dict.setdefault("psf_head", "pixel_softmax"))
    if cfg_dict.get("coherent_fourier_max_cycles") is None:
        cfg_dict["coherent_fourier_max_cycles"] = 64 if head == "unified_otf" else 32
    cfg_dict.setdefault("zernike_max_order", 6)
    if cfg_dict.get("uncert_polar_rings") is None:
        cfg_dict["uncert_polar_rings"] = 9 if head == "unified_otf" else 6
    cfg_dict.setdefault("otf_frame_chunk", 4)
    return cfg_dict


def encoder_training_settings(settings: dict[str, Any]) -> dict[str, Any]:
    """Compare the parameters used by the pretrainer across checkpoint formats."""
    config = settings["config"].copy()
    config.setdefault("num_registers", 4)
    # MultiMAE checkpoints contain the encoder and telemetry reconstruction heads;
    # ignore decoder-only and memory-chunking keys so pre-ablation checkpoints resume/transfer cleanly.
    for key in (
        "phase_depth",
        "psf_depth",
        "decoder_dim",
        "psf_use_commands",
        "frame_chunk",
        "otf_frame_chunk",
        "psf_head",
        "coherent_fourier_max_cycles",
        "zernike_max_order",
        "uncert_polar_rings",
    ):
        config.pop(key, None)
    return {**settings, "config": config}


def companion_checkpoint_path(checkpoint_path: Path, role: str) -> Path:
    """Return a sibling ``<stem>.<role><suffix>`` path (e.g. ``model.stable.pt`` or ``model.best.pt``)."""
    suffix = checkpoint_path.suffix or ".pt"
    stem = checkpoint_path.stem if checkpoint_path.suffix else checkpoint_path.name
    return checkpoint_path.with_name(f"{stem}.{role}{suffix}")


def _atomic_save_checkpoint(state: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


class _PreemptionCatcher:
    """Main-thread signal catcher for graceful post-step Slurm preemption (SIGUSR1 / SIGTERM)."""

    def __init__(self) -> None:
        self.requested: bool = False
        self.signal_received: int | None = None
        self._prev_handlers: dict[int, Any] = {}
        self._installed: bool = False

    def _handle(self, signum: int, _frame: Any) -> None:
        self.requested = True
        if self.signal_received is None:
            self.signal_received = int(signum)

    def __enter__(self) -> _PreemptionCatcher:
        if threading.current_thread() is threading.main_thread():
            for sig_name in ("SIGUSR1", "SIGTERM"):
                sig = getattr(signal, sig_name, None)
                if sig is not None:
                    self._prev_handlers[int(sig)] = signal.getsignal(sig)
                    signal.signal(sig, self._handle)
            self._installed = True
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._installed:
            for sig_num, prev in self._prev_handlers.items():
                signal.signal(sig_num, prev)
            self._prev_handlers.clear()
            self._installed = False

    def sync_across_ranks(self, device: torch.device, distributed: bool) -> bool:
        local_flag = 1 if self.requested else 0
        if not distributed or not dist.is_available() or not dist.is_initialized():
            return bool(local_flag)
        reduce_dev = device if device.type == "cuda" else torch.device("cpu")
        flag_t = torch.tensor([local_flag], dtype=torch.int64, device=reduce_dev)
        dist.all_reduce(flag_t, op=dist.ReduceOp.MAX)
        if int(flag_t.item()) > 0:
            self.requested = True
            return True
        return False


def check_mps_bf16() -> None:
    """Verify Apple MPS availability and working bfloat16 autocast matmul."""
    if not torch.backends.mps.is_available():
        raise RuntimeError("PyTorch cannot access an MPS device in this process")
    # Some runtime versions disable unsupported autocast dtypes with a warning.
    with torch.autocast("mps", dtype=torch.bfloat16):
        sample = torch.ones(2, 2, device="mps")
        result = sample @ sample
    torch.mps.synchronize()
    if result.dtype != torch.bfloat16:
        raise RuntimeError(f"Expected bfloat16 from MPS autocast, received {result.dtype}")


def _sdpa_backend_context(device: torch.device) -> AbstractContextManager[Any]:
    if device.type != "cuda":
        return nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel

    return sdpa_kernel([
        SDPBackend.FLASH_ATTENTION,
        SDPBackend.EFFICIENT_ATTENTION,
        SDPBackend.CUDNN_ATTENTION,
    ])


def _reduce_source_counters(
    totals: Counter[str],
    counts: Counter[str],
    source_keys: list[str],
    device: torch.device,
    distributed: bool,
) -> dict[str, tuple[float, int]]:
    if not distributed or not dist.is_available() or not dist.is_initialized():
        return {
            key: (float(totals[key]), int(counts[key]))
            for key in source_keys
            if counts[key] > 0
        }
    reduce_device = device if device.type == "cuda" else torch.device("cpu")
    vec = torch.zeros((len(source_keys), 2), dtype=torch.float64, device=reduce_device)
    for idx, key in enumerate(source_keys):
        vec[idx, 0] = float(totals[key])
        vec[idx, 1] = float(counts[key])
    dist.all_reduce(vec, op=dist.ReduceOp.SUM)
    reduced: dict[str, tuple[float, int]] = {}
    for idx, key in enumerate(source_keys):
        cnt = int(round(float(vec[idx, 1].item())))
        if cnt > 0:
            reduced[key] = (float(vec[idx, 0].item()), cnt)
    return reduced


@torch.inference_mode()
def _evaluate_pretrain_validation(
    base_trainer: TubeMaskPretrainer,
    val_records: list[tuple[Path, float]],
    pupil: np.ndarray,
    names: list[str],
    modes: int,
    *,
    subaperture_pitch_m: float,
    cadence_s: float,
    command_delay_steps: int,
    mask_fraction: float,
    source_dropout: float,
    max_targets: int,
    seed: int,
    device: torch.device,
    use_bf16: bool,
    rank: int,
    world_size: int,
    distributed: bool,
) -> tuple[dict[str, tuple[float, int]], float]:
    was_training = base_trainer.training
    base_trainer.eval()
    totals: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    try:
        for val_idx in range(rank, len(val_records), world_size):
            path, speed = val_records[val_idx]
            frames, commands, telemetry = _load_exposure_inputs(
                path,
                pupil,
                names,
                modes,
                cadence_s,
                command_delay_steps,
                device,
            )
            generator = torch.Generator(device=device).manual_seed(seed + 1_000_003 + val_idx)
            with _sdpa_backend_context(device), torch.autocast(
                device.type,
                dtype=torch.bfloat16,
                enabled=use_bf16,
            ):
                result = base_trainer(
                    frames,
                    speed,
                    dm_commands=commands,
                    telemetry=telemetry,
                    source_dropout=source_dropout,
                    subaperture_pitch_m=subaperture_pitch_m,
                    cadence_s=cadence_s,
                    mask_fraction=mask_fraction,
                    max_targets=max_targets,
                    generator=generator,
                )
            for name, value in result["losses"].items():
                totals[name] += float(value.item())
                counts[name] += 1
    finally:
        if was_training:
            base_trainer.train()

    source_keys = sorted({"spots", "dm", *names})
    reduced = _reduce_source_counters(totals, counts, source_keys, device, distributed)
    means = [loss_sum / cnt for loss_sum, cnt in reduced.values()]
    mean_val_loss = float(sum(means) / len(means)) if means else math.nan
    return reduced, mean_val_loss


def _move_telemetry_to_device(
    telemetry: dict[str, tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    nb = device.type == "cuda"
    return {
        name: (vals.to(device, non_blocking=nb), pos.to(device, non_blocking=nb))
        for name, (vals, pos) in telemetry.items()
    }


def _log_layerscale_tb(tb_writer: Any, ls_rms: dict[str, float], step_s: int) -> None:
    if "all" in ls_rms and math.isfinite(float(ls_rms["all"])):
        tb_writer.add_scalar("model/layerscale_rms", float(ls_rms["all"]), global_step=step_s)
    for stage, val in sorted(ls_rms.items()):
        if stage != "all" and math.isfinite(float(val)):
            tb_writer.add_scalar(f"model/layerscale_rms_{stage}", float(val), global_step=step_s)


def _log_pretrain_step_tb(
    tb_writer: Any,
    update_rec: dict[str, Any],
    *,
    loss_total: float,
) -> None:
    if tb_writer is None:
        return
    step_s = int(update_rec["global_step"])
    if math.isfinite(loss_total):
        tb_writer.add_scalar("train/loss_total", float(loss_total), global_step=step_s)
    for src_name, src_val in sorted(dict(update_rec.get("train_losses", {})).items()):
        if math.isfinite(float(src_val)):
            tb_writer.add_scalar(f"train/loss_{src_name}", float(src_val), global_step=step_s)
    tb_writer.add_scalar("optim/lr", float(update_rec["lr"]), global_step=step_s)
    tb_writer.add_scalar("optim/muon_grad_norm", float(update_rec["muon_grad_norm"]), global_step=step_s)
    tb_writer.add_scalar("optim/adamw_grad_norm", float(update_rec["adamw_grad_norm"]), global_step=step_s)
    if "layerscale_rms" in update_rec:
        _log_layerscale_tb(tb_writer, dict(update_rec["layerscale_rms"]), step_s)


def _log_supervised_step_tb(
    tb_writer: Any,
    update_rec: dict[str, Any],
    *,
    loss_total: float,
) -> None:
    if tb_writer is None:
        return
    step_s = int(update_rec["global_step"])
    train_losses = dict(update_rec.get("train_losses", {}))
    if math.isfinite(loss_total):
        tb_writer.add_scalar("train/loss_total", float(loss_total), global_step=step_s)
    for key in ("phase", "shape", "flux", "veran_phase_anchor", "veran_fov_smooth"):
        if key in train_losses and math.isfinite(float(train_losses[key])):
            tb_writer.add_scalar(f"train/loss_{key}", float(train_losses[key]), global_step=step_s)
    cons_val = float(train_losses.get("consistency", 0.0))
    if math.isfinite(cons_val):
        tb_writer.add_scalar("train/loss_consistency", cons_val, global_step=step_s)
    tb_writer.add_scalar("optim/lr", float(update_rec["lr"]), global_step=step_s)
    tb_writer.add_scalar("optim/muon_grad_norm", float(update_rec["muon_grad_norm"]), global_step=step_s)
    tb_writer.add_scalar("optim/adamw_grad_norm", float(update_rec["adamw_grad_norm"]), global_step=step_s)
    if "layerscale_rms" in update_rec:
        _log_layerscale_tb(tb_writer, dict(update_rec["layerscale_rms"]), step_s)


def resolve_pretrain_sobol_hyperparams(sobol_summary_path: str | os.PathLike[str]) -> dict[str, Any]:
    """Load the top-1 non-diverged finite-val_loss (lr, beta1, weight_decay) from psfr_sobol_summary.csv."""
    path = Path(sobol_summary_path)
    if not path.is_file():
        raise ValueError(f"Sobol summary CSV does not exist: {path}")
    required_cols = {"lr", "beta1", "weight_decay", "val_loss", "diverged"}
    try:
        with path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fieldnames = set(reader.fieldnames or ())
            missing = sorted(required_cols - fieldnames)
            if missing:
                raise ValueError(
                    f"Sobol summary CSV {path} is missing required columns: {missing}"
                )
            candidates: list[tuple[float, int, dict[str, Any]]] = []
            for idx, row in enumerate(reader):
                div_raw = str(row.get("diverged", "")).strip().lower()
                if div_raw in ("true", "1", "yes"):
                    continue
                if div_raw not in ("", "false", "0", "no"):
                    continue
                try:
                    val_loss = float(row["val_loss"])
                    lr_val = float(row["lr"])
                    beta1_val = float(row["beta1"])
                    wd_val = float(row["weight_decay"])
                except (TypeError, ValueError):
                    continue
                if not (
                    math.isfinite(val_loss)
                    and math.isfinite(lr_val)
                    and lr_val > 0.0
                    and math.isfinite(beta1_val)
                    and 0.0 < beta1_val < 1.0
                    and math.isfinite(wd_val)
                    and wd_val >= 0.0
                ):
                    continue
                trial_raw = row.get("trial")
                try:
                    trial_idx = int(trial_raw) if trial_raw is not None and str(trial_raw).strip() != "" else idx
                except (TypeError, ValueError):
                    trial_idx = idx
                candidates.append(
                    (
                        val_loss,
                        trial_idx,
                        {
                            "trial": trial_idx,
                            "lr": lr_val,
                            "beta1": beta1_val,
                            "weight_decay": wd_val,
                            "val_loss": val_loss,
                        },
                    )
                )
    except OSError as exc:
        raise ValueError(f"Unable to read Sobol summary CSV {path}: {exc}") from exc

    if not candidates:
        raise ValueError(
            f"Sobol summary CSV {path} contains no non-diverged trials with finite val_loss"
        )
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[0][2]


resolve_sobol_hyperparams = resolve_pretrain_sobol_hyperparams


def _resolve_psfr_optim_hyperparams(args: Any) -> tuple[float, float, float, float]:
    """Resolve (lr, beta1, muon_momentum, weight_decay) with CLI > --sobol-summary > fallback precedence."""
    sobol_summary = getattr(args, "sobol_summary", None)
    sobol_best: dict[str, Any] | None = None
    if sobol_summary is not None:
        if not str(os.fspath(sobol_summary)).strip():
            raise ValueError("sobol-summary must be a non-empty path")
        sobol_best = resolve_pretrain_sobol_hyperparams(sobol_summary)

    raw_lr = getattr(args, "lr", None)
    if raw_lr is None:
        raw_lr = sobol_best["lr"] if sobol_best is not None else 2e-4
    if isinstance(raw_lr, bool) or not math.isfinite(float(raw_lr)) or float(raw_lr) <= 0.0:
        raise ValueError("lr must be finite and positive")
    lr = float(raw_lr)

    raw_beta1 = getattr(args, "beta1", None)
    if raw_beta1 is None:
        raw_beta1 = sobol_best["beta1"] if sobol_best is not None else 0.9
    raw_muon_momentum = getattr(args, "muon_momentum", 0.95)
    if raw_muon_momentum is None:
        raw_muon_momentum = 0.95
    if isinstance(raw_beta1, bool) or not math.isfinite(float(raw_beta1)) or not (0.0 < float(raw_beta1) < 1.0):
        raise ValueError("beta1 must be in (0, 1)")
    if (
        isinstance(raw_muon_momentum, bool)
        or not math.isfinite(float(raw_muon_momentum))
        or not (0.0 < float(raw_muon_momentum) < 1.0)
    ):
        raise ValueError("muon-momentum must be in (0, 1)")
    beta1 = float(raw_beta1)
    muon_momentum = float(raw_muon_momentum)

    raw_weight_decay = getattr(args, "weight_decay", None)
    if raw_weight_decay is None:
        raw_weight_decay = sobol_best["weight_decay"] if sobol_best is not None else 0.05
    if isinstance(raw_weight_decay, bool) or not math.isfinite(float(raw_weight_decay)) or float(raw_weight_decay) < 0.0:
        raise ValueError("weight-decay must be finite and nonnegative")
    weight_decay = float(raw_weight_decay)
    return lr, beta1, muon_momentum, weight_decay


def run_psfr_pretrain(args: Any) -> dict[str, Any]:
    """Pretrain the shared closed-loop telemetry encoder on SPECULA exposures listed in a CSV manifest."""
    if bool(getattr(args, "eval_only", False)):
        return run_psfr_pretrain_eval(args)
    if getattr(args, "manifest", None) is None:
        raise ValueError("manifest is required unless --eval-only is set")
    if getattr(args, "subaperture_pitch_m", None) is None:
        raise ValueError("--subaperture-pitch-m is required unless --eval-only is set")
    if args.epochs < 1 or args.max_targets < 1:
        raise ValueError("epochs and max-targets must be positive")
    if args.command_delay_steps < 0:
        raise ValueError("command-delay-steps must be nonnegative")
    if not 0 < args.mask_fraction < 1 or not 0 <= args.source_dropout <= 1:
        raise ValueError("Use 0 < mask-fraction < 1 and 0 <= source-dropout <= 1")

    lr, beta1, muon_momentum, weight_decay = _resolve_psfr_optim_hyperparams(args)
    clip_grad = float(getattr(args, "clip_grad", 1.0))
    raw_grad_accum = getattr(args, "grad_accum", None)
    schedule_raw = getattr(args, "schedule", "wsd")
    warmup_fraction = float(getattr(args, "warmup_fraction", 0.05))
    cooldown_fraction = float(getattr(args, "cooldown_fraction", 0.20))
    min_lr_ratio = float(getattr(args, "min_lr_ratio", 0.1))
    val_manifest_arg = getattr(args, "val_manifest", None)
    probe_exposure_arg = getattr(args, "probe_exposure", None)
    no_probes = bool(getattr(args, "no_probes", False))
    tb_logdir = getattr(args, "tb_logdir", None)
    if tb_logdir is not None:
        if not str(os.fspath(tb_logdir)).strip():
            raise ValueError("tb-logdir must be a non-empty path")
        ensure_tensorboard_available()

    if not math.isfinite(weight_decay) or weight_decay < 0.0:
        raise ValueError("weight-decay must be finite and nonnegative")
    if not math.isfinite(clip_grad) or clip_grad < 0.0:
        raise ValueError("clip-grad must be finite and nonnegative")
    if raw_grad_accum is not None and (isinstance(raw_grad_accum, bool) or int(raw_grad_accum) < 1):
        raise ValueError("grad-accum must be a positive integer")
    raw_frame_chunk = getattr(args, "frame_chunk", None)
    if raw_frame_chunk is not None and (isinstance(raw_frame_chunk, bool) or int(raw_frame_chunk) < 1):
        raise ValueError("frame-chunk must be a positive integer")
    psf_shape_loss = str(getattr(args, "psf_shape_loss", "hellinger")).strip().lower()
    if psf_shape_loss not in PSF_SHAPE_LOSS_CHOICES:
        raise ValueError(
            f"Unsupported psf-shape-loss {psf_shape_loss!r}; expected one of {PSF_SHAPE_LOSS_CHOICES}"
        )
    raw_num_workers = getattr(args, "num_workers", None)
    if raw_num_workers is not None:
        resolve_specula_num_workers(raw_num_workers, "cpu")
    raw_val_wpo = getattr(args, "val_windows_per_obs", None)
    if raw_val_wpo is not None and (isinstance(raw_val_wpo, bool) or int(raw_val_wpo) < 1):
        raise ValueError("val-windows-per-obs must be a positive integer")
    raw_save_every_steps = getattr(args, "save_every_steps", 250)
    if isinstance(raw_save_every_steps, bool) or int(raw_save_every_steps) < 0:
        raise ValueError("save-every-steps must be a nonnegative integer")
    save_every_steps = int(raw_save_every_steps)
    raw_val_every_steps = getattr(args, "val_every_steps", 0)
    if isinstance(raw_val_every_steps, bool) or int(raw_val_every_steps) < 0:
        raise ValueError("val-every-steps must be a nonnegative integer")
    val_every_steps = int(raw_val_every_steps)
    raw_max_steps = getattr(args, "max_steps", None)
    if raw_max_steps is not None and (isinstance(raw_max_steps, bool) or int(raw_max_steps) < 1):
        raise ValueError("max-steps must be a positive integer")
    max_steps: int | None = int(raw_max_steps) if raw_max_steps is not None else None
    schedule_mode = validate_psfr_schedule(
        schedule_raw,
        lr=lr,
        warmup_fraction=warmup_fraction,
        cooldown_fraction=cooldown_fraction,
        min_lr_ratio=min_lr_ratio,
        warn_on_cosine=True,
    )

    names = sorted(args.telemetry_source)
    if (
        len(set(names)) != len(names)
        or any(
            not name.isidentifier()
            or name in {"dm", "spots"}
            or hasattr(torch.nn.ModuleDict(), name)
            for name in names
        )
    ):
        raise ValueError("Telemetry source names must be distinct identifiers available as module names")

    manifest_path = Path(args.manifest)
    checkpoint_path = Path(args.checkpoint)
    if checkpoint_path.exists() and not args.resume:
        raise ValueError("Checkpoint already exists. Choose a new path or use --resume.")

    saved_pretrain_early: dict[str, Any] | None = None
    if args.resume:
        saved_pretrain_early = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if (
            not isinstance(saved_pretrain_early, dict)
            or "settings" not in saved_pretrain_early
            or "pretrainer" not in saved_pretrain_early
        ):
            raise ValueError(f"Checkpoint {checkpoint_path} is not a valid PSFR pretraining checkpoint")

    val_windows_per_obs: int | None = int(raw_val_wpo) if raw_val_wpo is not None else None
    if val_windows_per_obs is None and saved_pretrain_early is not None:
        saved_wpo = saved_pretrain_early["settings"].get("val_windows_per_obs")
        if saved_wpo is not None:
            val_windows_per_obs = int(saved_wpo)

    records = read_exposures(manifest_path, args.max_wind_mps)
    val_records: list[tuple[ExposureLike, float]] | None = None
    if val_manifest_arg is not None:
        val_records_all = read_exposures(Path(val_manifest_arg), args.max_wind_mps)
        validate_disjoint_exposure_splits(records, val_records_all)
        val_records = subsample_validation_records(val_records_all, val_windows_per_obs)

    pupil = exposure_pupil(records[0][0])
    probe_pretrain_target: tuple[ExposureLike, float] | None = None
    if not no_probes:
        if probe_exposure_arg is not None:
            p_ref = coerce_exposure_ref(probe_exposure_arg)
            p_pupil = exposure_pupil(p_ref)
            if p_pupil.shape != pupil.shape or not np.allclose(p_pupil, pupil, rtol=0.0, atol=1e-7):
                raise ValueError(f"Probe exposure pupil in {p_ref} differs from training manifest pupil")
            meta_p = exposure_meta(p_ref)
            if meta_p.get("sample_kind") == "long_psf":
                raise ValueError(f"Probe exposure {p_ref} has sample_kind='long_psf'")
            raw_p_wind = meta_p.get("max_wind_mps")
            if raw_p_wind is None:
                raw_p_wind = p_ref.max_wind_mps
            if raw_p_wind is None:
                raw_p_wind = getattr(args, "max_wind_mps", None)
            if raw_p_wind is None:
                raw_p_wind = records[0][1]
            p_wind = float(raw_p_wind)  # type: ignore[arg-type]
            if not math.isfinite(p_wind) or p_wind < 0.0:
                raise ValueError(f"Invalid max_wind_mps={raw_p_wind!r} for probe exposure {p_ref}")
            probe_pretrain_target = (p_ref, p_wind)
        elif val_records is not None:
            probe_pretrain_target = val_records[0]
    distributed, rank, local_rank, world_size, device = setup_distributed(args.device)
    main_process = is_main_process(rank)
    tb_writer: Any = None
    try:
        with _PreemptionCatcher() as preempt:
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

            saved_pretrain: dict[str, Any] | None = saved_pretrain_early
            saved_pretrain_early = None

            torch.manual_seed(args.seed)
            overrides = {
                k: v
                for k, v in vars(args).items()
                if k in ("dim", "heads", "encoder_pairs", "frame_chunk", "num_registers") and v is not None
            }
            if raw_frame_chunk is not None:
                overrides["frame_chunk"] = int(raw_frame_chunk)
            elif saved_pretrain is not None:
                saved_fc = dict(saved_pretrain["settings"].get("config", {})).get("frame_chunk")
                if saved_fc is not None:
                    overrides["frame_chunk"] = int(saved_fc)
            cfg = ExposureConfig(**overrides, encoder_attention=args.encoder_attention)
            if saved_pretrain is not None:
                saved_features = {
                    str(k): int(v)
                    for k, v in dict(saved_pretrain["settings"].get("telemetry_features", {})).items()
                }
                if sorted(saved_features) != names:
                    raise ValueError("Checkpoint and requested training configuration or pupil differ")
                dm_scale = saved_pretrain["pretrainer"].get("command_scale")
                if dm_scale is None or int(dm_scale.numel()) != cfg.modes:
                    raise ValueError("Checkpoint and requested training configuration or pupil differ")
                scales = {"dm": dm_scale.detach().cpu()}
                for name in names:
                    t_scale = saved_pretrain["pretrainer"].get(
                        f"encoder.telemetry_adapters.{name}.target_scale"
                    )
                    scales[name] = (
                        t_scale.detach().cpu()
                        if t_scale is not None
                        else torch.ones(saved_features[name], dtype=torch.float32)
                    )
            else:
                scales = training_scales(
                    records,
                    names,
                    cfg.modes,
                    cadence_s=args.cadence_s,
                    delay_steps=args.command_delay_steps,
                )
                if probe_pretrain_target is not None:
                    training_scales(
                        [probe_pretrain_target],
                        [],
                        cfg.modes,
                        cadence_s=args.cadence_s,
                        delay_steps=args.command_delay_steps,
                    )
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
            base_trainer = TubeMaskPretrainer(science, command_scale=scales["dm"]).to(device).train()
            del science

            forward_model: torch.nn.Module = base_trainer
            if distributed:
                if device.type == "cuda":
                    forward_model = DDP(
                        base_trainer,
                        device_ids=[local_rank],
                        output_device=local_rank,
                        find_unused_parameters=True,
                    )
                else:
                    forward_model = DDP(base_trainer, find_unused_parameters=True)

            muon, adamw = build_pretrainer_optimizers(
                base_trainer,
                lr=lr,
                momentum=muon_momentum,
                betas=(beta1, 0.95),
                weight_decay=weight_decay,
            )
            settings = dict(
                objective="multimae-v1",
                config=asdict(cfg),
                pitch_m=args.subaperture_pitch_m,
                cadence_s=args.cadence_s,
                command_delay_steps=args.command_delay_steps,
                source_dropout=args.source_dropout,
                telemetry_features={name: len(scales[name]) for name in names},
                mask_fraction=args.mask_fraction,
                max_targets=args.max_targets,
                seed=args.seed,
                val_windows_per_obs=val_windows_per_obs,
                exposures=[(str(path), wind) for path, wind in records],
            )

            steps_per_epoch = math.ceil(len(records) / world_size)
            updates_per_epoch = math.ceil(steps_per_epoch / grad_accum)
            if max_steps is not None:
                total_updates = max_steps
                effective_epochs = max(1, math.ceil(total_updates / updates_per_epoch))
            else:
                total_updates = updates_per_epoch * int(args.epochs)
                effective_epochs = int(args.epochs)
            warmup_steps, cooldown_start = psfr_schedule_bounds(
                total_updates,
                schedule=schedule_mode,
                warmup_fraction=warmup_fraction,
                cooldown_fraction=cooldown_fraction,
            )
            current_pretrain_schedule = dict(
                mode=schedule_mode,
                lr=lr,
                beta1=beta1,
                muon_momentum=muon_momentum,
                weight_decay=weight_decay,
                clip_grad=clip_grad,
                grad_accum=grad_accum,
                updates_per_epoch=updates_per_epoch,
                effective_batch=grad_accum * world_size,
                warmup_fraction=warmup_fraction,
                cooldown_fraction=cooldown_fraction,
                min_lr_ratio=min_lr_ratio,
                max_steps=max_steps,
                total_updates=total_updates,
                val_every_steps=val_every_steps,
            )

            stable_path = companion_checkpoint_path(checkpoint_path, "stable")
            best_path = companion_checkpoint_path(checkpoint_path, "best")

            start_epoch = 0
            start_window_cursor = 0
            global_step = 0
            best_val_loss = math.inf
            saved_stable = False
            resume_epoch_totals: dict[str, float] = {}
            resume_epoch_counts: dict[str, int] = {}

            if saved_pretrain is not None:
                saved = saved_pretrain
                saved_pretrain = None
                saved_settings_cmp = dict(saved["settings"])
                saved_settings_cmp.setdefault("val_windows_per_obs", None)
                if (
                    encoder_training_settings(saved_settings_cmp) != encoder_training_settings(settings)
                    or not torch.equal(
                        saved["pretrainer"]["registered_pupil"],
                        torch.as_tensor(pupil).float(),
                    )
                ):
                    raise ValueError("Checkpoint and requested training configuration or pupil differ")
                saved_opts = saved.get("optimizers")
                if not isinstance(saved_opts, dict) or not {"muon", "adamw"}.issubset(saved_opts):
                    raise ValueError(
                        "Checkpoint is missing hybrid Muon/AdamW 'optimizers' states; "
                        "legacy single-optimizer pretraining checkpoints are incompatible"
                    )
                adamw_state = saved_opts["adamw"]
                adamw_groups = adamw_state.get("param_groups") if isinstance(adamw_state, dict) else None
                if not isinstance(adamw_groups, list) or len(adamw_groups) != 2:
                    raise ValueError(
                        "Checkpoint 'adamw' state must contain 2 parameter groups (decay and no_decay); "
                        "legacy single-group AdamW pretraining checkpoints are incompatible"
                    )
                saved_pre_sched = saved.get("schedule")
                saved_upe = (
                    int(saved_pre_sched.get("updates_per_epoch", updates_per_epoch))
                    if isinstance(saved_pre_sched, dict)
                    else updates_per_epoch
                )
                saved_ga = (
                    int(saved_pre_sched.get("grad_accum", grad_accum))
                    if isinstance(saved_pre_sched, dict)
                    else grad_accum
                )
                if saved_ga < 1:
                    raise ValueError("Invalid checkpoint schedule grad_accum")
                start_epoch = int(saved["epoch"])
                global_step = int(saved.get("global_step", start_epoch * saved_upe))
                raw_cursor = saved.get("window_cursor")
                if raw_cursor is not None:
                    if isinstance(raw_cursor, bool):
                        raise ValueError("Invalid checkpoint window_cursor for requested training split")
                    raw_cursor_int = int(raw_cursor)
                    if raw_cursor_int < 0 or raw_cursor_int % saved_ga != 0:
                        raise ValueError("Invalid checkpoint window_cursor for requested training split")
                    start_window_cursor = (raw_cursor_int // saved_ga) * grad_accum
                elif global_step > start_epoch * saved_upe:
                    completed_in_epoch = global_step - start_epoch * saved_upe
                    start_window_cursor = (
                        completed_in_epoch * grad_accum
                        if 0 < completed_in_epoch < saved_upe
                        else 0
                    )
                if isinstance(saved_pre_sched, dict):
                    cmp_pre_sched = dict(saved_pre_sched)
                    cmp_pre_sched.setdefault("beta1", 0.9)
                    cmp_pre_sched.setdefault("muon_momentum", 0.95)
                    saved_ga_def = int(cmp_pre_sched.get("grad_accum", grad_accum))
                    cmp_pre_sched.setdefault("updates_per_epoch", math.ceil(len(records) / saved_ga_def))
                    cmp_pre_sched.setdefault("effective_batch", saved_ga_def)
                    cmp_pre_sched.setdefault("max_steps", None)
                    cmp_pre_sched.pop("grad_accum", None)
                    cmp_pre_sched.pop("val_every_steps", None)
                    cmp_curr_sched = {
                        k: v
                        for k, v in current_pretrain_schedule.items()
                        if k not in ("grad_accum", "val_every_steps")
                    }
                    non_horizon_saved = {
                        k: v for k, v in cmp_pre_sched.items() if k not in ("total_updates", "max_steps")
                    }
                    non_horizon_curr = {
                        k: v
                        for k, v in cmp_curr_sched.items()
                        if k not in ("total_updates", "max_steps")
                    }
                    if non_horizon_saved != non_horizon_curr:
                        raise ValueError(
                            "Checkpoint schedule, learning rate, beta1/muon_momentum, effective_batch, "
                            "updates_per_epoch, or world_size differs from requested --resume configuration"
                        )
                    if start_window_cursor > 0 and cmp_pre_sched != cmp_curr_sched:
                        raise ValueError(
                            "Mid-epoch pretrain --resume cannot change --epochs or --max-steps (total_updates); "
                            "finish the active epoch first"
                        )
                if start_window_cursor < 0 or (start_window_cursor > 0 and start_window_cursor >= steps_per_epoch):
                    raise ValueError("Invalid checkpoint window_cursor for requested training split")
                if global_step > total_updates or start_epoch > effective_epochs:
                    raise ValueError(
                        f"Checkpoint {checkpoint_path} is already at epoch={start_epoch} (global_step={global_step}); "
                        f"specify a larger --epochs or --max-steps"
                    )
                if global_step == total_updates or (
                    max_steps is None and start_epoch == effective_epochs and start_window_cursor == 0
                ):
                    if main_process:
                        print(
                            f"Checkpoint {checkpoint_path} already completed global_step={global_step}/{total_updates}; "
                            "nothing to resume.",
                            flush=True,
                        )
                    if distributed:
                        dist.barrier()
                    return dict(
                        epoch=start_epoch,
                        window_cursor=start_window_cursor,
                        global_step=global_step,
                        best_val_loss=float(saved.get("best_val_loss", math.inf)),
                        settings=settings,
                    )
                if start_epoch >= effective_epochs:
                    raise ValueError(
                        f"Checkpoint {checkpoint_path} is already at epoch={start_epoch} (global_step={global_step}); "
                        f"specify a larger --epochs or --max-steps"
                    )
                pretrainer_sd = dict(saved["pretrainer"])
                pretrainer_sd.setdefault(
                    "encoder.spatial.command_scale",
                    torch.ones(cfg.modes, dtype=torch.float32),
                )
                base_trainer.load_state_dict(pretrainer_sd, strict=True)
                muon.load_state_dict(saved_opts["muon"])
                adamw.load_state_dict(adamw_state)
                optimizer_to_device(muon, device)
                optimizer_to_device(adamw, device)
                if start_window_cursor > 0 and main_process:
                    resume_epoch_totals = {
                        str(k): float(v) for k, v in dict(saved.get("epoch_train_totals", {})).items()
                    }
                    resume_epoch_counts = {
                        str(k): int(v) for k, v in dict(saved.get("epoch_train_counts", {})).items()
                    }
                best_val_loss = float(saved.get("best_val_loss", math.inf))
                saved_stable = bool(saved.get("saved_stable", False)) and (
                    global_step >= cooldown_start
                )
                del saved

            if distributed:
                dist.barrier()

            probes_active = probe_pretrain_target is not None
            probe_step_set = (
                set(build_probe_step_schedule(total_updates, warmup_steps, cooldown_start))
                if probes_active
                else set()
            )
            history_path = companion_history_path(checkpoint_path)
            probes_dir = companion_probes_dir(checkpoint_path)
            if main_process:
                history_path, probes_dir = _prepare_history_and_probes(
                    checkpoint_path,
                    start_global_step=global_step,
                    resume=bool(args.resume),
                    branch_path=None,
                    probes_active=probes_active,
                    incomplete_epoch_one_based=(start_epoch + 1 if start_window_cursor > 0 else None),
                )
            tb_writer = create_psfr_summary_writer(
                tb_logdir,
                is_rank_zero=main_process,
                resume=bool(args.resume),
                start_global_step=global_step,
            )
            if distributed:
                dist.barrier()

            def _make_state(
                epoch_value: int,
                window_cursor_value: int = 0,
                reduced_running: dict[str, tuple[float, int]] | None = None,
            ) -> dict[str, Any]:
                cursor_int = int(window_cursor_value)
                running_totals = (
                    {k: float(v[0]) for k, v in reduced_running.items()}
                    if (cursor_int > 0 and reduced_running is not None)
                    else {}
                )
                running_counts = (
                    {k: int(v[1]) for k, v in reduced_running.items()}
                    if (cursor_int > 0 and reduced_running is not None)
                    else {}
                )
                return dict(
                    epoch=epoch_value,
                    window_cursor=cursor_int,
                    global_step=global_step,
                    best_val_loss=best_val_loss,
                    saved_stable=saved_stable,
                    epoch_train_totals=running_totals,
                    epoch_train_counts=running_counts,
                    schedule=dict(current_pretrain_schedule),
                    settings=settings,
                    pretrainer=base_trainer.state_dict(),
                    encoder=base_trainer.encoder.state_dict(),
                    optimizers={"muon": muon.state_dict(), "adamw": adamw.state_dict()},
                )

            last_state: dict[str, Any] = dict(
                epoch=start_epoch,
                window_cursor=start_window_cursor,
                global_step=global_step,
                best_val_loss=best_val_loss,
                settings=settings,
            )
            source_keys = sorted({"spots", "dm", *names})

            for epoch in range(start_epoch, effective_epochs):
                forward_model.train()
                order = torch.randperm(
                    len(records),
                    generator=torch.Generator().manual_seed(args.seed + epoch),
                ).tolist()
                if world_size > 1:
                    padded_len = steps_per_epoch * world_size
                    padded_order = (order * math.ceil(padded_len / len(order)))[:padded_len]
                    rank_indices = padded_order[rank::world_size]
                else:
                    rank_indices = order

                initial_window_offset = start_window_cursor if epoch == start_epoch else 0
                totals: Counter[str] = (
                    Counter(resume_epoch_totals)
                    if (epoch == start_epoch and initial_window_offset > 0)
                    else Counter()
                )
                counts: Counter[str] = (
                    Counter(resume_epoch_counts)
                    if (epoch == start_epoch and initial_window_offset > 0)
                    else Counter()
                )
                last_muon_norm = 0.0
                last_adamw_norm = 0.0
                last_lr = lr
                pending_epoch_rec: dict[str, Any] | None = None
                mid_epoch_preempted = False
                is_horizon_end = False
                preempt_now = False
                closing_next_epoch = epoch + 1
                closing_next_cursor = 0

                epoch_dataset = SpeculaPretrainDataset(
                    records,
                    pupil,
                    names,
                    cfg.modes,
                    command_tokens=cfg.command_tokens,
                    patch_grid=cfg.patch_grid,
                    subaperture_pitch_m=args.subaperture_pitch_m,
                    cadence_s=args.cadence_s,
                    command_delay_steps=args.command_delay_steps,
                    mask_fraction=args.mask_fraction,
                    source_dropout=args.source_dropout,
                    max_targets=args.max_targets,
                    seed=args.seed,
                    epoch=epoch,
                    indices=rank_indices[initial_window_offset:],
                )
                epoch_loader = build_specula_dataloader(
                    epoch_dataset,
                    num_workers=raw_num_workers,
                    device=device,
                )
                loader_iter = iter(epoch_loader)
                nb = device.type == "cuda"
                try:
                    for window_start in range(initial_window_offset, len(rank_indices), grad_accum):
                        if (
                            schedule_mode == "wsd"
                            and not saved_stable
                            and 0 < cooldown_start < total_updates
                            and global_step >= cooldown_start
                        ):
                            mid_for_stable = (
                                _reduce_source_counters(totals, counts, source_keys, device, distributed)
                                if window_start > 0
                                else None
                            )
                            saved_stable = True
                            if main_process:
                                _atomic_save_checkpoint(
                                    _make_state(epoch, window_start, mid_for_stable), stable_path
                                )
                            if distributed:
                                dist.barrier()

                        window = rank_indices[window_start : window_start + grad_accum]
                        k_window = len(window)
                        is_epoch_last_window = (window_start + grad_accum) >= len(rank_indices)
                        window_totals: Counter[str] = Counter()
                        window_counts: Counter[str] = Counter()
                        window_loss_sum = 0.0
                        zero_optimizers(muon, adamw)

                        for micro_idx in range(k_window):
                            is_last_micro = micro_idx == k_window - 1
                            sync_ctx = (
                                forward_model.no_sync()
                                if (isinstance(forward_model, DDP) and not is_last_micro)
                                else nullcontext()
                            )
                            batch_item = next(loader_iter)
                            frames = batch_item["frames"].to(device, non_blocking=nb)
                            commands = batch_item["commands"].to(device, non_blocking=nb)
                            telemetry = _move_telemetry_to_device(batch_item["telemetry"], device)
                            speed = float(batch_item["max_wind_mps"])
                            with sync_ctx:
                                with _sdpa_backend_context(device), torch.autocast(
                                    device.type,
                                    dtype=torch.bfloat16,
                                    enabled=use_bf16,
                                ):
                                    result = forward_model(
                                        frames,
                                        speed,
                                        dm_commands=commands,
                                        telemetry=telemetry,
                                        source_dropout=args.source_dropout,
                                        subaperture_pitch_m=args.subaperture_pitch_m,
                                        cadence_s=args.cadence_s,
                                        mask_fraction=args.mask_fraction,
                                        max_targets=args.max_targets,
                                        precomputed_mask=batch_item["mask"],
                                    )
                                scaled_loss = result["loss"] / float(k_window)
                                scaled_loss.backward()
                            window_loss_sum += float(result["loss"].item())

                            for name, value in result["losses"].items():
                                val_f = float(value.item())
                                totals[name] += val_f
                                counts[name] += 1
                                window_totals[name] += val_f
                                window_counts[name] += 1

                        step_s = global_step
                        last_lr = psfr_schedule_lr(
                            step_s,
                            total_updates,
                            lr=lr,
                            schedule=schedule_mode,
                            warmup_fraction=warmup_fraction,
                            cooldown_fraction=cooldown_fraction,
                            min_lr_ratio=min_lr_ratio,
                            warn_on_cosine=False,
                        )
                        set_all_lrs(last_lr, muon, adamw)
                        last_muon_norm, last_adamw_norm = clip_psfr_grad_norms(
                            muon,
                            adamw,
                            max_norm=clip_grad,
                        )
                        muon.step()
                        adamw.step()
                        global_step = step_s + 1
                        is_horizon_end = global_step >= total_updates
                        is_closing_window = is_epoch_last_window or is_horizon_end

                        step_phase = _step_schedule_phase(step_s, warmup_steps, cooldown_start, schedule_mode)
                        update_rec: dict[str, Any] | None = None
                        if main_process:
                            update_rec = {
                                "global_step": step_s,
                                "epoch": epoch + 1,
                                "lr": float(last_lr),
                                "schedule_phase": step_phase,
                                "muon_grad_norm": float(last_muon_norm),
                                "adamw_grad_norm": float(last_adamw_norm),
                                "train_losses": {
                                    k: float(window_totals[k] / window_counts[k])
                                    for k in source_keys
                                    if window_counts[k] > 0
                                },
                            }
                            if step_s == 0 or step_s % LAYERSCALE_LOG_INTERVAL == 0 or step_s == total_updates - 1:
                                update_rec["layerscale_rms"] = compute_layerscale_rms(base_trainer)
                            _log_pretrain_step_tb(
                                tb_writer,
                                update_rec,
                                loss_total=window_loss_sum / float(k_window),
                            )

                        if (
                            val_every_steps > 0
                            and val_records is not None
                            and global_step % val_every_steps == 0
                            and not is_closing_window
                        ):
                            mid_reduced_val, mid_mean_val_loss = _evaluate_pretrain_validation(
                                base_trainer,
                                val_records,
                                pupil,
                                names,
                                cfg.modes,
                                subaperture_pitch_m=args.subaperture_pitch_m,
                                cadence_s=args.cadence_s,
                                command_delay_steps=args.command_delay_steps,
                                mask_fraction=args.mask_fraction,
                                source_dropout=args.source_dropout,
                                max_targets=args.max_targets,
                                seed=args.seed,
                                device=device,
                                use_bf16=use_bf16,
                                rank=rank,
                                world_size=world_size,
                                distributed=distributed,
                            )
                            if math.isfinite(mid_mean_val_loss) and mid_mean_val_loss < best_val_loss:
                                best_val_loss = mid_mean_val_loss
                                mid_val_running = _reduce_source_counters(
                                    totals, counts, source_keys, device, distributed
                                )
                                if main_process:
                                    _atomic_save_checkpoint(
                                        _make_state(epoch, window_start + grad_accum, mid_val_running),
                                        best_path,
                                    )
                            if main_process and update_rec is not None:
                                update_rec["val_metrics"] = {
                                    "mean_val_loss": float(mid_mean_val_loss),
                                    **{
                                        name: float(loss_sum / cnt)
                                        for name, (loss_sum, cnt) in sorted(mid_reduced_val.items())
                                    },
                                }
                                if tb_writer is not None:
                                    if math.isfinite(mid_mean_val_loss):
                                        tb_writer.add_scalar(
                                            "val/loss_mean", float(mid_mean_val_loss), global_step=step_s
                                        )
                                    for name, (loss_sum, cnt) in sorted(mid_reduced_val.items()):
                                        val_src = float(loss_sum / cnt)
                                        if math.isfinite(val_src):
                                            tb_writer.add_scalar(f"val/loss_{name}", val_src, global_step=step_s)
                                    tb_writer.flush()
                                mid_val_parts = ", ".join(
                                    f"{name}={loss_sum / cnt:.6g} ({cnt} exposures)"
                                    for name, (loss_sum, cnt) in sorted(mid_reduced_val.items())
                                )
                                print(
                                    f"Step {global_step}/{total_updates} mid-epoch val MSE: "
                                    f"{mid_val_parts} (mean={mid_mean_val_loss:.6g})",
                                    flush=True,
                                )
                            if distributed:
                                dist.barrier()

                        if main_process and update_rec is not None:
                            if is_closing_window:
                                pending_epoch_rec = update_rec
                            else:
                                _append_history_line(history_path, update_rec)

                        if probes_active and step_s in probe_step_set:
                            if main_process:
                                assert probe_pretrain_target is not None
                                probe_payload = _capture_pretrain_probe(
                                    base_trainer,
                                    probe_pretrain_target[0],
                                    probe_pretrain_target[1],
                                    pupil,
                                    names,
                                    cfg.modes,
                                    subaperture_pitch_m=args.subaperture_pitch_m,
                                    cadence_s=args.cadence_s,
                                    command_delay_steps=args.command_delay_steps,
                                    mask_fraction=args.mask_fraction,
                                    source_dropout=args.source_dropout,
                                    max_targets=args.max_targets,
                                    seed=args.seed,
                                    step_idx=step_s,
                                    epoch_one_based=epoch + 1,
                                    lr=last_lr,
                                    schedule_phase=step_phase,
                                    device=device,
                                )
                                _atomic_save_probe_npz(probes_dir, step_s, probe_payload)
                                if tb_writer is not None:
                                    log_pretrain_probe_to_tensorboard(
                                        tb_writer,
                                        probe_payload,
                                        step_idx=step_s,
                                    )
                            if distributed:
                                dist.barrier()

                        preempt_now = preempt.sync_across_ranks(device, distributed)
                        if is_closing_window:
                            closing_next_epoch = epoch + 1 if is_epoch_last_window else epoch
                            closing_next_cursor = 0 if is_epoch_last_window else (window_start + grad_accum)
                            break

                        if (save_every_steps > 0 and global_step % save_every_steps == 0) or preempt_now:
                            mid_reduced = _reduce_source_counters(
                                totals, counts, source_keys, device, distributed
                            )
                            next_cursor = window_start + grad_accum
                            if (
                                schedule_mode == "wsd"
                                and not saved_stable
                                and 0 < cooldown_start < total_updates
                                and global_step == cooldown_start
                            ):
                                saved_stable = True
                                if main_process:
                                    _atomic_save_checkpoint(
                                        _make_state(epoch, next_cursor, mid_reduced), stable_path
                                    )
                            mid_state = _make_state(epoch, next_cursor, mid_reduced)
                            if main_process:
                                _atomic_save_checkpoint(mid_state, checkpoint_path)
                                if tb_writer is not None:
                                    tb_writer.flush()
                            if distributed:
                                dist.barrier()
                            last_state = mid_state
                        if preempt_now:
                            mid_epoch_preempted = True
                            break
                finally:
                    del loader_iter, epoch_loader

                if mid_epoch_preempted:
                    break

                reduced_train = _reduce_source_counters(totals, counts, source_keys, device, distributed)

                val_summary = ""
                improved_best = False
                reduced_val: dict[str, tuple[float, int]] | None = None
                mean_val_loss = math.nan
                if val_records is not None:
                    reduced_val, mean_val_loss = _evaluate_pretrain_validation(
                        base_trainer,
                        val_records,
                        pupil,
                        names,
                        cfg.modes,
                        subaperture_pitch_m=args.subaperture_pitch_m,
                        cadence_s=args.cadence_s,
                        command_delay_steps=args.command_delay_steps,
                        mask_fraction=args.mask_fraction,
                        source_dropout=args.source_dropout,
                        max_targets=args.max_targets,
                        seed=args.seed,
                        device=device,
                        use_bf16=use_bf16,
                        rank=rank,
                        world_size=world_size,
                        distributed=distributed,
                    )
                    if math.isfinite(mean_val_loss) and mean_val_loss < best_val_loss:
                        best_val_loss = mean_val_loss
                        improved_best = True
                    val_parts = ", ".join(
                        f"{name}={loss_sum / cnt:.6g} ({cnt} exposures)"
                        for name, (loss_sum, cnt) in sorted(reduced_val.items())
                    )
                    val_summary = f" | val MSE: {val_parts} (mean={mean_val_loss:.6g})"

                if main_process and pending_epoch_rec is not None:
                    if closing_next_cursor == 0:
                        pending_epoch_rec["epoch_end"] = True
                    else:
                        pending_epoch_rec["horizon_end"] = True
                    pending_epoch_rec["train_epoch_losses"] = {
                        name: float(loss_sum / cnt)
                        for name, (loss_sum, cnt) in sorted(reduced_train.items())
                    }
                    if reduced_val is not None:
                        pending_epoch_rec["val_metrics"] = {
                            "mean_val_loss": float(mean_val_loss),
                            **{
                                name: float(loss_sum / cnt)
                                for name, (loss_sum, cnt) in sorted(reduced_val.items())
                            },
                        }
                        if tb_writer is not None:
                            val_step = int(pending_epoch_rec["global_step"])
                            if math.isfinite(mean_val_loss):
                                tb_writer.add_scalar("val/loss_mean", float(mean_val_loss), global_step=val_step)
                            for name, (loss_sum, cnt) in sorted(reduced_val.items()):
                                val_src = float(loss_sum / cnt)
                                if math.isfinite(val_src):
                                    tb_writer.add_scalar(f"val/loss_{name}", val_src, global_step=val_step)
                    _append_history_line(history_path, pending_epoch_rec)

                closing_running = reduced_train if closing_next_cursor > 0 else None
                if (
                    schedule_mode == "wsd"
                    and not saved_stable
                    and 0 < cooldown_start < total_updates
                    and global_step == cooldown_start
                ):
                    saved_stable = True
                    if main_process:
                        _atomic_save_checkpoint(
                            _make_state(closing_next_epoch, closing_next_cursor, closing_running),
                            stable_path,
                        )

                state = _make_state(closing_next_epoch, closing_next_cursor, closing_running)
                if main_process:
                    _atomic_save_checkpoint(state, checkpoint_path)
                    if improved_best:
                        _atomic_save_checkpoint(state, best_path)
                    if tb_writer is not None:
                        tb_writer.flush()
                    metrics = ", ".join(
                        f"{name}={loss_sum / cnt:.6g} ({cnt} exposures)"
                        for name, (loss_sum, cnt) in sorted(reduced_train.items())
                    )
                    print(
                        f"Epoch {epoch + 1} masked reconstruction MSE: {metrics}{val_summary} "
                        f"[lr={last_lr:.3e}, muon_grad={last_muon_norm:.3g}, adamw_grad={last_adamw_norm:.3g}]",
                        flush=True,
                    )
                if distributed:
                    dist.barrier()
                last_state = state
                if is_horizon_end or preempt_now:
                    break

            return last_state
    finally:
        if tb_writer is not None:
            try:
                tb_writer.flush()
            finally:
                tb_writer.close()
        cleanup_distributed(distributed)


def _new_pretrain_eval_accumulator(modes: int) -> dict[str, torch.Tensor]:
    return {
        "dm_sq_err_sum": torch.zeros(int(modes), dtype=torch.float64),
        "dm_norm_sq_err_sum": torch.zeros(1, dtype=torch.float64),
        "dm_frame_count": torch.zeros(1, dtype=torch.int64),
        "spots_asinh_sq_err_sum": torch.zeros(1, dtype=torch.float64),
        "spots_elec_sq_err_sum": torch.zeros(1, dtype=torch.float64),
        "spots_pixel_count": torch.zeros(1, dtype=torch.int64),
        "num_exposures": torch.zeros(1, dtype=torch.int64),
    }


def accumulate_pretrain_eval_step(
    accum: dict[str, torch.Tensor],
    *,
    result: dict[str, Any],
    frames: torch.Tensor,
    commands: torch.Tensor,
    command_scale: torch.Tensor,
    patch_grid: int,
    dm_prediction_offset_nm: torch.Tensor | None = None,
) -> None:
    """Accumulate exact float64/int64 sufficient statistics for one MultiMAE or DM-dropout evaluation step."""
    from ultimate_project.models.psfr import detector_spots, select_rows

    mask = result["mask"]
    pred_asinh = result["predicted_asinh_electrons"].detach().to(device="cpu", dtype=torch.float64)
    true_pixels = (
        detector_spots(frames, patch_grid, mask.target_frames, mask.target_patches)
        .detach()
        .to(device="cpu", dtype=torch.float64)
    )
    asinh_diff = pred_asinh - torch.asinh(true_pixels)
    elec_diff = torch.sinh(pred_asinh.clamp(-80.0, 80.0)) - true_pixels
    accum["spots_asinh_sq_err_sum"] += (asinh_diff * asinh_diff).sum()
    accum["spots_elec_sq_err_sum"] += (elec_diff * elec_diff).sum()
    accum["spots_pixel_count"] += int(pred_asinh.numel())
    accum["num_exposures"] += int(frames.shape[0])

    hid_dm_rows = result["hidden_rows"].get("dm")
    if (
        hid_dm_rows is not None
        and int(hid_dm_rows.shape[1]) > 0
        and "dm" in result["telemetry_predictions"]
    ):
        pred_dm_nm = result["telemetry_predictions"]["dm"].detach().to(device="cpu", dtype=torch.float64)
        if dm_prediction_offset_nm is not None:
            pred_dm_nm = pred_dm_nm + dm_prediction_offset_nm.detach().to(device="cpu", dtype=torch.float64)
        true_dm_nm = select_rows(commands, hid_dm_rows).detach().to(device="cpu", dtype=torch.float64)
        diff_nm = pred_dm_nm - true_dm_nm
        accum["dm_sq_err_sum"] += (diff_nm * diff_nm).sum(dim=(0, 1))
        scale_f64 = command_scale.detach().to(device="cpu", dtype=torch.float64)
        diff_norm = diff_nm / scale_f64
        accum["dm_norm_sq_err_sum"] += (diff_norm * diff_norm).sum()
        accum["dm_frame_count"] += int(hid_dm_rows.shape[0] * hid_dm_rows.shape[1])


def _reduce_pretrain_eval_accumulator(
    accum: dict[str, torch.Tensor],
    *,
    device: torch.device,
    distributed: bool,
) -> None:
    if not distributed or not dist.is_available() or not dist.is_initialized():
        return
    reduce_dev = device if device.type == "cuda" else torch.device("cpu")
    dm_sq = accum["dm_sq_err_sum"].to(device=reduce_dev, dtype=torch.float64)
    dist.all_reduce(dm_sq, op=dist.ReduceOp.SUM)
    accum["dm_sq_err_sum"] = dm_sq.to(device="cpu")

    f64_scalars = torch.stack(
        [
            accum["dm_norm_sq_err_sum"][0],
            accum["spots_asinh_sq_err_sum"][0],
            accum["spots_elec_sq_err_sum"][0],
        ]
    ).to(device=reduce_dev, dtype=torch.float64)
    dist.all_reduce(f64_scalars, op=dist.ReduceOp.SUM)
    f64_cpu = f64_scalars.to(device="cpu")
    accum["dm_norm_sq_err_sum"][0] = f64_cpu[0]
    accum["spots_asinh_sq_err_sum"][0] = f64_cpu[1]
    accum["spots_elec_sq_err_sum"][0] = f64_cpu[2]

    i64_counts = torch.stack(
        [
            accum["dm_frame_count"][0],
            accum["spots_pixel_count"][0],
            accum["num_exposures"][0],
        ]
    ).to(device=reduce_dev, dtype=torch.int64)
    dist.all_reduce(i64_counts, op=dist.ReduceOp.SUM)
    i64_cpu = i64_counts.to(device="cpu")
    accum["dm_frame_count"][0] = i64_cpu[0]
    accum["spots_pixel_count"][0] = i64_cpu[1]
    accum["num_exposures"][0] = i64_cpu[2]


def _modal_band_summaries(dm_mode_rmse_nm: np.ndarray) -> dict[str, dict[str, Any]]:
    n_modes = int(dm_mode_rmse_nm.shape[0])
    if n_modes <= 0:
        return {}
    if n_modes >= 200:
        bands = [("low", 0, 50), ("mid", 50, 200), ("high", 200, n_modes)]
    elif n_modes >= 3:
        b1 = max(1, n_modes // 3)
        b2 = max(b1 + 1, (2 * n_modes) // 3)
        bands = [("low", 0, b1), ("mid", b1, b2), ("high", b2, n_modes)]
    else:
        bands = [("all", 0, n_modes)]
    out: dict[str, dict[str, Any]] = {}
    mse = dm_mode_rmse_nm.astype(np.float64) ** 2
    for label, start, stop in bands:
        sl = mse[start:stop]
        if sl.size == 0 or not np.all(np.isfinite(sl)):
            rss = math.nan
            rms = math.nan
        else:
            rss = float(math.sqrt(float(np.sum(sl))))
            rms = float(math.sqrt(float(np.mean(sl))))
        out[label] = {
            "start_mode": int(start),
            "end_mode_exclusive": int(stop),
            "opd_rmse_nm": rms,
            "total_wavefront_rmse_nm": rss,
        }
    return out


def _finalize_pretrain_eval_bucket(
    accum: dict[str, torch.Tensor],
    command_scale_nm: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    n_modes = int(command_scale_nm.shape[0])
    dm_frames = int(accum["dm_frame_count"].item())
    spots_px = int(accum["spots_pixel_count"].item())
    n_exp = int(accum["num_exposures"].item())
    if dm_frames > 0:
        dm_sq = accum["dm_sq_err_sum"].numpy().astype(np.float64)
        dm_mode_rmse_nm = np.sqrt(dm_sq / float(dm_frames))
        dm_mode_norm_rmse = dm_mode_rmse_nm / command_scale_nm
        dm_opd_rmse_nm = float(math.sqrt(float(np.mean(dm_mode_rmse_nm**2))))
        dm_total_wf_rmse_nm = float(math.sqrt(float(np.sum(dm_mode_rmse_nm**2))))
        dm_norm_mse = float(accum["dm_norm_sq_err_sum"].item() / float(dm_frames * n_modes))
    else:
        dm_mode_rmse_nm = np.full(n_modes, np.nan, dtype=np.float64)
        dm_mode_norm_rmse = np.full(n_modes, np.nan, dtype=np.float64)
        dm_opd_rmse_nm = math.nan
        dm_total_wf_rmse_nm = math.nan
        dm_norm_mse = math.nan
    if spots_px > 0:
        spots_asinh_mse = float(accum["spots_asinh_sq_err_sum"].item() / float(spots_px))
        spots_elec_rmse = float(math.sqrt(accum["spots_elec_sq_err_sum"].item() / float(spots_px)))
    else:
        spots_asinh_mse = math.nan
        spots_elec_rmse = math.nan
    section: dict[str, Any] = {
        "dm_opd_rmse_nm": dm_opd_rmse_nm,
        "dm_total_wavefront_rmse_nm": dm_total_wf_rmse_nm,
        "dm_norm_mse": dm_norm_mse,
        "spots_asinh_mse": spots_asinh_mse,
        "spots_electrons_rmse": spots_elec_rmse,
        "dm_hidden_frames": dm_frames,
        "spots_hidden_pixels": spots_px,
        "num_exposures": n_exp,
        "modal_bands": _modal_band_summaries(dm_mode_rmse_nm),
        "dm_mode_rmse_nm": [float(x) for x in dm_mode_rmse_nm.tolist()],
        "dm_mode_norm_rmse": [float(x) for x in dm_mode_norm_rmse.tolist()],
    }
    return section, dm_mode_rmse_nm, dm_mode_norm_rmse


def _atomic_write_json_file(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_npz_file(arrays: dict[str, np.ndarray], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


@torch.inference_mode()
def run_psfr_pretrain_eval(
    args: Any,
    *,
    dm_prediction_offset_nm: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Run standalone DDP-sharded float64 MultiMAE and 100% DM-dropout evaluation on --val-manifest."""
    if bool(getattr(args, "resume", False)):
        raise ValueError("--eval-only and --resume are mutually exclusive")
    if getattr(args, "sobol_summary", None) is not None:
        raise ValueError("--eval-only and --sobol-summary are mutually exclusive")
    val_manifest_arg = getattr(args, "val_manifest", None)
    if val_manifest_arg is None:
        raise ValueError("--val-manifest is required with --eval-only")
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise ValueError(f"--eval-only requires an existing --checkpoint file: {checkpoint_path}")

    raw_frame_chunk = getattr(args, "frame_chunk", None)
    if raw_frame_chunk is not None and (isinstance(raw_frame_chunk, bool) or int(raw_frame_chunk) < 1):
        raise ValueError("frame-chunk must be a positive integer")
    psf_shape_loss = str(getattr(args, "psf_shape_loss", "hellinger")).strip().lower()
    if psf_shape_loss not in PSF_SHAPE_LOSS_CHOICES:
        raise ValueError(
            f"Unsupported psf-shape-loss {psf_shape_loss!r}; expected one of {PSF_SHAPE_LOSS_CHOICES}"
        )
    raw_val_wpo = getattr(args, "val_windows_per_obs", None)
    if raw_val_wpo is not None and (isinstance(raw_val_wpo, bool) or int(raw_val_wpo) < 1):
        raise ValueError("val-windows-per-obs must be a positive integer")
    val_windows_per_obs: int | None = int(raw_val_wpo) if raw_val_wpo is not None else None

    tb_logdir = getattr(args, "tb_logdir", None)
    if tb_logdir is not None:
        if not str(os.fspath(tb_logdir)).strip():
            raise ValueError("tb-logdir must be a non-empty path")
        ensure_tensorboard_available()

    eval_out_arg = getattr(args, "eval_output_dir", None)
    eval_output_dir = Path(eval_out_arg) if eval_out_arg is not None else Path("psfr_pretrain_eval")

    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if (
        not isinstance(saved, dict)
        or "settings" not in saved
        or "pretrainer" not in saved
        or "registered_pupil" not in saved["pretrainer"]
        or "command_scale" not in saved["pretrainer"]
    ):
        raise ValueError(f"Checkpoint {checkpoint_path} is not a valid TubeMaskPretrainer checkpoint")

    saved_settings = dict(saved["settings"])
    cfg_dict = _normalize_checkpoint_config_dict(saved_settings["config"])
    if raw_frame_chunk is not None:
        cfg_dict["frame_chunk"] = int(raw_frame_chunk)
    cfg = ExposureConfig(**cfg_dict)

    saved_pupil_t = saved["pretrainer"]["registered_pupil"].detach().cpu().float()
    pupil = saved_pupil_t.numpy()
    command_scale_t = saved["pretrainer"]["command_scale"].detach().cpu().float()
    if int(command_scale_t.numel()) != cfg.modes:
        raise ValueError(
            f"Checkpoint command_scale length {int(command_scale_t.numel())} != config modes {cfg.modes}"
        )

    saved_features = {
        str(k): int(v) for k, v in dict(saved_settings.get("telemetry_features", {})).items()
    }
    names = sorted(saved_features.keys())
    adapters: dict[str, TelemetryAdapter] = {}
    for name in names:
        t_scale = saved["pretrainer"].get(f"encoder.telemetry_adapters.{name}.target_scale")
        scale_val = (
            t_scale.detach().cpu()
            if t_scale is not None
            else torch.ones(saved_features[name], dtype=torch.float32)
        )
        adapters[name] = TelemetryAdapter(saved_features[name], cfg.dim, target_scale=scale_val)

    raw_pitch = getattr(args, "subaperture_pitch_m", None)
    if raw_pitch is not None:
        pitch_m = float(raw_pitch)
        if not math.isfinite(pitch_m) or pitch_m <= 0.0:
            raise ValueError("subaperture-pitch-m must be finite and positive")
    else:
        pitch_m = float(saved_settings["pitch_m"])
    cadence_s = float(saved_settings.get("cadence_s", 0.002))
    command_delay_steps = int(saved_settings.get("command_delay_steps", 1))
    mask_fraction = float(saved_settings.get("mask_fraction", 0.75))
    source_dropout = float(saved_settings.get("source_dropout", 0.15))
    max_targets = int(saved_settings.get("max_targets", 256))
    raw_seed = getattr(args, "seed", None)
    eval_seed = int(raw_seed) if raw_seed is not None else int(saved_settings.get("seed", 19))

    max_wind_mps = getattr(args, "max_wind_mps", None)
    val_all = read_exposures(Path(val_manifest_arg), max_wind_mps)
    if getattr(args, "manifest", None) is not None:
        train_all = read_exposures(Path(args.manifest), max_wind_mps)
        validate_disjoint_exposure_splits(train_all, val_all)
    # Do NOT inherit saved["settings"]["val_windows_per_obs"] under --eval-only.
    val_records = subsample_validation_records(val_all, val_windows_per_obs)

    val_pupil = exposure_pupil(val_records[0][0])
    if not torch.equal(torch.as_tensor(val_pupil, dtype=torch.float32), saved_pupil_t):
        raise ValueError("Validation manifest pupil differs from checkpoint registered_pupil")

    all_campaigns = sorted({exposure_campaign(p) or "unknown" for p, _ in val_records})

    distributed, rank, _local_rank, world_size, device = setup_distributed(getattr(args, "device", "auto"))
    main_process = is_main_process(rank)
    tb_writer: Any = None
    try:
        if device.type == "mps":
            check_mps_bf16()
        use_bf16 = device.type == "mps" or (device.type == "cuda" and torch.cuda.is_bf16_supported())

        science = PSFReconstructionTransformer(
            pupil,
            cfg,
            telemetry_adapters=adapters,
            command_scale=command_scale_t,
        )
        base_trainer = TubeMaskPretrainer(science, command_scale=command_scale_t)
        del science
        pretrainer_sd = dict(saved["pretrainer"])
        pretrainer_sd.setdefault(
            "encoder.spatial.command_scale",
            torch.ones(cfg.modes, dtype=torch.float32),
        )
        base_trainer.load_state_dict(pretrainer_sd, strict=True)
        base_trainer = base_trainer.to(device).eval()

        regimes = ("multimae", "full_dm_dropout")
        buckets = ("all", *all_campaigns)
        accums: dict[tuple[str, str], dict[str, torch.Tensor]] = {
            (r, b): _new_pretrain_eval_accumulator(cfg.modes) for r in regimes for b in buckets
        }

        for val_idx in range(rank, len(val_records), world_size):
            path, speed = val_records[val_idx]
            camp = exposure_campaign(path) or "unknown"
            frames, commands, telemetry = _load_exposure_inputs(
                path,
                pupil,
                names,
                cfg.modes,
                cadence_s,
                command_delay_steps,
                device,
            )
            generator = torch.Generator(device=device).manual_seed(eval_seed + 1_000_003 + val_idx)
            with _sdpa_backend_context(device), torch.autocast(
                device.type,
                dtype=torch.bfloat16,
                enabled=use_bf16,
            ):
                res_mm = base_trainer(
                    frames,
                    speed,
                    dm_commands=commands,
                    telemetry=telemetry,
                    source_dropout=source_dropout,
                    subaperture_pitch_m=pitch_m,
                    cadence_s=cadence_s,
                    mask_fraction=mask_fraction,
                    max_targets=max_targets,
                    generator=generator,
                )
            dmdrop_vis = dict(res_mm["visible_rows"])
            dmdrop_hid = dict(res_mm["hidden_rows"])
            dmdrop_vis["dm"] = torch.empty((1, 0), dtype=torch.long, device=device)
            dmdrop_hid["dm"] = torch.arange(frames.shape[1], dtype=torch.long, device=device).unsqueeze(0)
            dmdrop_mask = {
                "visible": res_mm["mask"].visible,
                "target_frames": res_mm["mask"].target_frames,
                "target_patches": res_mm["mask"].target_patches,
                "tube_frames": res_mm["mask"].tube_frames,
                "visible_rows": dmdrop_vis,
                "hidden_rows": dmdrop_hid,
            }
            with _sdpa_backend_context(device), torch.autocast(
                device.type,
                dtype=torch.bfloat16,
                enabled=use_bf16,
            ):
                res_drop = base_trainer(
                    frames,
                    speed,
                    dm_commands=commands,
                    telemetry=telemetry,
                    source_dropout=source_dropout,
                    subaperture_pitch_m=pitch_m,
                    cadence_s=cadence_s,
                    mask_fraction=mask_fraction,
                    max_targets=max_targets,
                    precomputed_mask=dmdrop_mask,
                )

            for regime, res in (("multimae", res_mm), ("full_dm_dropout", res_drop)):
                for bucket in ("all", camp):
                    accumulate_pretrain_eval_step(
                        accums[(regime, bucket)],
                        result=res,
                        frames=frames,
                        commands=commands,
                        command_scale=command_scale_t,
                        patch_grid=cfg.patch_grid,
                        dm_prediction_offset_nm=dm_prediction_offset_nm,
                    )

        for regime in regimes:
            for bucket in buckets:
                _reduce_pretrain_eval_accumulator(
                    accums[(regime, bucket)],
                    device=device,
                    distributed=distributed,
                )

        command_scale_nm = command_scale_t.numpy().astype(np.float64)
        mm_all_dict, mm_all_rmse, mm_all_norm = _finalize_pretrain_eval_bucket(
            accums[("multimae", "all")], command_scale_nm
        )
        drop_all_dict, drop_all_rmse, drop_all_norm = _finalize_pretrain_eval_bucket(
            accums[("full_dm_dropout", "all")], command_scale_nm
        )

        by_campaign: dict[str, dict[str, Any]] = {}
        npz_payload: dict[str, np.ndarray] = {
            "command_scale_nm": command_scale_nm,
            "multimae_dm_mode_rmse_nm": mm_all_rmse,
            "multimae_dm_mode_norm_rmse": mm_all_norm,
            "multimae_dm_opd_rmse_nm": np.asarray(mm_all_dict["dm_opd_rmse_nm"], dtype=np.float64),
            "multimae_dm_total_wavefront_rmse_nm": np.asarray(
                mm_all_dict["dm_total_wavefront_rmse_nm"], dtype=np.float64
            ),
            "multimae_dm_norm_mse": np.asarray(mm_all_dict["dm_norm_mse"], dtype=np.float64),
            "multimae_spots_asinh_mse": np.asarray(mm_all_dict["spots_asinh_mse"], dtype=np.float64),
            "multimae_spots_electrons_rmse": np.asarray(
                mm_all_dict["spots_electrons_rmse"], dtype=np.float64
            ),
            "full_dm_dropout_dm_mode_rmse_nm": drop_all_rmse,
            "full_dm_dropout_dm_mode_norm_rmse": drop_all_norm,
            "full_dm_dropout_dm_opd_rmse_nm": np.asarray(drop_all_dict["dm_opd_rmse_nm"], dtype=np.float64),
            "full_dm_dropout_dm_total_wavefront_rmse_nm": np.asarray(
                drop_all_dict["dm_total_wavefront_rmse_nm"], dtype=np.float64
            ),
            "full_dm_dropout_dm_norm_mse": np.asarray(drop_all_dict["dm_norm_mse"], dtype=np.float64),
            "full_dm_dropout_spots_asinh_mse": np.asarray(
                drop_all_dict["spots_asinh_mse"], dtype=np.float64
            ),
            "full_dm_dropout_spots_electrons_rmse": np.asarray(
                drop_all_dict["spots_electrons_rmse"], dtype=np.float64
            ),
        }
        for camp in all_campaigns:
            c_mm_dict, c_mm_rmse, c_mm_norm = _finalize_pretrain_eval_bucket(
                accums[("multimae", camp)], command_scale_nm
            )
            c_drop_dict, c_drop_rmse, c_drop_norm = _finalize_pretrain_eval_bucket(
                accums[("full_dm_dropout", camp)], command_scale_nm
            )
            by_campaign[camp] = {
                "multimae": c_mm_dict,
                "full_dm_dropout": c_drop_dict,
            }
            npz_payload[f"by_campaign_{camp}_multimae_dm_mode_rmse_nm"] = c_mm_rmse
            npz_payload[f"by_campaign_{camp}_multimae_dm_mode_norm_rmse"] = c_mm_norm
            npz_payload[f"by_campaign_{camp}_full_dm_dropout_dm_mode_rmse_nm"] = c_drop_rmse
            npz_payload[f"by_campaign_{camp}_full_dm_dropout_dm_mode_norm_rmse"] = c_drop_norm

        ckpt_step = int(saved.get("global_step", 0))
        summary: dict[str, Any] = {
            "checkpoint": str(checkpoint_path.resolve()),
            "val_manifest": str(Path(val_manifest_arg).resolve()),
            "checkpoint_epoch": int(saved.get("epoch", 0)),
            "checkpoint_global_step": ckpt_step,
            "config": asdict(cfg),
            "eval_settings": {
                "pitch_m": pitch_m,
                "cadence_s": cadence_s,
                "command_delay_steps": command_delay_steps,
                "mask_fraction": mask_fraction,
                "source_dropout": source_dropout,
                "max_targets": max_targets,
                "seed": eval_seed,
                "val_windows_per_obs": val_windows_per_obs,
            },
            "num_exposures": int(mm_all_dict["num_exposures"]),
            "campaigns": all_campaigns,
            "command_scale_nm": [float(x) for x in command_scale_nm.tolist()],
            "multimae": mm_all_dict,
            "full_dm_dropout": drop_all_dict,
            "by_campaign": by_campaign,
        }

        if main_process:
            _atomic_write_json_file(summary, eval_output_dir / "summary.json")
            _atomic_write_npz_file(npz_payload, eval_output_dir / "metrics.npz")
            if tb_logdir is not None:
                tb_writer = create_psfr_summary_writer(tb_logdir, is_rank_zero=True)
                log_pretrain_eval_to_tensorboard(tb_writer, summary, step_idx=ckpt_step)
                tb_writer.flush()
            print(
                f"Pretrain eval ({summary['num_exposures']} exposures): "
                f"multimae dm_opd_rmse={mm_all_dict['dm_opd_rmse_nm']:.4g} nm "
                f"(total_wf={mm_all_dict['dm_total_wavefront_rmse_nm']:.4g} nm, "
                f"spots_asinh_mse={mm_all_dict['spots_asinh_mse']:.4g}, "
                f"spots_e_rmse={mm_all_dict['spots_electrons_rmse']:.4g} e-) | "
                f"full_dm_dropout dm_opd_rmse={drop_all_dict['dm_opd_rmse_nm']:.4g} nm "
                f"(total_wf={drop_all_dict['dm_total_wavefront_rmse_nm']:.4g} nm) "
                f"-> {eval_output_dir}",
                flush=True,
            )
        if distributed:
            dist.barrier()
        return summary
    finally:
        if tb_writer is not None:
            try:
                tb_writer.flush()
            finally:
                tb_writer.close()
        cleanup_distributed(distributed)


def _resolve_psf_use_commands(args: Any) -> bool:
    if bool(getattr(args, "no_psf_commands", False)):
        return False
    val = getattr(args, "psf_use_commands", True)
    if type(val) is not bool:
        raise ValueError("psf_use_commands must be a boolean")
    return val


def _resolve_psf_head(args: Any) -> str:
    val = getattr(args, "psf_head", "pixel_softmax")
    if type(val) is not str or val not in PSF_HEAD_CHOICES:
        raise ValueError("psf_head must be 'pixel_softmax', 'veran_otf', or 'unified_otf'")
    return val


def _validate_telemetry_names(raw_names: Any) -> list[str]:
    names = sorted(raw_names or [])
    if (
        len(set(names)) != len(names)
        or any(
            not isinstance(name, str)
            or not name.isidentifier()
            or name in {"dm", "spots"}
            or hasattr(torch.nn.ModuleDict(), name)
            for name in names
        )
    ):
        raise ValueError("Telemetry source names must be distinct identifiers available as module names")
    return names


def _parse_val_queries_spec(raw_val_queries: Any) -> int | str:
    if raw_val_queries is None:
        return 64
    if isinstance(raw_val_queries, bool):
        raise ValueError("val-queries must be a positive integer or 'all'")
    if isinstance(raw_val_queries, int):
        if raw_val_queries < 1:
            raise ValueError("val-queries must be a positive integer or 'all'")
        return raw_val_queries
    token = str(raw_val_queries).strip().lower()
    if token == "all":
        return "all"
    try:
        parsed = int(token)
    except ValueError as exc:
        raise ValueError("val-queries must be a positive integer or 'all'") from exc
    if parsed < 1:
        raise ValueError("val-queries must be a positive integer or 'all'")
    return parsed


def _shared_encoder_contract(settings: dict[str, Any]) -> dict[str, Any]:
    """Extract encoder-defining config and telemetry settings shared by pretraining and supervised runs."""
    enc_cfg = encoder_training_settings({"config": settings["config"]})["config"]
    return {
        "config": enc_cfg,
        "cadence_s": float(settings["cadence_s"]),
        "command_delay_steps": int(settings["command_delay_steps"]),
        "telemetry_features": {
            str(k): int(v) for k, v in dict(settings.get("telemetry_features", {})).items()
        },
    }


def _branch_compatible_settings(settings: dict[str, Any]) -> dict[str, Any]:
    """Strip lineage, loss-weight, freeze-warmup, and chunking fields allowed to change under --branch-from."""
    comparable = dict(settings)
    cfg_copy = _normalize_checkpoint_config_dict(comparable["config"])
    cfg_copy.pop("frame_chunk", None)
    cfg_copy.pop("otf_frame_chunk", None)
    comparable["config"] = cfg_copy
    for key in (
        "pretrained_encoder",
        "branched_from",
        "freeze_encoder_epochs",
        "consistency_weight",
        "veran_phase_anchor_weight",
        "veran_fov_smooth_weight",
        "phase_weight",
        "shape_weight",
        "flux_weight",
        "psf_shape_loss",
        "val_queries",
        "val_windows_per_obs",
        "phase_rms",
    ):
        comparable.pop(key, None)
    return comparable


def _branch_compatible_schedule(schedule: dict[str, Any]) -> dict[str, Any]:
    """Extract schedule invariants that must match when branching from a checkpoint."""
    comparable = dict(schedule)
    comparable.setdefault("beta1", 0.9)
    comparable.setdefault("muon_momentum", 0.95)
    for key in ("total_updates", "max_steps", "freeze_encoder_epochs", "grad_accum", "val_every_steps"):
        comparable.pop(key, None)
    return comparable


@torch.inference_mode()
def _evaluate_supervised_validation(
    base_model: PSFReconstructionTransformer,
    val_records: list[Path],
    pupil: np.ndarray,
    names: list[str],
    modes: int,
    *,
    cadence_s: float,
    command_delay_steps: int,
    command_mode: str,
    phase_rms: float,
    val_queries: int | str,
    query_chunk: int,
    device: torch.device,
    use_bf16: bool | None = None,
    rank: int,
    world_size: int,
    distributed: bool,
) -> tuple[dict[str, tuple[float, int]], float]:
    """Evaluate canonical unweighted V_ref = L_phase + L_hellinger + L_flux in float32 via encode-once chunked queries."""
    if use_bf16 is None:
        use_bf16 = device.type == "mps" or (
            device.type == "cuda" and torch.cuda.is_bf16_supported()
        )
    was_training = base_model.training
    base_model.eval()
    totals: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    metric_keys = ["phase", "hellinger", "flux"]
    try:
        for val_idx in range(rank, len(val_records), world_size):
            path = val_records[val_idx]
            frames, commands, telemetry = _load_exposure_inputs(
                path,
                pupil,
                names,
                modes,
                cadence_s,
                command_delay_steps,
                device,
            )
            if command_mode == "zero":
                commands = torch.zeros_like(commands)
            target_phase, queries, target_stamps = exposure_phase_and_psf_queries(
                path,
                pupil,
                mode="val",
                num_fields=val_queries,
                device=device,
                frames_expected=frames.shape[1],
            )
            is_unified_val = isinstance(base_model.psf_decoder, UnifiedVeranFieldPSFDecoder)
            with _sdpa_backend_context(device), torch.autocast(
                device.type,
                dtype=torch.bfloat16,
                enabled=use_bf16,
            ):
                memory = base_model.encode(frames, commands, telemetry=telemetry)
                if is_unified_val:
                    phase_opt: torch.Tensor | None = None
                    psf_parts: list[torch.Tensor] = []
                    for q_chunk in queries.split(query_chunk, dim=1):
                        if phase_opt is None and bool(
                            (q_chunk[..., :2].detach().abs() <= 1e-6).all(dim=-1).any(dim=1).all()
                        ):
                            psf_c, oa_c = base_model.psf_decoder(
                                memory, q_chunk, return_on_axis_phase=True
                            )
                            psf_parts.append(psf_c.float())
                            phase_opt = oa_c.float()
                        else:
                            psf_parts.append(base_model.psf_decoder(memory, q_chunk).float())
                    phase_pred = (
                        base_model.decode_phase(memory).float() if phase_opt is None else phase_opt
                    )
                else:
                    phase_pred = base_model.decode_phase(memory).float()
                    psf_parts = [
                        base_model.psf_decoder(memory, q_chunk).float()
                        for q_chunk in queries.split(query_chunk, dim=1)
                    ]
            psf_pred = torch.cat(psf_parts, dim=1).float()
            phase_pred = phase_pred.float()
            l_phase, l_hellinger, l_flux = supervised_losses(
                {"phase_j_rad": phase_pred, "psf": psf_pred},
                target_phase,
                target_stamps,
                base_model.pupil,
                phase_rms=phase_rms,
                shape_loss="hellinger",
            )
            totals["phase"] += float(l_phase.item())
            totals["hellinger"] += float(l_hellinger.item())
            totals["flux"] += float(l_flux.item())
            for k in metric_keys:
                counts[k] += 1
    finally:
        if was_training:
            base_model.train()

    reduced = _reduce_source_counters(totals, counts, metric_keys, device, distributed)
    if all(k in reduced for k in metric_keys):
        v_ref = float(sum(reduced[k][0] / reduced[k][1] for k in metric_keys))
    else:
        v_ref = math.nan
    return reduced, v_ref


def run_psfr_train(args: Any) -> dict[str, Any]:
    """Train PSFReconstructionTransformer on supervised SPECULA exposures with WSD, transfer, and branching."""
    epochs = int(getattr(args, "epochs", 1))
    if isinstance(getattr(args, "epochs", 1), bool) or epochs < 1:
        raise ValueError("epochs must be positive")

    cadence_s = float(getattr(args, "cadence_s", 0.002))
    if isinstance(getattr(args, "cadence_s", 0.002), bool) or not math.isfinite(cadence_s) or cadence_s <= 0.0:
        raise ValueError("cadence-s must be finite and positive")

    command_delay_steps = int(getattr(args, "command_delay_steps", 1))
    if isinstance(getattr(args, "command_delay_steps", 1), bool) or command_delay_steps < 0:
        raise ValueError("command-delay-steps must be nonnegative")

    command_mode = str(getattr(args, "command_mode", "real")).strip().lower()
    if command_mode not in COMMAND_MODE_CHOICES:
        raise ValueError(f"Unsupported command-mode {command_mode!r}; expected one of {COMMAND_MODE_CHOICES}")

    psf_shape_loss = str(getattr(args, "psf_shape_loss", "hellinger")).strip().lower()
    if psf_shape_loss not in PSF_SHAPE_LOSS_CHOICES:
        raise ValueError(
            f"Unsupported psf-shape-loss {psf_shape_loss!r}; expected one of {PSF_SHAPE_LOSS_CHOICES}"
        )

    phase_weight = float(getattr(args, "phase_weight", 1.0))
    shape_weight = float(getattr(args, "shape_weight", 1.0))
    flux_weight = float(getattr(args, "flux_weight", 1.0))
    consistency_weight = float(getattr(args, "consistency_weight", 0.0))
    raw_veran_anchor = getattr(args, "veran_phase_anchor_weight", 0.0)
    raw_veran_fov = getattr(args, "veran_fov_smooth_weight", 0.0)
    if isinstance(raw_veran_anchor, bool):
        raise ValueError("veran-phase-anchor-weight must be finite and nonnegative")
    if isinstance(raw_veran_fov, bool):
        raise ValueError("veran-fov-smooth-weight must be finite and nonnegative")
    veran_phase_anchor_weight = float(raw_veran_anchor)
    veran_fov_smooth_weight = float(raw_veran_fov)
    for w_name, w_val in (
        ("phase-weight", phase_weight),
        ("shape-weight", shape_weight),
        ("flux-weight", flux_weight),
        ("consistency-weight", consistency_weight),
        ("veran-phase-anchor-weight", veran_phase_anchor_weight),
        ("veran-fov-smooth-weight", veran_fov_smooth_weight),
    ):
        if not math.isfinite(w_val) or w_val < 0.0:
            raise ValueError(f"{w_name} must be finite and nonnegative")
    if phase_weight + shape_weight + flux_weight + consistency_weight <= 0.0:
        raise ValueError("At least one loss weight must be positive")

    lr, beta1, muon_momentum, weight_decay = _resolve_psfr_optim_hyperparams(args)
    encoder_lr_scale = float(getattr(args, "encoder_lr_scale", 1.0))
    if (
        isinstance(getattr(args, "encoder_lr_scale", 1.0), bool)
        or not math.isfinite(encoder_lr_scale)
        or encoder_lr_scale <= 0.0
    ):
        raise ValueError("encoder-lr-scale must be a finite positive float")

    raw_freeze_epochs = getattr(args, "freeze_encoder_epochs", 0)
    if isinstance(raw_freeze_epochs, bool) or int(raw_freeze_epochs) < 0:
        raise ValueError("freeze-encoder-epochs must be a nonnegative integer")
    freeze_encoder_epochs = int(raw_freeze_epochs)

    clip_grad = float(getattr(args, "clip_grad", 1.0))
    if not math.isfinite(clip_grad) or clip_grad < 0.0:
        raise ValueError("clip-grad must be finite and nonnegative")

    raw_grad_accum = getattr(args, "grad_accum", None)
    if raw_grad_accum is not None and (isinstance(raw_grad_accum, bool) or int(raw_grad_accum) < 1):
        raise ValueError("grad-accum must be a positive integer")

    raw_query_chunk = getattr(args, "query_chunk", 256)
    if isinstance(raw_query_chunk, bool) or int(raw_query_chunk) < 1:
        raise ValueError("query-chunk must be a positive integer")
    query_chunk = int(raw_query_chunk)
    raw_frame_chunk = getattr(args, "frame_chunk", None)
    if raw_frame_chunk is not None and (isinstance(raw_frame_chunk, bool) or int(raw_frame_chunk) < 1):
        raise ValueError("frame-chunk must be a positive integer")
    psf_shape_loss = str(getattr(args, "psf_shape_loss", "hellinger")).strip().lower()
    if psf_shape_loss not in PSF_SHAPE_LOSS_CHOICES:
        raise ValueError(
            f"Unsupported psf-shape-loss {psf_shape_loss!r}; expected one of {PSF_SHAPE_LOSS_CHOICES}"
        )
    raw_num_workers = getattr(args, "num_workers", None)
    if raw_num_workers is not None:
        resolve_specula_num_workers(raw_num_workers, "cpu")
    raw_val_wpo = getattr(args, "val_windows_per_obs", None)
    if raw_val_wpo is not None and (isinstance(raw_val_wpo, bool) or int(raw_val_wpo) < 1):
        raise ValueError("val-windows-per-obs must be a positive integer")
    raw_save_every_steps = getattr(args, "save_every_steps", 250)
    if isinstance(raw_save_every_steps, bool) or int(raw_save_every_steps) < 0:
        raise ValueError("save-every-steps must be a nonnegative integer")
    save_every_steps = int(raw_save_every_steps)
    raw_val_every_steps = getattr(args, "val_every_steps", 0)
    if isinstance(raw_val_every_steps, bool) or int(raw_val_every_steps) < 0:
        raise ValueError("val-every-steps must be a nonnegative integer")
    val_every_steps = int(raw_val_every_steps)
    raw_max_steps = getattr(args, "max_steps", None)
    if raw_max_steps is not None and (isinstance(raw_max_steps, bool) or int(raw_max_steps) < 1):
        raise ValueError("max-steps must be a positive integer")
    max_steps: int | None = int(raw_max_steps) if raw_max_steps is not None else None
    val_queries = _parse_val_queries_spec(getattr(args, "val_queries", 64))

    schedule_raw = getattr(args, "schedule", "wsd")
    warmup_fraction = float(getattr(args, "warmup_fraction", 0.05))
    cooldown_fraction = float(getattr(args, "cooldown_fraction", 0.20))
    min_lr_ratio = float(getattr(args, "min_lr_ratio", 0.1))
    schedule_mode = validate_psfr_schedule(
        schedule_raw,
        lr=lr,
        warmup_fraction=warmup_fraction,
        cooldown_fraction=cooldown_fraction,
        min_lr_ratio=min_lr_ratio,
        warn_on_cosine=True,
    )

    names = _validate_telemetry_names(getattr(args, "telemetry_source", []))
    psf_use_commands = _resolve_psf_use_commands(args)
    tb_logdir = getattr(args, "tb_logdir", None)
    if tb_logdir is not None:
        if not str(os.fspath(tb_logdir)).strip():
            raise ValueError("tb-logdir must be a non-empty path")
        ensure_tensorboard_available()

    resume = bool(getattr(args, "resume", False))
    branch_from_arg = getattr(args, "branch_from", None)
    pretrained_arg = getattr(args, "pretrained_encoder", None)
    if resume and branch_from_arg is not None:
        raise ValueError("--resume and --branch-from are mutually exclusive")
    if branch_from_arg is not None and pretrained_arg is not None:
        raise ValueError("--branch-from and --pretrained-encoder are mutually exclusive")

    manifest_path = Path(args.manifest)
    checkpoint_path = Path(args.checkpoint)
    branch_path = Path(branch_from_arg) if branch_from_arg is not None else None
    pretrained_path = Path(pretrained_arg) if pretrained_arg is not None else None

    if branch_path is not None and checkpoint_path.resolve() == branch_path.resolve():
        raise ValueError("--branch-from requires a new --checkpoint path distinct from the source checkpoint")
    if checkpoint_path.exists() and not resume:
        raise ValueError("Checkpoint already exists. Choose a new path or use --resume.")

    # Load resume/branch checkpoint metadata first so omitted --frame-chunk / --val-windows-per-obs inherit cleanly.
    pre_saved: dict[str, Any] | None = None
    saved_resume_or_branch: dict[str, Any] | None = None
    if resume or branch_path is not None:
        load_target = checkpoint_path if resume else branch_path
        assert load_target is not None
        saved_resume_or_branch = torch.load(load_target, map_location="cpu", weights_only=True)
        if (
            not isinstance(saved_resume_or_branch, dict)
            or "model" not in saved_resume_or_branch
            or "settings" not in saved_resume_or_branch
        ):
            raise ValueError(f"Checkpoint {load_target} is not a valid supervised PSFR checkpoint")

    val_windows_per_obs: int | None = int(raw_val_wpo) if raw_val_wpo is not None else None
    if val_windows_per_obs is None and resume and saved_resume_or_branch is not None:
        saved_wpo = saved_resume_or_branch["settings"].get("val_windows_per_obs")
        if saved_wpo is not None:
            val_windows_per_obs = int(saved_wpo)

    records = read_supervised_exposures(manifest_path, reject_long_psf=True)
    val_manifest_arg = getattr(args, "val_manifest", None)
    probe_exposure_arg = getattr(args, "probe_exposure", None)
    no_probes = bool(getattr(args, "no_probes", False))
    val_records: list[ExposureLike] | None = None
    if val_manifest_arg is not None:
        val_records_all = read_supervised_exposures(Path(val_manifest_arg), reject_long_psf=True)
        validate_disjoint_exposure_splits(records, val_records_all)
        val_records = subsample_validation_records(val_records_all, val_windows_per_obs)

    pupil = exposure_pupil(records[0])
    if val_records is not None:
        v_ids, v_xy = exposure_field_catalog(val_records[0])
        select_stratified_field_indices(v_ids, v_xy, val_queries)

    probe_supervised_dir: ExposureLike | None = None
    if not no_probes:
        if probe_exposure_arg is not None:
            p_ref = coerce_exposure_ref(probe_exposure_arg)
            meta_p = exposure_meta(p_ref)
            if meta_p.get("sample_kind") == "long_psf":
                raise ValueError(f"Probe exposure {p_ref} has sample_kind='long_psf'")
            p_pupil = exposure_pupil(p_ref)
            if p_pupil.shape != pupil.shape or not np.allclose(p_pupil, pupil, rtol=0.0, atol=1e-7):
                raise ValueError(f"Probe exposure pupil in {p_ref} differs from training manifest pupil")
            p_ids, p_xy = exposure_field_catalog(p_ref)
            select_stratified_field_indices(p_ids, p_xy, 1)
            probe_supervised_dir = p_ref
        elif val_records is not None:
            probe_supervised_dir = val_records[0]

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
    if raw_frame_chunk is not None:
        overrides["frame_chunk"] = int(raw_frame_chunk)
    elif saved_resume_or_branch is not None:
        saved_fc = dict(saved_resume_or_branch["settings"].get("config", {})).get("frame_chunk")
        if saved_fc is not None:
            overrides["frame_chunk"] = int(saved_fc)

    if hasattr(args, "_psf_head_explicit"):
        psf_head_explicit = bool(getattr(args, "_psf_head_explicit"))
    else:
        psf_head_explicit = hasattr(args, "psf_head") and getattr(args, "psf_head") is not None

    if saved_resume_or_branch is not None:
        saved_cfg = dict(saved_resume_or_branch["settings"].get("config", {}))
        if not psf_head_explicit:
            psf_head = str(saved_cfg.get("psf_head", "pixel_softmax"))
        else:
            psf_head = _resolve_psf_head(args)
        for veran_key in (
            "num_registers",
            "zernike_max_order",
            "coherent_fourier_max_cycles",
            "uncert_polar_rings",
            "otf_frame_chunk",
        ):
            if veran_key not in overrides and saved_cfg.get(veran_key) is not None:
                overrides[veran_key] = int(saved_cfg[veran_key])
    else:
        psf_head = _resolve_psf_head(args)
    cfg = ExposureConfig(
        **overrides,
        encoder_attention=getattr(args, "encoder_attention", "interleaved"),
        psf_use_commands=psf_use_commands,
        psf_head=psf_head,
    )

    # Validate applied DM command timestamps & fit auxiliary telemetry scales on training split before updates.
    adapter_target_scales: dict[str, torch.Tensor | float]
    if saved_resume_or_branch is not None:
        saved_features = {
            str(k): int(v)
            for k, v in dict(saved_resume_or_branch["settings"].get("telemetry_features", {})).items()
        }
        if sorted(saved_features) != names:
            raise ValueError(
                f"Checkpoint telemetry sources {sorted(saved_features)} differ from requested {names}"
            )
        telemetry_features = saved_features
        if not resume:
            training_scales(
                records,
                [],
                cfg.modes,
                cadence_s=cadence_s,
                delay_steps=command_delay_steps,
            )
        adapter_target_scales = {name: 1.0 for name in names}
        dm_command_scale: Any = 1.0
    elif pretrained_path is not None:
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
            records,
            [],
            cfg.modes,
            cadence_s=cadence_s,
            delay_steps=command_delay_steps,
        )
        adapter_target_scales = {name: 1.0 for name in names}
        dm_command_scale = 1.0
    else:
        scales = training_scales(
            records,
            names,
            cfg.modes,
            cadence_s=cadence_s,
            delay_steps=command_delay_steps,
        )
        telemetry_features = {name: int(len(scales[name])) for name in names}
        adapter_target_scales = {name: scales[name] for name in names}
        dm_command_scale = 1.0 if command_mode == "zero" else scales["dm"]

    if val_records is not None and not resume:
        training_scales(
            val_records,
            [],
            cfg.modes,
            cadence_s=cadence_s,
            delay_steps=command_delay_steps,
        )
    if probe_supervised_dir is not None and probe_exposure_arg is not None and not resume:
        training_scales(
            [probe_supervised_dir],
            [],
            cfg.modes,
            cadence_s=cadence_s,
            delay_steps=command_delay_steps,
        )

    if resume and saved_resume_or_branch is not None:
        raw_saved_rms = saved_resume_or_branch.get(
            "phase_rms", saved_resume_or_branch["settings"].get("phase_rms")
        )
        phase_rms = (
            float(raw_saved_rms)
            if raw_saved_rms is not None
            else training_phase_rms(records, pupil)
        )
    else:
        phase_rms = training_phase_rms(records, pupil)

    distributed, rank, local_rank, world_size, device = setup_distributed(getattr(args, "device", "auto"))
    main_process = is_main_process(rank)
    tb_writer: Any = None
    try:
        with _PreemptionCatcher() as preempt:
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

            seed = int(getattr(args, "seed", 19))
            torch.manual_seed(seed)
            adapters = {
                name: TelemetryAdapter(
                    telemetry_features[name],
                    cfg.dim,
                    target_scale=adapter_target_scales[name],
                )
                for name in names
            }
            base_model = PSFReconstructionTransformer(
                pupil,
                cfg,
                telemetry_adapters=adapters,
                command_scale=dm_command_scale,
            )

            settings = dict(
                objective="supervised-v1",
                config=asdict(cfg),
                cadence_s=cadence_s,
                command_delay_steps=command_delay_steps,
                command_mode=command_mode,
                telemetry_features=telemetry_features,
                phase_rms=float(phase_rms),
                psf_shape_loss=psf_shape_loss,
                phase_weight=phase_weight,
                shape_weight=shape_weight,
                flux_weight=flux_weight,
                consistency_weight=consistency_weight,
                veran_phase_anchor_weight=veran_phase_anchor_weight,
                veran_fov_smooth_weight=veran_fov_smooth_weight,
                encoder_lr_scale=encoder_lr_scale,
                freeze_encoder_epochs=freeze_encoder_epochs,
                val_queries=str(val_queries),
                val_windows_per_obs=val_windows_per_obs,
                pretrained_encoder=str(pretrained_path.resolve()) if pretrained_path is not None else None,
                seed=seed,
                exposures=[str(p) for p in records],
            )

            if pre_saved is not None:
                if _shared_encoder_contract(pre_saved["settings"]) != _shared_encoder_contract(settings):
                    raise ValueError(
                        "Pretrained encoder configuration, cadence, or command delay differs from requested settings"
                    )
                encoder_sd = dict(pre_saved["encoder"])
                encoder_sd.setdefault(
                    "spatial.command_scale",
                    torch.ones(cfg.modes, dtype=torch.float32),
                )
                base_model.encoder.load_state_dict(encoder_sd, strict=True)
                del pre_saved

            base_model = base_model.to(device).train()
            need_unused_ddp = (
                bool(names)
                or phase_weight == 0.0
                or (shape_weight == 0.0 and flux_weight == 0.0 and consistency_weight == 0.0)
            )
            forward_model: torch.nn.Module = base_model
            if distributed:
                if device.type == "cuda":
                    forward_model = DDP(
                        base_model,
                        device_ids=[local_rank],
                        output_device=local_rank,
                        find_unused_parameters=need_unused_ddp,
                    )
                else:
                    forward_model = DDP(base_model, find_unused_parameters=need_unused_ddp)

            muon, adamw = build_exposure_optimizers(
                base_model,
                lr=lr,
                momentum=muon_momentum,
                betas=(beta1, 0.95),
                weight_decay=weight_decay,
                encoder_lr_scale=encoder_lr_scale,
            )

            steps_per_epoch = math.ceil(len(records) / world_size)
            updates_per_epoch = math.ceil(steps_per_epoch / grad_accum)
            if max_steps is not None:
                total_updates = max_steps
                effective_epochs = max(1, math.ceil(total_updates / updates_per_epoch))
            else:
                total_updates = updates_per_epoch * epochs
                effective_epochs = epochs
            warmup_steps, cooldown_start = psfr_schedule_bounds(
                total_updates,
                schedule=schedule_mode,
                warmup_fraction=warmup_fraction,
                cooldown_fraction=cooldown_fraction,
            )
            current_schedule = dict(
                mode=schedule_mode,
                lr=lr,
                beta1=beta1,
                muon_momentum=muon_momentum,
                encoder_lr_scale=encoder_lr_scale,
                freeze_encoder_epochs=freeze_encoder_epochs,
                weight_decay=weight_decay,
                clip_grad=clip_grad,
                grad_accum=grad_accum,
                updates_per_epoch=updates_per_epoch,
                effective_batch=grad_accum * world_size,
                warmup_fraction=warmup_fraction,
                cooldown_fraction=cooldown_fraction,
                min_lr_ratio=min_lr_ratio,
                max_steps=max_steps,
                total_updates=total_updates,
                val_every_steps=val_every_steps,
            )

            stable_path = companion_checkpoint_path(checkpoint_path, "stable")
            best_path = companion_checkpoint_path(checkpoint_path, "best")

            start_epoch = 0
            start_window_cursor = 0
            global_step = 0
            best_val_loss = math.inf
            saved_stable = False
            resume_epoch_totals: dict[str, float] = {}
            resume_epoch_counts: dict[str, int] = {}

            if saved_resume_or_branch is not None:
                load_target = checkpoint_path if resume else branch_path
                assert load_target is not None
                saved = saved_resume_or_branch
                saved_resume_or_branch = None
                if not torch.equal(saved["model"]["pupil"].cpu(), torch.as_tensor(pupil, dtype=torch.float32)):
                    raise ValueError("Checkpoint pupil differs from requested training manifest pupil")

                saved_settings = dict(saved["settings"])
                saved_schedule = saved.get("schedule")
                if not isinstance(saved_schedule, dict):
                    raise ValueError(f"Checkpoint {load_target} is missing 'schedule' metadata")
                saved_ga = int(saved_schedule.get("grad_accum", grad_accum))
                if saved_ga < 1:
                    raise ValueError("Invalid checkpoint schedule grad_accum")

                if resume:
                    # Inherit lineage fields on --resume when omitted on CLI, while rejecting conflicting explicit values.
                    if pretrained_path is None and saved_settings.get("pretrained_encoder") is not None:
                        settings["pretrained_encoder"] = saved_settings["pretrained_encoder"]
                    if "branched_from" in saved_settings:
                        settings["branched_from"] = saved_settings["branched_from"]

                    cmp_saved = dict(saved_settings)
                    cmp_saved.setdefault("val_windows_per_obs", None)
                    cmp_saved.setdefault("veran_phase_anchor_weight", 0.0)
                    cmp_saved.setdefault("veran_fov_smooth_weight", 0.0)
                    cmp_curr = dict(settings)
                    cmp_saved_cfg = _normalize_checkpoint_config_dict(cmp_saved.get("config", {}))
                    cmp_curr_cfg = _normalize_checkpoint_config_dict(cmp_curr.get("config", {}))
                    cmp_saved_cfg.pop("frame_chunk", None)
                    cmp_curr_cfg.pop("frame_chunk", None)
                    cmp_saved_cfg.pop("otf_frame_chunk", None)
                    cmp_curr_cfg.pop("otf_frame_chunk", None)
                    cmp_saved["config"] = cmp_saved_cfg
                    cmp_curr["config"] = cmp_curr_cfg
                    saved_rms = float(cmp_saved.pop("phase_rms", phase_rms))
                    curr_rms = float(cmp_curr.pop("phase_rms", phase_rms))
                    if cmp_saved != cmp_curr or not math.isclose(saved_rms, curr_rms, rel_tol=1e-6, abs_tol=1e-9):
                        raise ValueError("Checkpoint and requested supervised training configuration differ")
                    cmp_saved_sched = dict(saved_schedule)
                    cmp_saved_sched.setdefault("max_steps", None)
                    cmp_saved_sched.setdefault("beta1", 0.9)
                    cmp_saved_sched.setdefault("muon_momentum", 0.95)
                    cmp_saved_sched.setdefault("updates_per_epoch", math.ceil(len(records) / saved_ga))
                    cmp_saved_sched.setdefault("effective_batch", saved_ga)
                    cmp_saved_sched.pop("grad_accum", None)
                    cmp_saved_sched.pop("val_every_steps", None)
                    cmp_curr_sched = {
                        k: v
                        for k, v in current_schedule.items()
                        if k not in ("grad_accum", "val_every_steps")
                    }
                    non_horizon_saved = {
                        k: v for k, v in cmp_saved_sched.items() if k not in ("total_updates", "max_steps")
                    }
                    non_horizon_curr = {
                        k: v for k, v in cmp_curr_sched.items() if k not in ("total_updates", "max_steps")
                    }
                    if non_horizon_saved != non_horizon_curr:
                        raise ValueError(
                            "Checkpoint schedule, learning rate, beta1/muon_momentum, effective_batch, "
                            "updates_per_epoch, or world_size differs from requested --resume configuration"
                        )
                    if cmp_saved_sched != cmp_curr_sched:
                        raise ValueError(
                            "Checkpoint schedule, learning rate, effective_batch, or total_updates differs from "
                            "requested --resume configuration; use --branch-from to change training horizon"
                        )
                else:
                    if _branch_compatible_settings(saved_settings) != _branch_compatible_settings(settings):
                        raise ValueError(
                            "Branched checkpoint architecture, telemetry, seed, or dataset settings differ "
                            "from source checkpoint"
                        )
                    if _branch_compatible_schedule(saved_schedule) != _branch_compatible_schedule(current_schedule):
                        raise ValueError(
                            "Branched checkpoint schedule, learning rate, effective batch, or updates_per_epoch "
                            "differs from source checkpoint"
                        )

                saved_opts = saved.get("optimizers")
                if not isinstance(saved_opts, dict) or not {"muon", "adamw"}.issubset(saved_opts):
                    raise ValueError("Checkpoint is missing hybrid Muon/AdamW 'optimizers' states")
                muon_state = saved_opts["muon"]
                adamw_state = saved_opts["adamw"]
                muon_groups = muon_state.get("param_groups") if isinstance(muon_state, dict) else None
                adamw_groups = adamw_state.get("param_groups") if isinstance(adamw_state, dict) else None
                if (
                    not isinstance(muon_groups, list)
                    or len(muon_groups) != len(muon.param_groups)
                    or not isinstance(adamw_groups, list)
                    or len(adamw_groups) != len(adamw.param_groups)
                ):
                    raise ValueError(
                        "Checkpoint optimizer parameter group counts disagree with requested encoder_lr_scale"
                    )

                phase_rms = float(saved.get("phase_rms", saved_settings.get("phase_rms", phase_rms)))
                settings["phase_rms"] = phase_rms
                if branch_path is not None:
                    settings["branched_from"] = str(branch_path.resolve())
                    if settings.get("pretrained_encoder") is None and saved_settings.get("pretrained_encoder") is not None:
                        settings["pretrained_encoder"] = saved_settings["pretrained_encoder"]

                saved_upe = int(saved_schedule.get("updates_per_epoch", updates_per_epoch))
                start_epoch = int(saved["epoch"])
                global_step = int(saved.get("global_step", start_epoch * saved_upe))
                raw_cursor = saved.get("window_cursor")
                if raw_cursor is not None:
                    if isinstance(raw_cursor, bool):
                        raise ValueError("Invalid checkpoint window_cursor for requested training split")
                    raw_cursor_int = int(raw_cursor)
                    if raw_cursor_int < 0 or raw_cursor_int % saved_ga != 0:
                        raise ValueError("Invalid checkpoint window_cursor for requested training split")
                    start_window_cursor = (raw_cursor_int // saved_ga) * grad_accum
                elif global_step > start_epoch * saved_upe:
                    completed_in_epoch = global_step - start_epoch * saved_upe
                    start_window_cursor = (
                        completed_in_epoch * grad_accum
                        if 0 < completed_in_epoch < saved_upe
                        else 0
                    )
                if start_window_cursor < 0 or (start_window_cursor > 0 and start_window_cursor >= steps_per_epoch):
                    raise ValueError("Invalid checkpoint window_cursor for requested training split")
                if global_step > total_updates or start_epoch > effective_epochs:
                    raise ValueError(
                        f"Checkpoint {load_target} is already at epoch={start_epoch} (global_step={global_step}); "
                        f"specify a larger --epochs or --max-steps"
                    )
                if resume and (
                    global_step == total_updates
                    or (max_steps is None and start_epoch == effective_epochs and start_window_cursor == 0)
                ):
                    if main_process:
                        print(
                            f"Checkpoint {checkpoint_path} already completed global_step={global_step}/{total_updates}; "
                            "nothing to resume.",
                            flush=True,
                        )
                    if distributed:
                        dist.barrier()
                    return dict(
                        epoch=start_epoch,
                        window_cursor=start_window_cursor,
                        global_step=global_step,
                        best_val_loss=float(saved.get("best_val_loss", math.inf)),
                        phase_rms=float(phase_rms),
                        settings=settings,
                    )
                if start_epoch >= effective_epochs or global_step >= total_updates:
                    raise ValueError(
                        f"Checkpoint {load_target} is already at epoch={start_epoch} (global_step={global_step}); "
                        f"specify --epochs > {start_epoch}"
                    )

                model_sd = dict(saved["model"])
                model_sd.setdefault(
                    "encoder.spatial.command_scale",
                    torch.ones(cfg.modes, dtype=torch.float32),
                )
                base_model.load_state_dict(model_sd, strict=True)
                muon.load_state_dict(muon_state)
                adamw.load_state_dict(adamw_state)
                optimizer_to_device(muon, device)
                optimizer_to_device(adamw, device)

                if start_window_cursor > 0 and main_process:
                    resume_epoch_totals = {
                        str(k): float(v) for k, v in dict(saved.get("epoch_train_totals", {})).items()
                    }
                    resume_epoch_counts = {
                        str(k): int(v) for k, v in dict(saved.get("epoch_train_counts", {})).items()
                    }
                if resume:
                    best_val_loss = float(saved.get("best_val_loss", math.inf))
                    saved_stable = bool(saved.get("saved_stable", False)) and (global_step >= cooldown_start)
                else:
                    best_val_loss = math.inf
                    saved_stable = global_step >= cooldown_start
                del saved

            if distributed:
                dist.barrier()

            probes_active = probe_supervised_dir is not None
            probe_step_set = (
                set(build_probe_step_schedule(total_updates, warmup_steps, cooldown_start))
                if probes_active
                else set()
            )
            history_path = companion_history_path(checkpoint_path)
            probes_dir = companion_probes_dir(checkpoint_path)
            if main_process:
                history_path, probes_dir = _prepare_history_and_probes(
                    checkpoint_path,
                    start_global_step=global_step,
                    resume=resume,
                    branch_path=branch_path,
                    probes_active=probes_active,
                    incomplete_epoch_one_based=(start_epoch + 1 if start_window_cursor > 0 else None),
                )
            tb_writer = create_psfr_summary_writer(
                tb_logdir,
                is_rank_zero=main_process,
                resume=resume,
                start_global_step=global_step,
            )
            if distributed:
                dist.barrier()

            def _make_state(
                epoch_value: int,
                window_cursor_value: int = 0,
                reduced_running: dict[str, tuple[float, int]] | None = None,
            ) -> dict[str, Any]:
                cursor_int = int(window_cursor_value)
                running_totals = (
                    {k: float(v[0]) for k, v in reduced_running.items()}
                    if (cursor_int > 0 and reduced_running is not None)
                    else {}
                )
                running_counts = (
                    {k: int(v[1]) for k, v in reduced_running.items()}
                    if (cursor_int > 0 and reduced_running is not None)
                    else {}
                )
                return dict(
                    epoch=epoch_value,
                    window_cursor=cursor_int,
                    global_step=global_step,
                    best_val_loss=best_val_loss,
                    saved_stable=saved_stable,
                    epoch_train_totals=running_totals,
                    epoch_train_counts=running_counts,
                    phase_rms=float(phase_rms),
                    registered_pupil=base_model.pupil.detach().cpu(),
                    schedule=dict(current_schedule),
                    settings=settings,
                    model=base_model.state_dict(),
                    encoder=base_model.encoder.state_dict(),
                    optimizers={"muon": muon.state_dict(), "adamw": adamw.state_dict()},
                )

            last_state: dict[str, Any] = _make_state(start_epoch, start_window_cursor)
            veran_parity_active = (
                cfg.psf_head in ("veran_otf", "unified_otf")
                and phase_weight > 0.0
                and (veran_phase_anchor_weight > 0.0 or veran_fov_smooth_weight > 0.0)
            )
            train_keys = ["phase", "shape", "flux", "consistency"]
            if veran_parity_active:
                train_keys.extend(["veran_phase_anchor", "veran_fov_smooth"])

            for epoch in range(start_epoch, effective_epochs):
                forward_model.train()
                order = torch.randperm(
                    len(records),
                    generator=torch.Generator().manual_seed(seed + epoch),
                ).tolist()
                if world_size > 1:
                    padded_len = steps_per_epoch * world_size
                    padded_order = (order * math.ceil(padded_len / len(order)))[:padded_len]
                    rank_indices = padded_order[rank::world_size]
                else:
                    rank_indices = order

                initial_window_offset = start_window_cursor if epoch == start_epoch else 0
                totals: Counter[str] = (
                    Counter(resume_epoch_totals)
                    if (epoch == start_epoch and initial_window_offset > 0)
                    else Counter()
                )
                counts: Counter[str] = (
                    Counter(resume_epoch_counts)
                    if (epoch == start_epoch and initial_window_offset > 0)
                    else Counter()
                )
                last_muon_norm = 0.0
                last_adamw_norm = 0.0
                last_lr = lr
                encoder_frozen = epoch < freeze_encoder_epochs
                pending_epoch_rec: dict[str, Any] | None = None
                mid_epoch_preempted = False
                is_horizon_end = False
                preempt_now = False
                closing_next_epoch = epoch + 1
                closing_next_cursor = 0

                epoch_dataset = SpeculaSupervisedDataset(
                    records,
                    pupil,
                    names,
                    cfg.modes,
                    cadence_s=cadence_s,
                    command_delay_steps=command_delay_steps,
                    command_mode=command_mode,
                    num_fields=16,
                    seed=seed,
                    epoch=epoch,
                    indices=rank_indices[initial_window_offset:],
                )
                epoch_loader = build_specula_dataloader(
                    epoch_dataset,
                    num_workers=raw_num_workers,
                    device=device,
                )
                loader_iter = iter(epoch_loader)
                nb = device.type == "cuda"
                try:
                    for window_start in range(initial_window_offset, len(rank_indices), grad_accum):
                        if (
                            schedule_mode == "wsd"
                            and not saved_stable
                            and 0 < cooldown_start < total_updates
                            and global_step >= cooldown_start
                        ):
                            mid_for_stable = (
                                _reduce_source_counters(totals, counts, train_keys, device, distributed)
                                if window_start > 0
                                else None
                            )
                            saved_stable = True
                            if main_process:
                                _atomic_save_checkpoint(
                                    _make_state(epoch, window_start, mid_for_stable), stable_path
                                )
                            if distributed:
                                dist.barrier()

                        window = rank_indices[window_start : window_start + grad_accum]
                        k_window = len(window)
                        is_epoch_last_window = (window_start + grad_accum) >= len(rank_indices)
                        window_totals: Counter[str] = Counter()
                        window_counts: Counter[str] = Counter()
                        window_loss_sum = 0.0
                        zero_optimizers(muon, adamw)

                        for micro_idx in range(k_window):
                            is_last_micro = micro_idx == k_window - 1
                            sync_ctx = (
                                forward_model.no_sync()
                                if (isinstance(forward_model, DDP) and not is_last_micro)
                                else nullcontext()
                            )
                            batch_item = next(loader_iter)
                            frames = batch_item["frames"].to(device, non_blocking=nb)
                            commands = batch_item["commands"].to(device, non_blocking=nb)
                            telemetry = _move_telemetry_to_device(batch_item["telemetry"], device)
                            target_phase = batch_item["target_phase"].to(device, non_blocking=nb)
                            queries = batch_item["queries"].to(device, non_blocking=nb)
                            target_stamps = batch_item["target_stamps"].to(device, non_blocking=nb)
                            with sync_ctx:
                                with _sdpa_backend_context(device), torch.autocast(
                                    device.type,
                                    dtype=torch.bfloat16,
                                    enabled=use_bf16,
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
                                loss_phase, loss_shape, loss_flux = supervised_losses(
                                    outputs,
                                    target_phase,
                                    target_stamps,
                                    base_model.pupil,
                                    phase_rms=phase_rms,
                                    shape_loss=psf_shape_loss,  # type: ignore[arg-type]
                                )
                                micro_loss = (
                                    phase_weight * loss_phase
                                    + shape_weight * loss_shape
                                    + flux_weight * loss_flux
                                )
                                if veran_parity_active:
                                    loss_anchor, loss_fov_smooth = veran_parity_regularizers(
                                        outputs.get("veran_parity_aux"),
                                        target_phase,
                                        base_model.pupil,
                                        phase_rms=phase_rms,
                                    )
                                    if veran_phase_anchor_weight > 0.0:
                                        micro_loss = micro_loss + veran_phase_anchor_weight * loss_anchor
                                        anc_f = float(loss_anchor.item())
                                        totals["veran_phase_anchor"] += anc_f
                                        counts["veran_phase_anchor"] += 1
                                        window_totals["veran_phase_anchor"] += anc_f
                                        window_counts["veran_phase_anchor"] += 1
                                    if veran_fov_smooth_weight > 0.0:
                                        micro_loss = micro_loss + veran_fov_smooth_weight * loss_fov_smooth
                                        fov_f = float(loss_fov_smooth.item())
                                        totals["veran_fov_smooth"] += fov_f
                                        counts["veran_fov_smooth"] += 1
                                        window_totals["veran_fov_smooth"] += fov_f
                                        window_counts["veran_fov_smooth"] += 1
                                if consistency_weight > 0.0:
                                    loss_cons = base_model.on_axis_consistency(
                                        outputs,
                                        queries,
                                        detach_propagated=True,
                                        shape_loss=psf_shape_loss,  # type: ignore[arg-type]
                                    )
                                    micro_loss = micro_loss + consistency_weight * loss_cons
                                    cons_f = float(loss_cons.item())
                                    totals["consistency"] += cons_f
                                    counts["consistency"] += 1
                                    window_totals["consistency"] += cons_f
                                    window_counts["consistency"] += 1
                                (micro_loss / float(k_window)).backward()
                            window_loss_sum += float(micro_loss.item())

                            lp_f = float(loss_phase.item())
                            ls_f = float(loss_shape.item())
                            lf_f = float(loss_flux.item())
                            totals["phase"] += lp_f
                            totals["shape"] += ls_f
                            totals["flux"] += lf_f
                            window_totals["phase"] += lp_f
                            window_totals["shape"] += ls_f
                            window_totals["flux"] += lf_f
                            for k in ("phase", "shape", "flux"):
                                counts[k] += 1
                                window_counts[k] += 1

                        step_s = global_step
                        last_lr = psfr_schedule_lr(
                            step_s,
                            total_updates,
                            lr=lr,
                            schedule=schedule_mode,
                            warmup_fraction=warmup_fraction,
                            cooldown_fraction=cooldown_fraction,
                            min_lr_ratio=min_lr_ratio,
                            warn_on_cosine=False,
                        )
                        set_all_lrs(last_lr, muon, adamw)
                        if encoder_frozen:
                            freeze_encoder_for_step(base_model)
                        last_muon_norm, last_adamw_norm = clip_psfr_grad_norms(
                            muon,
                            adamw,
                            max_norm=clip_grad,
                        )
                        muon.step()
                        adamw.step()
                        global_step = step_s + 1
                        is_horizon_end = global_step >= total_updates
                        is_closing_window = is_epoch_last_window or is_horizon_end

                        step_phase = _step_schedule_phase(step_s, warmup_steps, cooldown_start, schedule_mode)
                        update_rec: dict[str, Any] | None = None
                        if main_process:
                            update_rec = {
                                "global_step": step_s,
                                "epoch": epoch + 1,
                                "lr": float(last_lr),
                                "schedule_phase": step_phase,
                                "encoder_frozen": bool(encoder_frozen),
                                "psf_shape_loss": psf_shape_loss,
                                "consistency_weight": float(consistency_weight),
                                "muon_grad_norm": float(last_muon_norm),
                                "adamw_grad_norm": float(last_adamw_norm),
                                "train_losses": {
                                    k: float(window_totals[k] / window_counts[k])
                                    for k in train_keys
                                    if window_counts[k] > 0
                                },
                            }
                            if step_s == 0 or step_s % LAYERSCALE_LOG_INTERVAL == 0 or step_s == total_updates - 1:
                                update_rec["layerscale_rms"] = compute_layerscale_rms(base_model)
                            _log_supervised_step_tb(
                                tb_writer,
                                update_rec,
                                loss_total=window_loss_sum / float(k_window),
                            )

                        if (
                            val_every_steps > 0
                            and val_records is not None
                            and global_step % val_every_steps == 0
                            and not is_closing_window
                        ):
                            mid_reduced_val, mid_v_ref = _evaluate_supervised_validation(
                                base_model,
                                val_records,
                                pupil,
                                names,
                                cfg.modes,
                                cadence_s=cadence_s,
                                command_delay_steps=command_delay_steps,
                                command_mode=command_mode,
                                phase_rms=phase_rms,
                                val_queries=val_queries,
                                query_chunk=query_chunk,
                                device=device,
                                use_bf16=use_bf16,
                                rank=rank,
                                world_size=world_size,
                                distributed=distributed,
                            )
                            if math.isfinite(mid_v_ref) and mid_v_ref < best_val_loss:
                                best_val_loss = mid_v_ref
                                mid_val_running = _reduce_source_counters(
                                    totals, counts, train_keys, device, distributed
                                )
                                if main_process:
                                    _atomic_save_checkpoint(
                                        _make_state(epoch, window_start + grad_accum, mid_val_running),
                                        best_path,
                                    )
                            if main_process and update_rec is not None:
                                update_rec["val_metrics"] = {
                                    "v_ref": float(mid_v_ref),
                                    **{
                                        name: float(loss_sum / cnt)
                                        for name, (loss_sum, cnt) in sorted(mid_reduced_val.items())
                                    },
                                }
                                if tb_writer is not None:
                                    if math.isfinite(mid_v_ref):
                                        tb_writer.add_scalar(
                                            "val/loss_ref_total", float(mid_v_ref), global_step=step_s
                                        )
                                    for name in ("phase", "hellinger", "flux"):
                                        if name in mid_reduced_val:
                                            val_term = float(mid_reduced_val[name][0] / mid_reduced_val[name][1])
                                            if math.isfinite(val_term):
                                                tb_writer.add_scalar(f"val/loss_{name}", val_term, global_step=step_s)
                                    tb_writer.flush()
                                mid_val_parts = ", ".join(
                                    f"{name}={loss_sum / cnt:.6g}"
                                    for name, (loss_sum, cnt) in sorted(mid_reduced_val.items())
                                )
                                print(
                                    f"Step {global_step}/{total_updates} mid-epoch val V_ref={mid_v_ref:.6g} "
                                    f"({mid_val_parts})",
                                    flush=True,
                                )
                            if distributed:
                                dist.barrier()

                        if main_process and update_rec is not None:
                            if is_closing_window:
                                pending_epoch_rec = update_rec
                            else:
                                _append_history_line(history_path, update_rec)

                        if probes_active and step_s in probe_step_set:
                            if main_process:
                                assert probe_supervised_dir is not None
                                probe_payload = _capture_supervised_probe(
                                    base_model,
                                    probe_supervised_dir,
                                    pupil,
                                    names,
                                    cfg.modes,
                                    cadence_s=cadence_s,
                                    command_delay_steps=command_delay_steps,
                                    command_mode=command_mode,
                                    step_idx=step_s,
                                    epoch_one_based=epoch + 1,
                                    lr=last_lr,
                                    schedule_phase=step_phase,
                                    device=device,
                                    use_bf16=use_bf16,
                                    query_chunk=query_chunk,
                                )
                                _atomic_save_probe_npz(probes_dir, step_s, probe_payload)
                                if tb_writer is not None:
                                    log_supervised_probe_to_tensorboard(
                                        tb_writer,
                                        probe_payload,
                                        step_idx=step_s,
                                    )
                            if distributed:
                                dist.barrier()

                        preempt_now = preempt.sync_across_ranks(device, distributed)
                        if is_closing_window:
                            closing_next_epoch = epoch + 1 if is_epoch_last_window else epoch
                            closing_next_cursor = 0 if is_epoch_last_window else (window_start + grad_accum)
                            break

                        if (save_every_steps > 0 and global_step % save_every_steps == 0) or preempt_now:
                            mid_reduced = _reduce_source_counters(
                                totals, counts, train_keys, device, distributed
                            )
                            next_cursor = window_start + grad_accum
                            if (
                                schedule_mode == "wsd"
                                and not saved_stable
                                and 0 < cooldown_start < total_updates
                                and global_step == cooldown_start
                            ):
                                saved_stable = True
                                if main_process:
                                    _atomic_save_checkpoint(
                                        _make_state(epoch, next_cursor, mid_reduced), stable_path
                                    )
                            mid_state = _make_state(epoch, next_cursor, mid_reduced)
                            if main_process:
                                _atomic_save_checkpoint(mid_state, checkpoint_path)
                                if tb_writer is not None:
                                    tb_writer.flush()
                            if distributed:
                                dist.barrier()
                            last_state = mid_state
                        if preempt_now:
                            mid_epoch_preempted = True
                            break
                finally:
                    del loader_iter, epoch_loader

                if mid_epoch_preempted:
                    break

                reduced_train = _reduce_source_counters(totals, counts, train_keys, device, distributed)

                val_summary = ""
                improved_best = False
                reduced_val: dict[str, tuple[float, int]] | None = None
                v_ref = math.nan
                if val_records is not None:
                    reduced_val, v_ref = _evaluate_supervised_validation(
                        base_model,
                        val_records,
                        pupil,
                        names,
                        cfg.modes,
                        cadence_s=cadence_s,
                        command_delay_steps=command_delay_steps,
                        command_mode=command_mode,
                        phase_rms=phase_rms,
                        val_queries=val_queries,
                        query_chunk=query_chunk,
                        device=device,
                        use_bf16=use_bf16,
                        rank=rank,
                        world_size=world_size,
                        distributed=distributed,
                    )
                    if math.isfinite(v_ref) and v_ref < best_val_loss:
                        best_val_loss = v_ref
                        improved_best = True
                    val_parts = ", ".join(
                        f"{name}={loss_sum / cnt:.6g}"
                        for name, (loss_sum, cnt) in sorted(reduced_val.items())
                    )
                    val_summary = f" | val V_ref={v_ref:.6g} ({val_parts})"

                if main_process and pending_epoch_rec is not None:
                    if closing_next_cursor == 0:
                        pending_epoch_rec["epoch_end"] = True
                    else:
                        pending_epoch_rec["horizon_end"] = True
                    pending_epoch_rec["train_epoch_losses"] = {
                        name: float(loss_sum / cnt)
                        for name, (loss_sum, cnt) in sorted(reduced_train.items())
                    }
                    if reduced_val is not None:
                        pending_epoch_rec["val_metrics"] = {
                            "v_ref": float(v_ref),
                            **{
                                name: float(loss_sum / cnt)
                                for name, (loss_sum, cnt) in sorted(reduced_val.items())
                            },
                        }
                        if tb_writer is not None:
                            val_step = int(pending_epoch_rec["global_step"])
                            if math.isfinite(v_ref):
                                tb_writer.add_scalar("val/loss_ref_total", float(v_ref), global_step=val_step)
                            for name in ("phase", "hellinger", "flux"):
                                if name in reduced_val:
                                    val_term = float(reduced_val[name][0] / reduced_val[name][1])
                                    if math.isfinite(val_term):
                                        tb_writer.add_scalar(f"val/loss_{name}", val_term, global_step=val_step)
                    _append_history_line(history_path, pending_epoch_rec)

                closing_running = reduced_train if closing_next_cursor > 0 else None
                if (
                    schedule_mode == "wsd"
                    and not saved_stable
                    and 0 < cooldown_start < total_updates
                    and global_step == cooldown_start
                ):
                    saved_stable = True
                    if main_process:
                        _atomic_save_checkpoint(
                            _make_state(closing_next_epoch, closing_next_cursor, closing_running),
                            stable_path,
                        )

                state = _make_state(closing_next_epoch, closing_next_cursor, closing_running)
                if main_process:
                    _atomic_save_checkpoint(state, checkpoint_path)
                    if improved_best:
                        _atomic_save_checkpoint(state, best_path)
                    if tb_writer is not None:
                        tb_writer.flush()
                    train_parts = ", ".join(
                        f"{name}={loss_sum / cnt:.6g}"
                        for name, (loss_sum, cnt) in reduced_train.items()
                    )
                    frozen_tag = ", encoder=frozen" if encoder_frozen else ""
                    print(
                        f"Epoch {epoch + 1} supervised loss: {train_parts}{val_summary} "
                        f"[lr={last_lr:.3e}{frozen_tag}, muon_grad={last_muon_norm:.3g}, adamw_grad={last_adamw_norm:.3g}]",
                        flush=True,
                    )
                if distributed:
                    dist.barrier()
                last_state = state
                if is_horizon_end or preempt_now:
                    break

            return last_state
    finally:
        if tb_writer is not None:
            try:
                tb_writer.flush()
            finally:
                tb_writer.close()
        cleanup_distributed(distributed)


def run_psfr_profile(args: Any) -> dict[str, Any]:
    """Profile one closed-loop SPECULA exposure on CPU, Apple MPS BF16, or CUDA."""
    if args.steps < 1:
        raise ValueError("--steps must be positive")
    profile_frames = args.profile_frames
    if profile_frames is None:
        profile_frames = 100 if args.cluster_profile else 2
    if not 1 <= profile_frames <= 100:
        raise ValueError("--profile-frames must be between 1 and 100")
    raw_frame_chunk = getattr(args, "frame_chunk", None)
    if raw_frame_chunk is not None and (isinstance(raw_frame_chunk, bool) or int(raw_frame_chunk) < 1):
        raise ValueError("frame-chunk must be a positive integer")
    psf_shape_loss = str(getattr(args, "psf_shape_loss", "hellinger")).strip().lower()
    if psf_shape_loss not in PSF_SHAPE_LOSS_CHOICES:
        raise ValueError(
            f"Unsupported psf-shape-loss {psf_shape_loss!r}; expected one of {PSF_SHAPE_LOSS_CHOICES}"
        )

    if args.mps_bf16:
        check_mps_bf16()
        device = torch.device("mps")
        device_name = "Apple MPS"
        synchronize = torch.mps.synchronize
    elif args.cluster_profile:
        if not torch.cuda.is_available():
            raise RuntimeError("--cluster-profile requires an available CUDA GPU")
        device = torch.device("cuda")
        device_name = torch.cuda.get_device_name()
        synchronize = torch.cuda.synchronize
    else:
        device = torch.device("cpu")
        device_name = "CPU smoke check"
        synchronize = None

    torch.manual_seed(19)
    geometry = dict(frame_size=28, patch_grid=4, modes=8, stamp=8, fft_size=64) if args.cpu_smoke else {}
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
    psf_use_commands = _resolve_psf_use_commands(args)
    psf_head = _resolve_psf_head(args)
    cfg = ExposureConfig(
        **geometry,
        **overrides,
        encoder_attention=args.encoder_attention,
        psf_use_commands=psf_use_commands,
        psf_head=psf_head,
    )
    t = 2 if args.cpu_smoke else profile_frames
    side = 8 * cfg.patch_grid
    from ultimate_project.models.psfr import illuminated_subapertures
    from ultimate_project.optics.pupil import generate_subaru_pupil

    pupil = generate_subaru_pupil(side, dtype=torch.float32)
    model = PSFReconstructionTransformer(pupil, cfg).to(device).train()
    muon, adamw = build_exposure_optimizers(model)
    optimizers = (muon, adamw)
    use_bf16 = args.mps_bf16 or (args.cluster_profile and torch.cuda.is_bf16_supported())

    frames = torch.rand(1, t, cfg.frame_size, cfg.frame_size, device=device)
    commands = torch.randn(1, t, cfg.modes, device=device)
    xy = torch.rand(16, 2, device=device) * 20 - 10
    xy[0] = 0
    bands = xy.new_tensor([1250.0, 2200.0]).repeat(16)
    queries = torch.cat((xy.repeat_interleave(2, dim=0), bands[:, None]), dim=-1)[None]
    phase = torch.zeros(1, t, side, side, device=device)
    stamp = torch.full((1, 32, cfg.stamp, cfg.stamp), 0.8 / cfg.stamp**2, device=device)

    seconds: list[float] = []
    if args.cluster_profile:
        torch.cuda.reset_peak_memory_stats()
    last_loss = math.nan
    last_muon_norm = 0.0
    last_adamw_norm = 0.0
    for step in range(args.steps + 2):
        if synchronize is not None:
            synchronize()
        start = time.perf_counter()
        zero_optimizers(muon, adamw)
        backend = nullcontext()
        if args.cluster_profile:
            # A dense 104,000-token score matrix can exceed the memory of an entire GPU.
            backend = _sdpa_backend_context(device)
        with backend, torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            output = model(frames, commands, queries)
        loss = sum(
            supervised_losses(
                output,
                phase,
                stamp,
                model.pupil,
                phase_rms=1.0,
                shape_loss=psf_shape_loss,  # type: ignore[arg-type]
            )
        )
        if args.consistency:
            loss = loss + 0.1 * model.on_axis_consistency(
                output,
                queries,
                shape_loss=psf_shape_loss,  # type: ignore[arg-type]
            )
        loss.backward()
        last_muon_norm, last_adamw_norm = clip_psfr_grad_norms(muon, adamw, max_norm=1.0)
        for optimizer in optimizers:
            optimizer.step()
        if synchronize is not None:
            synchronize()
        if step >= 2:
            seconds.append(time.perf_counter() - start)
        last_loss = loss.detach().item()
        del output, loss

    if not math.isfinite(last_loss):
        raise ValueError("Nonfinite training loss")

    report: dict[str, Any] = dict(
        device=device_name,
        torch=torch.__version__,
        autocast="bf16" if use_bf16 else "fp32",
        dim=cfg.dim,
        decoder_dim=cfg.effective_decoder_dim,
        heads=cfg.heads,
        encoder_attention=cfg.encoder_attention,
        encoder_pairs=cfg.encoder_pairs,
        num_registers=cfg.num_registers,
        illuminated_subapertures=int(illuminated_subapertures(model.query_pupil, cfg.patch_grid).numel()),
        phase_depth=cfg.phase_depth,
        psf_depth=cfg.psf_depth,
        psf_head=cfg.psf_head,
        psf_shape_loss=psf_shape_loss,
        psf_use_commands=cfg.psf_use_commands,
        frames=t,
        queries=32,
        frame_chunk=cfg.frame_chunk,
        otf_frame_chunk=cfg.otf_frame_chunk,
        consistency=args.consistency,
        steps=len(seconds),
        optimizer="Muon + AdamW",
        parameters=sum(p.numel() for p in model.parameters()),
        median_seconds=statistics.median(seconds),
        last_loss=last_loss,
        last_grad_norm=math.hypot(last_muon_norm, last_adamw_norm),
        last_muon_grad_norm=last_muon_norm,
        last_adamw_grad_norm=last_adamw_norm,
    )
    if args.encoder_attention == "omega":
        report["register_only_stages_one_based"] = [i + 1 for i in model.encoder.register_stages]
    if args.cluster_profile:
        report.update(
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            device_gib=torch.cuda.get_device_properties(device).total_memory / 2**30,
        )
    elif args.mps_bf16:
        report.update(
            end_tensor_allocated_gib=torch.mps.current_allocated_memory() / 2**30,
            end_driver_allocated_gib=torch.mps.driver_allocated_memory() / 2**30,
        )
    print(json.dumps(report, indent=2))
    return report


_FLUX_HEAD_STATE_KEYS: frozenset[str] = frozenset(
    {"psf_decoder.flux.weight", "psf_decoder.flux.bias"}
)


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.{os.getpid()}.tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _resolve_flux_cal_targets(checkpoint_path: Path, include_companions: bool) -> list[Path]:
    primary = checkpoint_path.resolve()
    if not primary.is_file():
        raise ValueError(f"Checkpoint {primary} does not exist or is not a file")
    if not include_companions:
        return [primary]

    suffix = primary.suffix or ".pt"
    name = primary.name
    if name.endswith(f".pre_fluxcal{suffix}"):
        raise ValueError(f"Refusing to run --include-companions on backup checkpoint {primary}")
    if name.endswith(f".best{suffix}"):
        base_stem = name[: -len(f".best{suffix}")]
    elif name.endswith(f".stable{suffix}"):
        base_stem = name[: -len(f".stable{suffix}")]
    elif name.endswith(suffix):
        base_stem = name[: -len(suffix)]
    else:
        base_stem = name

    candidates = [
        primary,
        primary.with_name(f"{base_stem}{suffix}").resolve(),
        primary.with_name(f"{base_stem}.best{suffix}").resolve(),
        primary.with_name(f"{base_stem}.stable{suffix}").resolve(),
    ]
    targets: list[Path] = []
    seen: set[Path] = set()
    for cand in candidates:
        if cand in seen or not cand.is_file():
            continue
        if cand.name.endswith(f".pre_fluxcal{suffix}"):
            continue
        seen.add(cand)
        targets.append(cand)
    return targets


def _decode_psf_query_latents(
    psf_decoder: Any,
    memory: Any,
    queries: torch.Tensor,
) -> torch.Tensor:
    """Execute ``FieldPSFDecoder`` strictly up to ``psf_decoder.norm(q)`` in float32, skipping ``image``/softmax."""
    if queries.ndim != 3 or queries.shape[0] != memory.subapertures.shape[0] or queries.shape[-1] != 3:
        raise ValueError("Expected science queries [B,Q,3] in arcsec, arcsec, nm")
    if not queries.isfinite().all() or (queries[..., 2] <= 0).any():
        raise ValueError("Query coordinates must be finite and wavelengths positive")
    field = queries[..., :2] / psf_decoder.cfg.field_radius_arcsec
    band = torch.log(queries[..., 2:] / psf_decoder.cfg.ref_nm)
    q = psf_decoder.embed(torch.cat((field, band), -1).to(memory.subapertures.dtype))
    memory_tokens, key_pos = psf_decoder._build_memory_and_key_pos(memory)
    for block in psf_decoder.blocks:
        q = block(q, memory_tokens, key_pos)
    return psf_decoder.norm(q).float()


def _solve_flux_head_fisher_lbfgs(
    q_all: torch.Tensor,
    f_all: torch.Tensor,
    *,
    ridge: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit ``psf_decoder.flux.{weight, bias}`` via float64 Fisher-Cholesky warm-start + float32 strong-Wolfe L-BFGS."""
    q32 = q_all.detach().to(device="cpu", dtype=torch.float32)
    f32 = f_all.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    n_q, dim = int(q32.shape[0]), int(q32.shape[1])
    if n_q < 1 or dim < 1:
        raise ValueError("Cannot calibrate flux head on empty query table")

    q64 = q32.to(torch.float64)
    f64 = f32.to(torch.float64)
    y = f64.clamp(1e-6, 1.0 - 1e-6)
    z = torch.log(y / (1.0 - y))
    omega = (y * (1.0 - y)).square().clamp_min(1e-12)

    ones = torch.ones((n_q, 1), dtype=torch.float64)
    x_aug = torch.cat((q64, ones), dim=1)  # [N_q, D + 1]
    a_mat = ((x_aug.T * omega.unsqueeze(0)) @ x_aug) / float(n_q)
    reg = torch.full((dim + 1,), float(ridge), dtype=torch.float64)
    reg[-1] = 0.0
    a_reg = a_mat + torch.diag(reg)
    rhs = (x_aug.T @ (omega * z)) / float(n_q)

    l_fac, info = torch.linalg.cholesky_ex(a_reg)
    if int(info.item()) == 0:
        theta0 = torch.cholesky_solve(rhs.unsqueeze(1), l_fac).squeeze(1)
    else:
        theta0 = torch.linalg.lstsq(a_reg, rhs.unsqueeze(1)).solution.squeeze(1)

    w0 = theta0[:dim].to(torch.float32).reshape(1, dim)
    b0 = theta0[dim : dim + 1].to(torch.float32).reshape(1)

    ridge_f = float(ridge)

    def _objective(w_t: torch.Tensor, b_t: torch.Tensor) -> torch.Tensor:
        pred = torch.sigmoid(q32 @ w_t.T + b_t).squeeze(-1)
        return (pred - f32).square().mean() + ridge_f * w_t.square().sum()

    with torch.no_grad():
        loss_warm = float(_objective(w0, b0).item())

    w_opt = w0.clone().detach().requires_grad_(True)
    b_opt = b0.clone().detach().requires_grad_(True)
    optimizer = torch.optim.LBFGS(
        [w_opt, b_opt],
        lr=1.0,
        max_iter=100,
        history_size=50,
        tolerance_grad=1e-9,
        tolerance_change=1e-11,
        line_search_fn="strong_wolfe",
    )

    def _closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = _objective(w_opt, b_opt)
        loss.backward()
        return loss

    optimizer.step(_closure)
    with torch.no_grad():
        loss_lbfgs = float(_objective(w_opt, b_opt).item())
        if (
            math.isfinite(loss_lbfgs)
            and loss_lbfgs <= loss_warm
            and bool(torch.isfinite(w_opt).all())
            and bool(torch.isfinite(b_opt).all())
        ):
            return w_opt.detach().clone(), b_opt.detach().clone()
    return w0.detach().clone(), b0.detach().clone()


def _pop_flux_adamw_state(
    adamw_sd: dict[str, Any],
    model: PSFReconstructionTransformer,
    *,
    encoder_lr_scale: float,
) -> list[int]:
    """Remove the 2 ``psf_decoder.flux`` parameter entries from saved ``AdamW`` state without needing ``Muon``."""
    param_groups = adamw_sd.get("param_groups")
    state_dict = adamw_sd.get("state")
    if not isinstance(param_groups, list) or not isinstance(state_dict, dict):
        raise ValueError("Invalid saved AdamW state_dict structure in checkpoint")

    if float(encoder_lr_scale) == 1.0:
        _muon, decay_params, no_decay_params = partition_exposure_parameters(model)
        expected_groups = [decay_params, no_decay_params]
    else:
        split = partition_exposure_encoder_decoder_parameters(model)
        expected_groups = [
            split["enc_decay"],
            split["enc_no_decay"],
            split["dec_decay"],
            split["dec_no_decay"],
        ]

    if len(expected_groups) != len(param_groups):
        raise ValueError(
            f"Saved AdamW param_groups count ({len(param_groups)}) disagrees with expected "
            f"{len(expected_groups)} groups for encoder_lr_scale={encoder_lr_scale}"
        )

    flux_param_ids = {id(model.psf_decoder.flux.weight), id(model.psf_decoder.flux.bias)}
    popped: list[int] = []
    for g_idx, (exp_grp, saved_grp) in enumerate(zip(expected_groups, param_groups, strict=True)):
        saved_ids = saved_grp.get("params")
        if not isinstance(saved_ids, list) or len(saved_ids) != len(exp_grp):
            raise ValueError(
                f"Saved AdamW param_group[{g_idx}] length "
                f"({len(saved_ids) if isinstance(saved_ids, list) else 'invalid'}) "
                f"disagrees with expected length {len(exp_grp)}"
            )
        for p_idx, param in enumerate(exp_grp):
            if id(param) in flux_param_ids:
                key = int(saved_ids[p_idx])
                state_dict.pop(key, None)
                popped.append(key)

    if len(popped) != 2:
        raise ValueError(f"Expected to locate 2 psf_decoder.flux AdamW parameter indices, found {len(popped)}")
    return popped


def _non_flux_state_equal(
    sd_a: dict[str, torch.Tensor],
    sd_b: dict[str, torch.Tensor],
) -> bool:
    keys_a = {k for k in sd_a if k not in _FLUX_HEAD_STATE_KEYS}
    keys_b = {k for k in sd_b if k not in _FLUX_HEAD_STATE_KEYS}
    if keys_a != keys_b:
        return False
    for k in keys_a:
        ta, tb = sd_a[k], sd_b[k]
        if ta.dtype != tb.dtype or ta.shape != tb.shape or not torch.equal(ta, tb):
            return False
    return True


def run_psfr_calibrate_flux(args: Any) -> dict[str, Any]:
    """Surgically recalibrate ``psf_decoder.flux.{weight, bias}`` on ``pixel_softmax`` checkpoints to 1x Parseval flux."""
    manifest_path = Path(args.manifest)
    checkpoint_path = Path(args.checkpoint)
    raw_output = getattr(args, "output", None)
    output_path = Path(raw_output) if raw_output is not None else None
    include_companions = bool(getattr(args, "include_companions", False))

    if output_path is not None and include_companions:
        raise ValueError("--output and --include-companions are mutually exclusive")

    raw_max_exp = getattr(args, "max_exposures", 256)
    raw_num_fields = getattr(args, "num_fields", 64)
    raw_anchors = getattr(args, "chromatic_anchors", 8)
    raw_ridge = getattr(args, "ridge", 1e-3)
    raw_num_workers = getattr(args, "num_workers", 0)
    raw_frame_chunk = getattr(args, "frame_chunk", 25)
    raw_seed = getattr(args, "seed", 0)
    device_arg = getattr(args, "device", None)

    if isinstance(raw_max_exp, bool) or not isinstance(raw_max_exp, numbers.Integral) or int(raw_max_exp) < 1:
        raise ValueError("max_exposures must be an integer >= 1")
    if isinstance(raw_num_fields, bool) or not isinstance(raw_num_fields, numbers.Integral) or int(raw_num_fields) < 1:
        raise ValueError("num_fields must be an integer >= 1")
    if isinstance(raw_anchors, bool) or not isinstance(raw_anchors, numbers.Integral) or int(raw_anchors) < 0:
        raise ValueError("chromatic_anchors must be an integer >= 0")
    if (
        isinstance(raw_ridge, bool)
        or not isinstance(raw_ridge, numbers.Real)
        or not math.isfinite(float(raw_ridge))
        or float(raw_ridge) < 0.0
    ):
        raise ValueError("ridge must be a finite nonnegative number")
    if isinstance(raw_num_workers, bool) or not isinstance(raw_num_workers, numbers.Integral) or int(raw_num_workers) < 0:
        raise ValueError("num_workers must be an integer >= 0")
    if isinstance(raw_frame_chunk, bool) or not isinstance(raw_frame_chunk, numbers.Integral) or int(raw_frame_chunk) < 1:
        raise ValueError("frame_chunk must be an integer >= 1")
    if isinstance(raw_seed, bool) or not isinstance(raw_seed, numbers.Integral):
        raise ValueError("seed must be an integer")

    max_exposures = int(raw_max_exp)
    num_fields = int(raw_num_fields)
    chromatic_anchors = int(raw_anchors)
    ridge = float(raw_ridge)
    num_workers = int(raw_num_workers)
    frame_chunk = int(raw_frame_chunk)
    seed = int(raw_seed)

    target_paths = _resolve_flux_cal_targets(checkpoint_path, include_companions)

    # Load and validate all target checkpoints upfront before touching disk.
    records = read_supervised_exposures(manifest_path, reject_long_psf=True)
    pupil_np = calibrated_amplitude(exposure_pupil(records[0])).numpy()

    loaded_targets: list[tuple[Path, dict[str, Any], ExposureConfig, dict[str, Any]]] = []
    for t_path in target_paths:
        saved = torch.load(t_path, map_location="cpu", weights_only=True)
        if not isinstance(saved, dict) or "model" not in saved or "settings" not in saved:
            raise ValueError(f"Checkpoint {t_path} is not a valid supervised PSFR checkpoint")
        saved_settings = dict(saved["settings"])
        if "config" not in saved_settings:
            raise ValueError(f"Checkpoint {t_path} is missing settings['config']")
        ckpt_cfg_dict = _normalize_checkpoint_config_dict(saved_settings["config"])
        psf_head = str(ckpt_cfg_dict["psf_head"])
        if psf_head != "pixel_softmax":
            raise ValueError(
                f"psfr calibrate-flux only supports psf_head='pixel_softmax'; got {psf_head!r} in {t_path}"
            )
        model_sd = saved["model"]
        if not isinstance(model_sd, dict) or not _FLUX_HEAD_STATE_KEYS.issubset(model_sd):
            raise ValueError(f"Checkpoint {t_path} is missing psf_decoder.flux parameters")
        ckpt_pupil = model_sd["pupil"].cpu().numpy()
        if not np.array_equal(ckpt_pupil, pupil_np):
            raise ValueError(f"Manifest pupil differs from checkpoint pupil in {t_path}")
        cfg = ExposureConfig(**ckpt_cfg_dict)
        loaded_targets.append((t_path, saved, cfg, saved_settings))

    # Deterministic 1-window-per-unique-run_id sampling across up to max_exposures runs.
    by_run: dict[str, list[Any]] = {}
    for rec in records:
        ref = coerce_exposure_ref(rec)
        rid = exposure_run_id(ref) or ref.name
        by_run.setdefault(rid, []).append(ref)
    sorted_run_ids = sorted(by_run.keys())
    rng = np.random.default_rng(seed)
    if len(sorted_run_ids) > max_exposures:
        chosen_run_idx = np.sort(rng.choice(len(sorted_run_ids), size=max_exposures, replace=False))
        selected_run_ids = [sorted_run_ids[int(i)] for i in chosen_run_idx]
    else:
        selected_run_ids = sorted_run_ids
    selected_records = [by_run[rid][int(rng.integers(0, len(by_run[rid])))] for rid in selected_run_ids]

    device = resolve_device(device_arg if device_arg is not None else "auto")
    if device.type == "mps":
        check_mps_bf16()
    use_bf16 = device.type == "mps" or (device.type == "cuda" and torch.cuda.is_bf16_supported())

    anchor_wls_nm = (
        np.linspace(1170.0, 2310.0, chromatic_anchors, dtype=np.float64)
        if chromatic_anchors > 1
        else (np.array([1740.0], dtype=np.float64) if chromatic_anchors == 1 else np.empty((0,), dtype=np.float64))
    )

    cached_extractions: list[
        tuple[dict[str, Any], dict[str, torch.Tensor], torch.Tensor, torch.Tensor, PSFReconstructionTransformer]
    ] = []
    results_by_path: dict[str, dict[str, Any]] = {}

    for t_path, saved, cfg, saved_settings in loaded_targets:
        orig_sd: dict[str, torch.Tensor] = saved["model"]
        command_mode = str(saved_settings.get("command_mode", "real"))
        cadence_s = float(saved_settings.get("cadence_s", 0.002))
        command_delay_steps = int(saved_settings.get("command_delay_steps", 1))
        telemetry_features = {
            str(k): int(v) for k, v in dict(saved_settings.get("telemetry_features", {})).items()
        }
        telemetry_names = sorted(telemetry_features)

        cfg_no_chunk = asdict(cfg)
        cfg_no_chunk.pop("frame_chunk", None)
        meta_sig = {
            "cfg": cfg_no_chunk,
            "command_mode": command_mode,
            "cadence_s": cadence_s,
            "command_delay_steps": command_delay_steps,
            "telemetry_features": telemetry_features,
        }

        reused_q_norm = False
        q_all: torch.Tensor | None = None
        f_all: torch.Tensor | None = None
        model_cpu: PSFReconstructionTransformer | None = None
        for prev_sig, prev_sd, prev_q, prev_f, prev_model_cpu in cached_extractions:
            if prev_sig == meta_sig and _non_flux_state_equal(orig_sd, prev_sd):
                q_all = prev_q
                f_all = prev_f
                model_cpu = prev_model_cpu
                reused_q_norm = True
                break

        if q_all is None or f_all is None or model_cpu is None:
            run_cfg = replace(cfg, frame_chunk=frame_chunk)
            adapters = {
                name: TelemetryAdapter(telemetry_features[name], run_cfg.dim)
                for name in telemetry_names
            }
            model = PSFReconstructionTransformer(pupil_np, run_cfg, telemetry_adapters=adapters)
            load_sd = dict(orig_sd)
            load_sd.setdefault(
                "encoder.spatial.command_scale",
                torch.ones(run_cfg.modes, dtype=torch.float32),
            )
            model.load_state_dict(load_sd, strict=True)
            model = model.to(device).eval()

            dataset = SpeculaSupervisedDataset(
                selected_records,
                pupil_np,
                telemetry_names,
                run_cfg.modes,
                cadence_s=cadence_s,
                command_delay_steps=command_delay_steps,
                command_mode=command_mode,
                mode="val",
                num_fields=num_fields,
                seed=seed,
            )
            loader = build_specula_dataloader(dataset, num_workers=num_workers, device=device)

            q_chunks: list[torch.Tensor] = []
            f_chunks: list[torch.Tensor] = []
            anchor_q_template: torch.Tensor | None = None
            if chromatic_anchors > 0:
                anchor_q_template = torch.zeros((1, chromatic_anchors, 3), device=device, dtype=torch.float32)
                anchor_q_template[0, :, 2] = torch.tensor(anchor_wls_nm, device=device, dtype=torch.float32)

            with torch.inference_mode():
                for batch in loader:
                    non_blocking = device.type == "cuda"
                    frames = batch["frames"].to(device, non_blocking=non_blocking)
                    commands = batch["commands"].to(device, non_blocking=non_blocking)
                    telemetry = {
                        name: (
                            vals.to(device, non_blocking=non_blocking),
                            ts.to(device, non_blocking=non_blocking),
                        )
                        for name, (vals, ts) in batch["telemetry"].items()
                    }
                    queries = batch["queries"].to(device, non_blocking=non_blocking)
                    target_stamps = batch["target_stamps"].to(device, non_blocking=non_blocking)
                    cat_fluxes = target_stamps.to(torch.float32).sum(dim=(-1, -2))

                    if anchor_q_template is not None:
                        target_phase = batch["target_phase"].to(device, non_blocking=non_blocking)
                        anchor_flux_list = []
                        for wl_nm in anchor_wls_nm:
                            wl_t = torch.tensor([float(wl_nm)], device=device, dtype=torch.float32)
                            psf_anchor = integrated_on_axis_psf(target_phase, model.pupil, wl_t, model.cfg)
                            anchor_flux_list.append(psf_anchor.to(torch.float32).sum(dim=(-1, -2)))
                        anchor_fluxes = torch.stack(anchor_flux_list, dim=1)  # [1, K]
                        all_queries = torch.cat((queries, anchor_q_template), dim=1)
                        all_fluxes = torch.cat((cat_fluxes, anchor_fluxes), dim=1)
                    else:
                        all_queries = queries
                        all_fluxes = cat_fluxes

                    if (
                        not bool(torch.isfinite(all_fluxes).all())
                        or not bool((all_fluxes >= 0.0).all())
                        or not bool((all_fluxes <= 1.0 + 1e-4).all())
                    ):
                        raise ValueError(
                            "Calibration target crop fluxes must be finite and within [0, 1 + 1e-4]"
                        )

                    with _sdpa_backend_context(device), torch.autocast(
                        device.type, dtype=torch.bfloat16, enabled=use_bf16
                    ):
                        memory = model.encode(frames, commands, telemetry=telemetry)
                        q_norm = _decode_psf_query_latents(model.psf_decoder, memory, all_queries)

                    q_chunks.append(q_norm[0].detach().to(device="cpu", dtype=torch.float32))
                    f_chunks.append(all_fluxes[0].detach().to(device="cpu", dtype=torch.float32))

            q_all = torch.cat(q_chunks, dim=0)
            f_all = torch.cat(f_chunks, dim=0)
            model_cpu = model.to("cpu")
            cached_extractions.append((meta_sig, orig_sd, q_all, f_all, model_cpu))

        w_orig = orig_sd["psf_decoder.flux.weight"].detach().to(device="cpu", dtype=torch.float32)
        b_orig = orig_sd["psf_decoder.flux.bias"].detach().to(device="cpu", dtype=torch.float32)
        with torch.no_grad():
            pred_before = torch.sigmoid(q_all @ w_orig.T + b_orig).squeeze(-1)
            pre_mae = float((pred_before - f_all).abs().mean().item())
            pre_mse = float((pred_before - f_all).square().mean().item())

        w_cal, b_cal = _solve_flux_head_fisher_lbfgs(q_all, f_all, ridge=ridge)
        with torch.no_grad():
            pred_after = torch.sigmoid(q_all @ w_cal.T + b_cal).squeeze(-1)
            if (
                not bool(torch.isfinite(pred_after).all())
                or not bool((pred_after > 0.0).all())
                or not bool((pred_after <= 1.0).all())
            ):
                raise ValueError("Calibrated crop-flux predictions violate 0.0 < F_hat <= 1.0")
            post_mae = float((pred_after - f_all).abs().mean().item())
            post_mse = float((pred_after - f_all).square().mean().item())

        new_sd = dict(orig_sd)
        new_sd["psf_decoder.flux.weight"] = w_cal.to(
            dtype=orig_sd["psf_decoder.flux.weight"].dtype, device="cpu"
        ).clone()
        new_sd["psf_decoder.flux.bias"] = b_cal.to(
            dtype=orig_sd["psf_decoder.flux.bias"].dtype, device="cpu"
        ).clone()
        if not _non_flux_state_equal(new_sd, orig_sd):
            raise AssertionError("Non-flux state_dict tensors diverged during flux head calibration")
        saved["model"] = new_sd

        popped_keys: list[int] = []
        opts = saved.get("optimizers")
        if isinstance(opts, dict) and isinstance(opts.get("adamw"), dict):
            popped_keys = _pop_flux_adamw_state(
                opts["adamw"],
                model_cpu,
                encoder_lr_scale=float(saved_settings.get("encoder_lr_scale", 1.0)),
            )

        cal_meta = {
            "method": "fisher_cholesky_lbfgs",
            "ridge": ridge,
            "num_exposures": len(selected_records),
            "num_fields": num_fields,
            "chromatic_anchors": chromatic_anchors,
            "num_queries": int(q_all.shape[0]),
            "seed": seed,
            "reused_q_norm": reused_q_norm,
            "pre_flux_mae": pre_mae,
            "post_flux_mae": post_mae,
            "pre_flux_mse": pre_mse,
            "post_flux_mse": post_mse,
            "pred_flux_min": float(pred_after.min().item()),
            "pred_flux_max": float(pred_after.max().item()),
            "weight_l2_norm": float(w_cal.norm().item()),
            "bias": float(b_cal.item()),
            "popped_adamw_state_keys": popped_keys,
        }
        saved["flux_head_calibration"] = cal_meta

        if output_path is None:
            backup_path = t_path.with_suffix(".pre_fluxcal.pt")
            if not backup_path.exists():
                _atomic_copy_file(t_path, backup_path)
            _atomic_save_checkpoint(saved, t_path)
            dest_path = t_path
        else:
            _atomic_save_checkpoint(saved, output_path)
            dest_path = output_path

        results_by_path[str(dest_path)] = cal_meta
        print(
            f"[psfr calibrate-flux] {dest_path.name}: "
            f"pre_mae={pre_mae:.6f} -> post_mae={post_mae:.6f} "
            f"(N_exp={len(selected_records)}, N_q={int(q_all.shape[0])}, reused_q_norm={reused_q_norm})"
        )

    return {
        "manifest": str(manifest_path.resolve()),
        "num_exposures": len(selected_records),
        "checkpoints": results_by_path,
    }


__all__ = [
    "COMMAND_MODE_CHOICES",
    "LAYERSCALE_LOG_INTERVAL",
    "MAX_PROBES_DIR_BYTES",
    "MAX_PROBE_SNAPSHOT_BYTES",
    "accumulate_pretrain_eval_step",
    "build_probe_step_schedule",
    "check_mps_bf16",
    "companion_checkpoint_path",
    "companion_history_path",
    "companion_probes_dir",
    "compute_layerscale_rms",
    "encoder_training_settings",
    "resolve_pretrain_sobol_hyperparams",
    "resolve_sobol_hyperparams",
    "run_psfr_calibrate_flux",
    "run_psfr_pretrain",
    "run_psfr_pretrain_eval",
    "run_psfr_profile",
    "run_psfr_train",
]
