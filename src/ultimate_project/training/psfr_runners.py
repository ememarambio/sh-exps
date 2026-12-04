"""Closed-loop PSFR MultiMAE pretraining and exposure profiling runners."""

from __future__ import annotations

from collections import Counter
from contextlib import AbstractContextManager, nullcontext
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import statistics
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from ultimate_project.data.specula import (
    batch_tensor,
    exposure_frames,
    exposure_readings,
    read_exposures,
    training_scales,
    validate_disjoint_exposure_splits,
)
from ultimate_project.models import (
    ExposureConfig,
    PSFReconstructionTransformer,
    TelemetryAdapter,
    TubeMaskPretrainer,
)
from ultimate_project.training.distributed import (
    cleanup_distributed,
    is_main_process,
    optimizer_to_device,
    setup_distributed,
)
from ultimate_project.training.optimizers import (
    build_exposure_optimizers,
    build_pretrainer_optimizers,
    clip_psfr_grad_norms,
    set_all_lrs,
    zero_optimizers,
)
from ultimate_project.training.psfr_losses import supervised_losses
from ultimate_project.training.schedules import (
    psfr_schedule_bounds,
    psfr_schedule_lr,
    validate_psfr_schedule,
)


def encoder_training_settings(settings: dict[str, Any]) -> dict[str, Any]:
    """Compare the parameters used by the pretrainer across checkpoint formats."""
    config = settings["config"].copy()
    # MultiMAE checkpoints contain the encoder and telemetry reconstruction heads;
    # ignore decoder-only keys so pre-ablation checkpoints resume and transfer cleanly.
    for key in ("phase_depth", "psf_depth", "decoder_dim", "psf_use_commands"):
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


def _load_exposure_inputs(
    path: Path,
    pupil: np.ndarray,
    names: list[str],
    modes: int,
    cadence_s: float,
    delay_steps: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    frames = exposure_frames(path, pupil, cadence_s).to(device)
    readings = exposure_readings(
        path,
        names,
        modes,
        frames.shape[1],
        cadence_s=cadence_s,
        delay_steps=delay_steps,
    )
    commands = batch_tensor(readings.pop("dm")[0], device)
    telemetry = {
        name: (batch_tensor(values, device), batch_tensor(times, device))
        for name, (values, times) in readings.items()
    }
    return frames, commands, telemetry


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


@torch.no_grad()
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


def run_psfr_pretrain(args: Any) -> dict[str, Any]:
    """Pretrain the shared closed-loop telemetry encoder on SPECULA exposures listed in a CSV manifest."""
    if args.epochs < 1 or args.max_targets < 1:
        raise ValueError("epochs and max-targets must be positive")
    if args.command_delay_steps < 0:
        raise ValueError("command-delay-steps must be nonnegative")
    if not 0 < args.mask_fraction < 1 or not 0 <= args.source_dropout <= 1:
        raise ValueError("Use 0 < mask-fraction < 1 and 0 <= source-dropout <= 1")

    lr = float(getattr(args, "lr", 2e-4))
    weight_decay = float(getattr(args, "weight_decay", 0.05))
    clip_grad = float(getattr(args, "clip_grad", 1.0))
    raw_grad_accum = getattr(args, "grad_accum", None)
    schedule_raw = getattr(args, "schedule", "wsd")
    warmup_fraction = float(getattr(args, "warmup_fraction", 0.05))
    cooldown_fraction = float(getattr(args, "cooldown_fraction", 0.20))
    min_lr_ratio = float(getattr(args, "min_lr_ratio", 0.1))
    val_manifest_arg = getattr(args, "val_manifest", None)

    if not math.isfinite(weight_decay) or weight_decay < 0.0:
        raise ValueError("weight-decay must be finite and nonnegative")
    if not math.isfinite(clip_grad) or clip_grad < 0.0:
        raise ValueError("clip-grad must be finite and nonnegative")
    if raw_grad_accum is not None and (isinstance(raw_grad_accum, bool) or int(raw_grad_accum) < 1):
        raise ValueError("grad-accum must be a positive integer")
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

    records = read_exposures(manifest_path, args.max_wind_mps)
    val_records: list[tuple[Path, float]] | None = None
    if val_manifest_arg is not None:
        val_records = read_exposures(Path(val_manifest_arg), args.max_wind_mps)
        validate_disjoint_exposure_splits(records, val_records)

    pupil = np.load(records[0][0] / "pupil.npy")
    distributed, rank, local_rank, world_size, device = setup_distributed(args.device)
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

        torch.manual_seed(args.seed)
        overrides = {
            k: v
            for k, v in vars(args).items()
            if k in ("dim", "heads", "encoder_pairs") and v is not None
        }
        cfg = ExposureConfig(**overrides, encoder_attention=args.encoder_attention)
        scales = training_scales(
            records,
            names,
            cfg.modes,
            cadence_s=args.cadence_s,
            delay_steps=args.command_delay_steps,
        )
        adapters = {
            name: TelemetryAdapter(len(scales[name]), cfg.dim, target_scale=scales[name])
            for name in names
        }
        science = PSFReconstructionTransformer(pupil, cfg, telemetry_adapters=adapters)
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
            exposures=[(str(path), wind) for path, wind in records],
        )

        steps_per_epoch = math.ceil(len(records) / world_size)
        updates_per_epoch = math.ceil(steps_per_epoch / grad_accum)
        total_updates = updates_per_epoch * int(args.epochs)
        _, cooldown_start = psfr_schedule_bounds(
            total_updates,
            schedule=schedule_mode,
            warmup_fraction=warmup_fraction,
            cooldown_fraction=cooldown_fraction,
        )

        stable_path = companion_checkpoint_path(checkpoint_path, "stable")
        best_path = companion_checkpoint_path(checkpoint_path, "best")

        start_epoch = 0
        global_step = 0
        best_val_loss = math.inf
        saved_stable = False

        if args.resume:
            saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            if (
                encoder_training_settings(saved["settings"]) != encoder_training_settings(settings)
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
            base_trainer.load_state_dict(saved["pretrainer"])
            muon.load_state_dict(saved_opts["muon"])
            adamw.load_state_dict(adamw_state)
            optimizer_to_device(muon, device)
            optimizer_to_device(adamw, device)
            start_epoch = int(saved["epoch"])
            global_step = int(saved.get("global_step", start_epoch * updates_per_epoch))
            best_val_loss = float(saved.get("best_val_loss", math.inf))
            saved_stable = bool(saved.get("saved_stable", False)) and (
                global_step >= cooldown_start
            )
            del saved

        if distributed:
            dist.barrier()

        def _make_state(epoch_value: int) -> dict[str, Any]:
            return dict(
                epoch=epoch_value,
                global_step=global_step,
                best_val_loss=best_val_loss,
                saved_stable=saved_stable,
                schedule=dict(
                    mode=schedule_mode,
                    lr=lr,
                    weight_decay=weight_decay,
                    clip_grad=clip_grad,
                    grad_accum=grad_accum,
                    warmup_fraction=warmup_fraction,
                    cooldown_fraction=cooldown_fraction,
                    min_lr_ratio=min_lr_ratio,
                    total_updates=total_updates,
                ),
                settings=settings,
                pretrainer=base_trainer.state_dict(),
                encoder=base_trainer.encoder.state_dict(),
                optimizers={"muon": muon.state_dict(), "adamw": adamw.state_dict()},
            )

        last_state: dict[str, Any] = dict(
            epoch=start_epoch,
            global_step=global_step,
            best_val_loss=best_val_loss,
            settings=settings,
        )
        source_keys = sorted({"spots", "dm", *names})

        for epoch in range(start_epoch, args.epochs):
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

            totals: Counter[str] = Counter()
            counts: Counter[str] = Counter()
            last_muon_norm = 0.0
            last_adamw_norm = 0.0
            last_lr = lr

            for window_start in range(0, len(rank_indices), grad_accum):
                if (
                    schedule_mode == "wsd"
                    and not saved_stable
                    and 0 < cooldown_start < total_updates
                    and global_step >= cooldown_start
                ):
                    saved_stable = True
                    if main_process:
                        _atomic_save_checkpoint(_make_state(epoch), stable_path)
                    if distributed:
                        dist.barrier()

                window = rank_indices[window_start : window_start + grad_accum]
                k_window = len(window)
                zero_optimizers(muon, adamw)

                for micro_idx, index in enumerate(window):
                    is_last_micro = micro_idx == k_window - 1
                    sync_ctx = (
                        forward_model.no_sync()
                        if (isinstance(forward_model, DDP) and not is_last_micro)
                        else nullcontext()
                    )
                    path, speed = records[index]
                    frames, commands, telemetry = _load_exposure_inputs(
                        path,
                        pupil,
                        names,
                        cfg.modes,
                        args.cadence_s,
                        args.command_delay_steps,
                        device,
                    )
                    step_seed = (
                        args.seed
                        + epoch * (steps_per_epoch * world_size)
                        + (window_start + micro_idx) * world_size
                        + rank
                    )
                    generator = torch.Generator(device=device).manual_seed(step_seed)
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
                                generator=generator,
                            )
                        scaled_loss = result["loss"] / float(k_window)
                        scaled_loss.backward()

                    for name, value in result["losses"].items():
                        totals[name] += float(value.item())
                        counts[name] += 1

                last_lr = psfr_schedule_lr(
                    global_step,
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
                global_step += 1

            reduced_train = _reduce_source_counters(totals, counts, source_keys, device, distributed)

            val_summary = ""
            improved_best = False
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

            if (
                schedule_mode == "wsd"
                and not saved_stable
                and 0 < cooldown_start < total_updates
                and global_step == cooldown_start
            ):
                saved_stable = True
                if main_process:
                    _atomic_save_checkpoint(_make_state(epoch + 1), stable_path)

            state = _make_state(epoch + 1)
            if main_process:
                _atomic_save_checkpoint(state, checkpoint_path)
                if improved_best:
                    _atomic_save_checkpoint(state, best_path)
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

        return last_state
    finally:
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
        if k in ("dim", "heads", "encoder_pairs", "phase_depth", "psf_depth", "frame_chunk") and v is not None
    }
    cfg = ExposureConfig(**geometry, **overrides, encoder_attention=args.encoder_attention)
    t = 2 if args.cpu_smoke else profile_frames
    side = 8 * cfg.patch_grid
    pupil = torch.ones(side, side)
    pupil[0, 0] = 0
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
        loss = sum(supervised_losses(output, phase, stamp, model.pupil, phase_rms=1.0))
        if args.consistency:
            loss = loss + 0.1 * model.on_axis_consistency(output, queries)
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
        heads=cfg.heads,
        encoder_attention=cfg.encoder_attention,
        encoder_pairs=cfg.encoder_pairs,
        phase_depth=cfg.phase_depth,
        psf_depth=cfg.psf_depth,
        frames=t,
        queries=32,
        frame_chunk=cfg.frame_chunk,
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


__all__ = [
    "check_mps_bf16",
    "companion_checkpoint_path",
    "encoder_training_settings",
    "run_psfr_pretrain",
    "run_psfr_profile",
]
