"""Closed-loop PSFR MultiMAE pretraining and exposure profiling runners."""

from __future__ import annotations

import json
import math
import os
import statistics
import time
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ultimate_project.data.specula import (
    batch_tensor,
    exposure_frames,
    exposure_readings,
    read_exposures,
    training_scales,
)
from ultimate_project.models import (
    ExposureConfig,
    PSFReconstructionTransformer,
    TelemetryAdapter,
    TubeMaskPretrainer,
)
from ultimate_project.training.distributed import resolve_device
from ultimate_project.training.optimizers import (
    build_exposure_optimizers,
    build_pretrainer_optimizers,
)
from ultimate_project.training.psfr_losses import supervised_losses


def encoder_training_settings(settings: dict[str, Any]) -> dict[str, Any]:
    """Compare the parameters used by the pretrainer across checkpoint formats."""
    config = settings["config"].copy()
    # MultiMAE checkpoints contain the encoder and telemetry reconstruction heads.
    config.pop("phase_depth", None)
    config.pop("psf_depth", None)
    return {**settings, "config": config}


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


def run_psfr_pretrain(args: Any) -> dict[str, Any]:
    """Pretrain the shared closed-loop telemetry encoder on SPECULA exposures listed in a CSV manifest."""
    if args.epochs < 1 or args.max_targets < 1:
        raise ValueError("epochs and max-targets must be positive")
    if args.command_delay_steps < 0:
        raise ValueError("command-delay-steps must be nonnegative")
    if not 0 < args.mask_fraction < 1 or not 0 <= args.source_dropout <= 1:
        raise ValueError("Use 0 < mask-fraction < 1 and 0 <= source-dropout <= 1")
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
    pupil = np.load(records[0][0] / "pupil.npy")
    device = resolve_device(args.device)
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
    trainer = TubeMaskPretrainer(science, command_scale=scales["dm"]).to(device).train()
    del science

    muon, adamw = build_pretrainer_optimizers(trainer)
    optimizers = (muon, adamw)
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

    start_epoch = 0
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
        trainer.load_state_dict(saved["pretrainer"])
        muon.load_state_dict(saved_opts["muon"])
        adamw.load_state_dict(saved_opts["adamw"])
        start_epoch = saved["epoch"]
        del saved

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    last_state: dict[str, Any] = dict(epoch=start_epoch, settings=settings)
    for epoch in range(start_epoch, args.epochs):
        order = torch.randperm(
            len(records),
            generator=torch.Generator().manual_seed(args.seed + epoch),
        )
        totals: Counter[str] = Counter()
        counts: Counter[str] = Counter()
        for index in order.tolist():
            path, speed = records[index]
            frames = exposure_frames(path, pupil, args.cadence_s).to(device)
            readings = exposure_readings(
                path,
                names,
                cfg.modes,
                frames.shape[1],
                cadence_s=args.cadence_s,
                delay_steps=args.command_delay_steps,
            )
            commands = batch_tensor(readings.pop("dm")[0], device)
            telemetry = {
                name: (batch_tensor(values, device), batch_tensor(times, device))
                for name, (values, times) in readings.items()
            }
            seed = args.seed + epoch * len(records) + index
            generator = torch.Generator(device=device).manual_seed(seed)
            backend = nullcontext()
            if device.type == "cuda":
                from torch.nn.attention import SDPBackend, sdpa_kernel

                backend = sdpa_kernel([
                    SDPBackend.FLASH_ATTENTION,
                    SDPBackend.EFFICIENT_ATTENTION,
                    SDPBackend.CUDNN_ATTENTION,
                ])
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            with backend, torch.autocast(
                device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda" and torch.cuda.is_bf16_supported(),
            ):
                result = trainer(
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
            loss = result["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainer.parameters(), 1.0, error_if_nonfinite=True)
            for optimizer in optimizers:
                optimizer.step()
            for name, value in result["losses"].items():
                totals[name] += value.item()
                counts[name] += 1

        state = dict(
            epoch=epoch + 1,
            settings=settings,
            pretrainer=trainer.state_dict(),
            encoder=trainer.encoder.state_dict(),
            optimizers={"muon": muon.state_dict(), "adamw": adamw.state_dict()},
        )
        temporary = checkpoint_path.with_suffix(checkpoint_path.suffix + f".{os.getpid()}.tmp")
        torch.save(state, temporary)
        os.replace(temporary, checkpoint_path)
        last_state = state
        metrics = ", ".join(
            f"{name}={totals[name] / counts[name]:.6g} ({counts[name]} exposures)"
            for name in sorted(counts)
        )
        print(f"Epoch {epoch + 1} masked reconstruction MSE: {metrics}", flush=True)

    return last_state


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
    optimizers = build_exposure_optimizers(model)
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
    norm = torch.tensor(0.0)
    for step in range(args.steps + 2):
        if synchronize is not None:
            synchronize()
        start = time.perf_counter()
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        backend = nullcontext()
        if args.cluster_profile:
            # A dense 104,000-token score matrix can exceed the memory of an entire GPU.
            from torch.nn.attention import SDPBackend, sdpa_kernel

            backend = sdpa_kernel([
                SDPBackend.FLASH_ATTENTION,
                SDPBackend.EFFICIENT_ATTENTION,
                SDPBackend.CUDNN_ATTENTION,
            ])
        with backend, torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            output = model(frames, commands, queries)
        loss = sum(supervised_losses(output, phase, stamp, model.pupil, phase_rms=1.0))
        if args.consistency:
            loss = loss + 0.1 * model.on_axis_consistency(output, queries)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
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
        last_grad_norm=norm.item(),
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
    "encoder_training_settings",
    "run_psfr_pretrain",
    "run_psfr_profile",
]
