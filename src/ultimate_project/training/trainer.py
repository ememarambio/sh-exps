"""Single-frame deep-learning training loop, validation, and model forward dispatch."""

from __future__ import annotations

from contextlib import nullcontext
from itertools import islice
import os
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm.auto import tqdm

from ultimate_project.data.loaders import build_epoch_train_loader, build_val_loader
from ultimate_project.data.stats import WAVELENGTH_UM, DatasetStats
from ultimate_project.evaluation.metrics import pupil_masked_mse, reduce_mean, reduce_sum_count
from ultimate_project.models import build_model
from ultimate_project.optics.pupil import load_or_generate_pupil
from ultimate_project.training.checkpoints import (
    load_checkpoint,
    resolve_resume_path,
    save_checkpoint,
)
from ultimate_project.training.distributed import (
    broadcast_object,
    cleanup_distributed,
    get_cuda_mem_gb,
    is_main_process,
    make_batched_pupil,
    seed_everything,
    setup_distributed,
)
from ultimate_project.training.optimizers import (
    build_optimizers,
    get_lr,
    set_all_lrs,
    set_lr,
    step_optimizers,
    zero_optimizers,
)
from ultimate_project.training.precision import autocast_context, make_scaler
from ultimate_project.training.schedules import (
    compute_update_counts,
    linear_cooldown_lr,
    linear_warmup_lr,
)
from ultimate_project.visualization.training_plots import (
    log_line,
    log_model_histograms,
    log_validation_figure_from_batch,
    show_batch_training,
)

LOG_SCALARS_EVERY = 100
LOG_FIG_EVERY = 500
LOG_HIST_EVERY = 10_000


def _cfg_get(cfg: Any, name: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


def _resolve_model_type(cfg: Any) -> str:
    explicit = _cfg_get(cfg, "model", None)
    if explicit is not None:
        kind = str(explicit).lower()
        if kind in ("vit", "unet"):
            return kind
        raise ValueError(f"Unsupported DL model {explicit!r}; expected 'vit' or 'unet'.")
    if _cfg_get(cfg, "unet", False):
        return "unet"
    if _cfg_get(cfg, "densevit", False):
        return "vit"
    raise ValueError("Model type must be specified via 'model' in {'vit', 'unet'}.")


def _resolve_n_subaps(cfg: Any) -> int:
    val = _cfg_get(cfg, "n_subaps", _cfg_get(cfg, "nsubaps", None))
    if val is None:
        raise ValueError("Configuration must specify 'n_subaps' (or 'nsubaps').")
    return int(val)


def _resolve_stats(cfg: Any) -> DatasetStats:
    stats = _cfg_get(cfg, "stats", None)
    if isinstance(stats, DatasetStats):
        return stats
    stats_path = _cfg_get(cfg, "path_to_wds_stats", _cfg_get(cfg, "stats_path", None))
    if stats_path is None:
        raise ValueError("Configuration must provide 'path_to_wds_stats' or a DatasetStats instance.")
    wavelength_um = float(_cfg_get(cfg, "wavelength_um", WAVELENGTH_UM))
    return DatasetStats.from_file(stats_path, wavelength_um=wavelength_um)


def _resolve_pupil(cfg: Any, device: torch.device) -> torch.Tensor:
    pupil_arg = _cfg_get(cfg, "pupil", None)
    if pupil_arg is not None:
        pupil = (
            pupil_arg
            if torch.is_tensor(pupil_arg)
            else torch.as_tensor(np.asarray(pupil_arg), dtype=torch.float32)
        )
        return pupil.to(device=device, dtype=torch.float32)
    pupil_path = _cfg_get(cfg, "pupil_path", None)
    return load_or_generate_pupil(pupil_path=pupil_path, device=device, dtype=torch.float32)


def _build_dl_model(
    cfg: Any,
    model_type: str,
    n_subaps: int,
    pupil: torch.Tensor,
    device: torch.device,
) -> torch.nn.Module:
    return build_model(
        model_type,
        n_subaps=n_subaps,
        pupil=pupil,
        in_chans=int(_cfg_get(cfg, "in_chans", 1)),
        out_chans=int(_cfg_get(cfg, "out_chans", 1)),
        embed_dim=int(_cfg_get(cfg, "embed_dim", 144)),
        encoder_depth=int(_cfg_get(cfg, "encoder_depth", 12)),
        decoder_depth=int(_cfg_get(cfg, "decoder_depth", 3)),
        num_heads=int(_cfg_get(cfg, "num_heads", 6)),
        num_registers=int(_cfg_get(cfg, "num_registers", 4)),
        mlp_ratio=float(_cfg_get(cfg, "mlp_ratio", 4.0)),
        base_ch=int(_cfg_get(cfg, "base_ch", 18)),
        device=device,
    )


def create_summary_writer(tb_logdir: str | os.PathLike[str] | None):
    """Lazily construct a TensorBoard ``SummaryWriter`` only when ``tb_logdir`` is provided."""
    if tb_logdir is None:
        return None
    os.makedirs(tb_logdir, exist_ok=True)
    from torch.utils.tensorboard import SummaryWriter

    return SummaryWriter(os.fspath(tb_logdir))


def forward_dl_model(
    model: torch.nn.Module,
    model_type: str,
    frame: torch.Tensor,
    pupil_batch: torch.Tensor,
) -> torch.Tensor:
    """Dispatch forward pass for ``'vit'`` or ``'unet'``."""
    kind = str(model_type).lower()
    if kind == "unet":
        return model(frame, pupil_batch)
    if kind == "vit":
        return model(frame)
    raise ValueError(f"Unsupported model_type {model_type!r}; expected 'vit' or 'unet'.")


@torch.no_grad()
def evaluate_validation(
    model: torch.nn.Module,
    model_type: str,
    pupil: torch.Tensor,
    val_loader: Any,
    device: torch.device | str,
    precision: str = "bf16",
    max_batches: int | None = None,
    pbar: Any = None,
    main_process: bool = True,
    distributed: bool = False,
) -> dict[str, float] | None:
    """Evaluate pupil-masked MSE in ``float32`` across ``val_loader`` and reduce across ranks."""
    if val_loader is None:
        return None

    was_training = model.training
    model.eval()

    dev = torch.device(device)
    pupil_dev = pupil.to(dev)
    total_loss = 0.0
    num_batches = 0

    iterator = iter(val_loader) if max_batches is None else islice(iter(val_loader), int(max_batches))

    for frame, phase in iterator:
        frame = frame.to(dev, non_blocking=dev.type == "cuda")
        phase = phase.to(dev, non_blocking=dev.type == "cuda")
        pupil_batch = make_batched_pupil(pupil_dev, frame.shape[0])

        with autocast_context(dev, precision):
            pred = forward_dl_model(model, model_type, frame, pupil_batch)

        loss = pupil_masked_mse(pred, phase, pupil_dev)
        total_loss += float(loss.detach().float().item())
        num_batches += 1

        if pbar is not None and main_process:
            pbar.set_postfix(val_local=f"{total_loss / max(1, num_batches):.4e}", refresh=False)
            pbar.update(1)

    global_loss_sum, global_num_batches = reduce_sum_count(
        total_loss,
        num_batches,
        device=dev,
        distributed=distributed,
    )
    val_loss = global_loss_sum / max(1, global_num_batches)

    if was_training:
        model.train()

    return {"val_loss": float(val_loss)}


def run_training(cfg_or_args: Any) -> dict[str, Any]:
    """Run single-frame ``vit`` or ``unet`` training across CPU, MPS, or single/multi-GPU CUDA."""
    requested_device = _cfg_get(cfg_or_args, "device", "auto")
    distributed, rank, local_rank, _world_size, device = setup_distributed(requested_device)
    seed = int(_cfg_get(cfg_or_args, "seed", 1337))
    seed_everything(seed, rank)
    main_process = is_main_process(rank)

    if device.type == "cuda":
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    writer = None
    try:
        model_type = _resolve_model_type(cfg_or_args)
        n_subaps = _resolve_n_subaps(cfg_or_args)
        stats = _resolve_stats(cfg_or_args)
        pupil = _resolve_pupil(cfg_or_args, device=device)

        model = _build_dl_model(
            cfg_or_args,
            model_type=model_type,
            n_subaps=n_subaps,
            pupil=pupil,
            device=device,
        )
        if distributed:
            if device.type == "cuda":
                model = DDP(
                    model,
                    device_ids=[local_rank],
                    output_device=local_rank,
                    find_unused_parameters=False,
                )
            else:
                model = DDP(model, find_unused_parameters=False)

        shards = _cfg_get(cfg_or_args, "shards", None)
        if shards is None:
            raise ValueError("Configuration must specify 'shards'.")
        val_shards = _cfg_get(cfg_or_args, "val_shards", None)

        batch_size = int(_cfg_get(cfg_or_args, "batch_size", 32))
        val_batch_size = int(_cfg_get(cfg_or_args, "val_batch_size", 4))
        steps_per_epoch = int(_cfg_get(cfg_or_args, "steps_per_epoch", 2000))
        epochs = int(_cfg_get(cfg_or_args, "epochs", 50))
        num_workers = int(_cfg_get(cfg_or_args, "num_workers", 4))
        shuffle = int(_cfg_get(cfg_or_args, "shuffle", 10000))
        shardshuffle = _cfg_get(cfg_or_args, "shardshuffle", 64)
        pin_memory = _cfg_get(cfg_or_args, "pin_memory", None)

        grad_accum = int(_cfg_get(cfg_or_args, "grad_accum", 1))
        clip_grad = float(_cfg_get(cfg_or_args, "clip_grad", 0.0))
        precision = str(_cfg_get(cfg_or_args, "precision", "bf16"))

        lr = float(_cfg_get(cfg_or_args, "lr", 3e-4))
        beta1 = float(_cfg_get(cfg_or_args, "beta1", 0.9))
        adamw_beta2 = float(_cfg_get(cfg_or_args, "adamw_beta2", 0.999))
        adamw_eps = float(_cfg_get(cfg_or_args, "adamw_eps", 1e-8))
        weight_decay = float(_cfg_get(cfg_or_args, "weight_decay", 1e-4))

        warmup_steps = int(_cfg_get(cfg_or_args, "warmup_steps", 0))
        warmup_init_lr = float(_cfg_get(cfg_or_args, "warmup_init_lr", 1e-6))
        cooldown_steps = int(_cfg_get(cfg_or_args, "cooldown_steps", 0))
        val_batches = _cfg_get(cfg_or_args, "val_batches", 20)
        save_every = int(_cfg_get(cfg_or_args, "save_every", 1))

        outdir = os.fspath(_cfg_get(cfg_or_args, "outdir", "checkpoints"))
        tb_logdir = _cfg_get(cfg_or_args, "tb_logdir", None)
        savefigpath = _cfg_get(cfg_or_args, "savefigpath", None)
        no_tqdm = bool(_cfg_get(cfg_or_args, "no_tqdm", False))
        tqdm_mininterval = float(_cfg_get(cfg_or_args, "tqdm_mininterval", 5.0))

        train_loader = build_epoch_train_loader(
            shards=shards,
            stats=stats,
            batch_size=batch_size,
            steps_per_epoch=steps_per_epoch,
            num_workers=num_workers,
            shuffle=shuffle,
            shardshuffle=shardshuffle,
            distributed=distributed,
            pin_memory=pin_memory,
        )
        val_loader = (
            build_val_loader(
                shards=val_shards,
                stats=stats,
                batch_size=val_batch_size,
                num_workers=num_workers,
                distributed=distributed,
                partial=True,
                pin_memory=pin_memory,
            )
            if val_shards is not None
            else None
        )

        fixed_val_batch = None
        if main_process and val_loader is not None and (tb_logdir is not None or savefigpath is not None):
            fixed_val_batch = next(iter(val_loader), None)

        os.makedirs(outdir, exist_ok=True)
        writer = create_summary_writer(tb_logdir) if main_process else None

        muon_optimizer, adamw_optimizer, muon_names, adamw_names = build_optimizers(
            model=model,
            model_type=model_type,
            lr=lr,
            beta1=beta1,
            beta2=adamw_beta2,
            eps=adamw_eps,
            weight_decay=weight_decay,
        )

        _, total_updates = compute_update_counts(steps_per_epoch, epochs, grad_accum)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            adamw_optimizer,
            T_max=max(total_updates - warmup_steps - cooldown_steps, 1),
            eta_min=1e-6,
        )
        scaler = make_scaler(device, precision)

        if main_process:
            if muon_optimizer is not None:
                log_line(f"Muon params: {len(muon_names)}")
            log_line(f"AdamW params: {len(adamw_names)}")

        start_epoch = 0
        global_step = 0

        resume_path = (
            resolve_resume_path(
                resume=_cfg_get(cfg_or_args, "resume", None),
                auto_resume=bool(_cfg_get(cfg_or_args, "auto_resume", False)),
                outdir=outdir,
            )
            if main_process
            else None
        )
        resume_path = broadcast_object(resume_path, distributed, src=0)
        no_resume_opt = bool(_cfg_get(cfg_or_args, "no_resume_opt", False))
        resume_strict = bool(_cfg_get(cfg_or_args, "resume_strict", False))

        if resume_path is not None:
            resume_state = load_checkpoint(
                path=resume_path,
                model=model,
                muon_optimizer=None if no_resume_opt else muon_optimizer,
                adamw_optimizer=None if no_resume_opt else adamw_optimizer,
                scheduler=None if no_resume_opt else scheduler,
                scaler=None if no_resume_opt else scaler,
                device=device,
                load_optimizer=not no_resume_opt,
                load_scheduler=not no_resume_opt,
                load_scaler=not no_resume_opt,
                strict=resume_strict or (not no_resume_opt),
            )
            if not no_resume_opt:
                start_epoch = resume_state["start_epoch"]
                global_step = resume_state["global_step"]

        if distributed:
            dist.barrier()

        last_train_loss: float | None = None
        last_val_loss: float | None = None

        for epoch in range(start_epoch, epochs):
            model.train()
            t0 = time.time()
            zero_optimizers(muon_optimizer, adamw_optimizer)

            accum_loss_sum = torch.zeros((), device=device, dtype=torch.float32)
            accum_micro_steps = 0

            pbar = tqdm(
                total=steps_per_epoch,
                desc=f"epoch {epoch + 1}/{epochs}",
                disable=(not main_process) or no_tqdm,
                dynamic_ncols=True,
                mininterval=tqdm_mininterval,
                leave=True,
            )

            for step, (frame, phase) in enumerate(train_loader):
                if step >= steps_per_epoch:
                    break

                micro_step = step + 1
                do_update = ((micro_step % grad_accum) == 0) or (micro_step == steps_per_epoch)

                frame = frame.to(device, non_blocking=device.type == "cuda")
                phase = phase.to(device, non_blocking=device.type == "cuda")
                pupil_batch = make_batched_pupil(pupil, frame.shape[0])

                sync_ctx = (
                    model.no_sync()
                    if (isinstance(model, DDP) and not do_update)
                    else nullcontext()
                )
                with sync_ctx:
                    with autocast_context(device, precision):
                        pred = forward_dl_model(model, model_type, frame, pupil_batch)
                    raw_loss = pupil_masked_mse(pred, phase, pupil)
                    loss = raw_loss / grad_accum
                    if scaler.is_enabled():
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()

                accum_loss_sum += raw_loss.detach().float()
                accum_micro_steps += 1

                loss_mean = None
                step_lr = get_lr(adamw_optimizer)

                if do_update:
                    if warmup_steps > 0 and global_step < warmup_steps:
                        step_lr = linear_warmup_lr(
                            step_idx=global_step,
                            warmup_steps=warmup_steps,
                            lr_start=warmup_init_lr,
                            lr_target=lr,
                        )
                        set_all_lrs(step_lr, muon_optimizer, adamw_optimizer)
                        in_cosine = False
                    elif cooldown_steps > 0 and global_step >= total_updates - cooldown_steps:
                        step_lr = linear_cooldown_lr(
                            total_updates=total_updates,
                            global_step=global_step,
                            cooldown_steps=cooldown_steps,
                            lr_peak=1e-6,
                            lr_end=1e-12,
                        )
                        set_all_lrs(step_lr, muon_optimizer, adamw_optimizer)
                        in_cosine = False
                    else:
                        step_lr = get_lr(adamw_optimizer)
                        if muon_optimizer is not None:
                            set_lr(muon_optimizer, step_lr)
                        in_cosine = True

                    step_optimizers(
                        model=model,
                        muon_optimizer=muon_optimizer,
                        adamw_optimizer=adamw_optimizer,
                        scaler=scaler,
                        clip_grad=clip_grad,
                    )
                    if in_cosine:
                        scheduler.step()

                    train_loss_update = accum_loss_sum / max(1, accum_micro_steps)
                    accum_loss_sum.zero_()
                    accum_micro_steps = 0

                    loss_mean = reduce_mean(train_loss_update, distributed)
                    last_train_loss = float(loss_mean.item())

                    if main_process:
                        if global_step % LOG_SCALARS_EVERY == 0 or global_step == total_updates - 1:
                            if writer is not None:
                                writer.add_scalar("train/loss", last_train_loss, global_step)
                                writer.add_scalar("train/lr", step_lr, global_step)
                                mem_gb = get_cuda_mem_gb(device)
                                if mem_gb is not None:
                                    writer.add_scalar("train/memory_gb", mem_gb[0], global_step)

                        if global_step % LOG_HIST_EVERY == 0 or global_step == total_updates - 1:
                            log_model_histograms(writer, model, global_step)

                    global_step += 1

                if main_process:
                    if do_update and loss_mean is not None:
                        pbar.set_postfix(
                            upd=f"{global_step}",
                            loss=f"{loss_mean.item():.4e}",
                            lr=f"{step_lr:.2e}",
                            refresh=False,
                        )
                    pbar.update(1)

                if not do_update:
                    continue

                do_fig = (
                    (val_shards is not None)
                    and (writer is not None or savefigpath is not None)
                    and (global_step % LOG_FIG_EVERY == 0 or global_step == 1)
                )
                if do_fig:
                    if distributed:
                        dist.barrier()
                    if main_process and fixed_val_batch is not None:
                        if writer is not None:
                            log_validation_figure_from_batch(
                                writer=writer,
                                model=model,
                                pupil=pupil,
                                batch=fixed_val_batch,
                                device=device,
                                global_step=global_step,
                                model_type=model_type,
                                precision=precision,
                                n_subaps=n_subaps,
                                savefigpath=savefigpath,
                            )
                        elif savefigpath is not None:
                            frame_v, phase_v = fixed_val_batch
                            show_batch_training(
                                model=model,
                                inputs=frame_v,
                                labels=phase_v,
                                pupil=pupil,
                                device=device,
                                example_idx=0,
                                global_step=global_step,
                                model_type=model_type,
                                precision=precision,
                                n_subaps=n_subaps,
                                savefigpath=savefigpath,
                            )
                    if writer is not None:
                        writer.flush()
                    if distributed:
                        dist.barrier()

            dt = time.time() - t0
            if main_process:
                pbar.close()
                log_line(f"finished epoch {epoch + 1} in {dt:.1f}s")

            if val_loader is not None:
                if distributed:
                    dist.barrier()
                val_pbar = None
                if main_process:
                    val_pbar = tqdm(
                        desc=f"val {epoch + 1}/{epochs}",
                        disable=no_tqdm,
                        dynamic_ncols=True,
                        mininterval=tqdm_mininterval,
                        leave=True,
                    )

                val_stats = evaluate_validation(
                    model=model,
                    model_type=model_type,
                    pupil=pupil,
                    val_loader=val_loader,
                    device=device,
                    precision=precision,
                    max_batches=val_batches,
                    pbar=val_pbar,
                    main_process=main_process,
                    distributed=distributed,
                )
                if main_process:
                    if val_pbar is not None:
                        val_pbar.close()
                    if val_stats is not None:
                        last_val_loss = float(val_stats["val_loss"])
                        if writer is not None:
                            writer.add_scalar("val/val_loss", last_val_loss, global_step)
                        log_line(
                            f"[val] epoch={epoch + 1} "
                            f"update_step={global_step} "
                            f"val_loss={last_val_loss:.6f}"
                        )
                if distributed:
                    dist.barrier()

            if (epoch + 1) % save_every == 0:
                if main_process:
                    ckpt = os.path.join(outdir, f"epoch-{epoch:04d}.pt")
                    save_checkpoint(
                        ckpt,
                        model=model,
                        muon_optimizer=muon_optimizer,
                        adamw_optimizer=adamw_optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                        epoch=epoch + 1,
                        global_step=global_step,
                    )
                if distributed:
                    dist.barrier()

        return {
            "epochs_completed": max(0, epochs - start_epoch),
            "global_step": global_step,
            "last_train_loss": last_train_loss,
            "last_val_loss": last_val_loss,
            "outdir": outdir,
        }
    finally:
        if writer is not None:
            writer.close()
        cleanup_distributed(distributed)


__all__ = [
    "LOG_SCALARS_EVERY",
    "LOG_FIG_EVERY",
    "LOG_HIST_EVERY",
    "create_summary_writer",
    "forward_dl_model",
    "evaluate_validation",
    "run_training",
]
