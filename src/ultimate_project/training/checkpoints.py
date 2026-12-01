"""Legacy-tolerant checkpoint discovery, saving, and loading."""

from __future__ import annotations

import glob
import os
from typing import Any

import torch

from ultimate_project.training.distributed import optimizer_to_device, unwrap_model


def find_latest_checkpoint(outdir: str | os.PathLike[str]) -> str | None:
    """Return the lexicographically latest ``epoch-*.pt`` checkpoint in ``outdir``."""
    pattern = os.path.join(os.fspath(outdir), "epoch-*.pt")
    candidates = sorted(glob.glob(pattern))
    return candidates[-1] if candidates else None


def resolve_resume_path(
    args: Any = None,
    *,
    resume: str | None = None,
    auto_resume: bool = False,
    outdir: str | os.PathLike[str] | None = None,
) -> str | None:
    """Resolve an explicit ``--resume`` path or ``--auto-resume`` latest checkpoint."""
    if args is not None:
        if resume is None:
            resume = getattr(args, "resume", None)
        auto_resume = bool(getattr(args, "auto_resume", auto_resume))
        if outdir is None:
            outdir = getattr(args, "outdir", None)

    if resume is not None:
        return resume
    if auto_resume and outdir is not None:
        return find_latest_checkpoint(outdir)
    return None


def save_checkpoint(
    path: str | os.PathLike[str],
    model: torch.nn.Module,
    muon_optimizer: torch.optim.Optimizer | None = None,
    adamw_optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
    scaler: torch.amp.GradScaler | None = None,
    epoch: int = 0,
    global_step: int = 0,
    **legacy_kwargs: Any,
) -> None:
    """Save model, optimizer, scheduler, scaler, and step counters (omitting FLOPs metadata)."""
    if "globalstep" in legacy_kwargs and global_step == 0:
        global_step = int(legacy_kwargs["globalstep"])

    path_str = os.fspath(path)
    parent = os.path.dirname(os.path.abspath(path_str))
    os.makedirs(parent, exist_ok=True)

    state = {
        "model": unwrap_model(model).state_dict(),
        "optimizer_muon": muon_optimizer.state_dict() if muon_optimizer is not None else None,
        "optimizer_adamw": adamw_optimizer.state_dict() if adamw_optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": int(epoch),
        "global_step": int(global_step),
    }
    torch.save(state, path_str)


def load_checkpoint(
    path: str | os.PathLike[str],
    model: torch.nn.Module,
    muon_optimizer: torch.optim.Optimizer | None = None,
    adamw_optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
    scaler: torch.amp.GradScaler | None = None,
    device: torch.device | str = "cpu",
    load_optimizer: bool = True,
    load_scheduler: bool = True,
    load_scaler: bool = True,
    reset_global_step: bool = False,
    strict: bool = True,
    **legacy_kwargs: Any,
) -> dict[str, int]:
    """Load model/training state while tolerating legacy checkpoint keys.

    Tolerates legacy ``globalstep``, ignored ``cumulativeflops``, and single-optimizer
    ``optimizer`` keys, as well as legacy keyword argument spellings.
    """
    if "loadoptimizer" in legacy_kwargs:
        load_optimizer = bool(legacy_kwargs["loadoptimizer"])
    if "loadscheduler" in legacy_kwargs:
        load_scheduler = bool(legacy_kwargs["loadscheduler"])
    if "loadscaler" in legacy_kwargs:
        load_scaler = bool(legacy_kwargs["loadscaler"])
    if "resetglobalstep" in legacy_kwargs:
        reset_global_step = bool(legacy_kwargs["resetglobalstep"])

    ckpt = torch.load(os.fspath(path), map_location="cpu", weights_only=False)
    unwrap_model(model).load_state_dict(ckpt["model"], strict=strict)

    if load_optimizer:
        if muon_optimizer is not None and ckpt.get("optimizer_muon") is not None:
            muon_optimizer.load_state_dict(ckpt["optimizer_muon"])
            optimizer_to_device(muon_optimizer, device)

        if adamw_optimizer is not None:
            if ckpt.get("optimizer_adamw") is not None:
                adamw_optimizer.load_state_dict(ckpt["optimizer_adamw"])
                optimizer_to_device(adamw_optimizer, device)
            elif ckpt.get("optimizer") is not None:
                adamw_optimizer.load_state_dict(ckpt["optimizer"])
                optimizer_to_device(adamw_optimizer, device)

    if load_scheduler and scheduler is not None and ckpt.get("scheduler") is not None:
        scheduler.load_state_dict(ckpt["scheduler"])

    if load_scaler and scaler is not None and ckpt.get("scaler") is not None:
        scaler.load_state_dict(ckpt["scaler"])

    if reset_global_step:
        start_epoch = 0
        global_step = 0
    else:
        start_epoch = int(ckpt.get("epoch", 0))
        raw_step = ckpt.get("global_step", ckpt.get("globalstep", 0))
        global_step = int(raw_step)

    return {
        "start_epoch": start_epoch,
        "global_step": global_step,
    }


__all__ = [
    "find_latest_checkpoint",
    "resolve_resume_path",
    "save_checkpoint",
    "load_checkpoint",
]
