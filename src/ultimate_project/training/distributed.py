"""Device resolution, DDP setup/teardown, seeding, and tensor distribution helpers."""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


def resolve_device(requested: str | torch.device | None = "auto") -> torch.device:
    """Resolve ``'auto'`` or an explicit device specification to a ``torch.device``.

    ``'auto'`` prefers ``cuda``, then ``mps``, then ``cpu``.
    """
    if isinstance(requested, torch.device):
        dev = requested
    elif requested is None or str(requested).strip().lower() == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    else:
        dev = torch.device(requested)

    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested, but torch.cuda.is_available() is False.")
    if dev.type == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise RuntimeError("MPS device requested, but torch.backends.mps.is_available() is False.")
    return dev


def setup_distributed(
    requested_device: str | torch.device | None = "auto",
) -> tuple[bool, int, int, int, torch.device]:
    """Initialize single-process or DDP execution on CPU, MPS, or CUDA."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1

    if distributed:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        rank = int(os.environ.get("RANK", "0"))
        base_device = resolve_device(requested_device)
        if base_device.type == "cuda":
            torch.cuda.set_device(local_rank)
            dist.init_process_group(backend="nccl")
            device = torch.device("cuda", local_rank)
        else:
            dist.init_process_group(backend="gloo")
            device = base_device
    else:
        local_rank = 0
        rank = 0
        device = resolve_device(requested_device)

    return distributed, rank, local_rank, world_size, device


def cleanup_distributed(distributed: bool) -> None:
    """Destroy the active distributed process group if initialized."""
    if distributed and dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank: int) -> bool:
    """Return ``True`` on rank 0."""
    return rank == 0


def seed_everything(seed: int, rank: int = 0) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically per rank."""
    effective_seed = int(seed) + int(rank)
    random.seed(effective_seed)
    np.random.seed(effective_seed)
    torch.manual_seed(effective_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(effective_seed)


def optimizer_to_device(optimizer: torch.optim.Optimizer, device: torch.device | str) -> None:
    """Move all tensor states in an optimizer to ``device``."""
    target = torch.device(device)
    non_blocking = target.type == "cuda"
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(target, non_blocking=non_blocking)


def broadcast_object(obj: Any, distributed: bool, src: int = 0) -> Any:
    """Broadcast a picklable object from ``src`` across ranks when distributed."""
    if not distributed or not dist.is_available() or not dist.is_initialized():
        return obj
    obj_list = [obj]
    dist.broadcast_object_list(obj_list, src=src)
    return obj_list[0]


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    """Return the underlying module if ``model`` is wrapped in ``DistributedDataParallel``."""
    return model.module if isinstance(model, DDP) else model


def make_batched_pupil(pupil: torch.Tensor, batch_size: int) -> torch.Tensor:
    """Broadcast a ``[H, W]`` or ``[1, H, W]`` pupil mask to ``[batch_size, H, W]``."""
    if pupil.dim() == 2:
        return pupil.unsqueeze(0).expand(batch_size, -1, -1)
    if pupil.dim() == 3:
        if pupil.shape[0] == batch_size:
            return pupil
        if pupil.shape[0] == 1:
            return pupil.expand(batch_size, -1, -1)
    if pupil.dim() == 4 and pupil.shape[1] == 1:
        if pupil.shape[0] == batch_size:
            return pupil.squeeze(1)
        if pupil.shape[0] == 1:
            return pupil.squeeze(1).expand(batch_size, -1, -1)
    raise ValueError(f"Unexpected pupil shape {tuple(pupil.shape)} for batch_size={batch_size}")


def get_cuda_mem_gb(device: torch.device | str) -> tuple[float, float] | None:
    """Return ``(free_gb, total_gb)`` for CUDA devices, or ``None`` on CPU/MPS."""
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return None
    free_bytes, total_bytes = torch.cuda.mem_get_info(dev)
    return free_bytes / 1e9, total_bytes / 1e9


__all__ = [
    "resolve_device",
    "setup_distributed",
    "cleanup_distributed",
    "is_main_process",
    "seed_everything",
    "optimizer_to_device",
    "broadcast_object",
    "unwrap_model",
    "make_batched_pupil",
    "get_cuda_mem_gb",
]
