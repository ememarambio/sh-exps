# src/ultimate_project/distributed.py
import torch
import os
import random
import numpy as np
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

PETAFLOP_DAYS = 8.64e19  # FLOPs per PFD

def setup_distributed():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1

    if distributed:
        local_rank = int(os.environ["LOCAL_RANK"])
        rank = int(os.environ["RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        device = torch.device("cuda", local_rank)
    else:
        local_rank = 0
        rank = 0
        device = torch.device("cuda", 0 if torch.cuda.is_available() else "cpu")

    return distributed, rank, local_rank, world_size, device

def cleanup_distributed(distributed):
    if distributed and dist.is_initialized():
        dist.destroy_process_group()

def is_main_process(rank):
    return rank == 0

def seed_everything(seed, rank=0):
    seed = seed + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def optimizer_to_device(optimizer, device):
    for state in optimizer.state.values():
        for k, v in state.items():
            if torch.is_tensor(v):
                state[k] = v.to(device, non_blocking=True)

def broadcast_object(obj, distributed, src=0):
    if not distributed:
        return obj
    obj_list = [obj]
    dist.broadcast_object_list(obj_list, src=src)
    return obj_list[0]

def unwrap_model(model):
    return model.module if isinstance(model, DDP) else model

def make_batched_pupil(pupil, batch_size):
    if pupil.dim() == 2:
        return pupil.unsqueeze(0).expand(batch_size, -1, -1)
    if pupil.dim() == 3:
        if pupil.shape[0] == batch_size:
            return pupil
        if pupil.shape[0] == 1:
            return pupil.expand(batch_size, -1, -1)
    raise ValueError(f"Unexpected pupil shape {tuple(pupil.shape)} for batch_size={batch_size}")
