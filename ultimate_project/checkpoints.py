# src/ultimate_project/checkpoints.py
import torch
import os
import glob
from ultimate_project.distributed import unwrap_model, optimizer_to_device

def find_latest_checkpoint(outdir):
    pattern = os.path.join(outdir, "epoch-*.pt")
    candidates = sorted(glob.glob(pattern))
    return candidates[-1] if candidates else None


def resolve_resume_path(args):
    if args.resume is not None:
        return args.resume
    if args.auto_resume:
        return find_latest_checkpoint(args.outdir)
    return None

def load_checkpoint(path, model, muon_optimizer=None, adamw_optimizer=None,
                   scheduler=None, scaler=None, device="cpu",
                   loadoptimizer=True, loadscheduler=True, loadscaler=True,
                   resetglobalstep=False, strict=True, mainprocess=True):
    ckpt = torch.load(path, map_location="cpu")
    unwrap_model(model).load_state_dict(ckpt["model"], strict=strict)

    if loadoptimizer:
        if muon_optimizer is not None and ckpt.get("optimizer_muon") is not None:
            muon_optimizer.load_state_dict(ckpt["optimizer_muon"])
            optimizer_to_device(muon_optimizer, device)

        if adamw_optimizer is not None:
            if ckpt.get("optimizer_adamw") is not None:
                adamw_optimizer.load_state_dict(ckpt["optimizer_adamw"])
                optimizer_to_device(adamw_optimizer, device)
            elif ckpt.get("optimizer") is not None:
                # backward compatibility with old AdamW-only checkpoints
                adamw_optimizer.load_state_dict(ckpt["optimizer"])
                optimizer_to_device(adamw_optimizer, device)

    if loadscheduler and scheduler is not None and ckpt.get("scheduler") is not None:
        scheduler.load_state_dict(ckpt["scheduler"])

    if loadscaler and scaler is not None and ckpt.get("scaler") is not None:
        scaler.load_state_dict(ckpt["scaler"])

    if resetglobalstep:
        start_epoch = 0
        global_step = 0
        cumulative_flops = 0.0
    else:
        start_epoch = int(ckpt.get("epoch", 0))
        global_step = int(ckpt.get("globalstep", 0))
        cumulative_flops = float(ckpt.get("cumulativeflops", 0.0))

    return {
        "start_epoch": start_epoch,
        "global_step": global_step,
        "cumulative_flops": cumulative_flops,
    }


def save_checkpoint(path, model, muon_optimizer, adamw_optimizer, scheduler, scaler,
                   epoch, globalstep, cumulativeflops=0.0):
    state = {
        "model": unwrap_model(model).state_dict(),
        "optimizer_muon": muon_optimizer.state_dict() if muon_optimizer is not None else None,
        "optimizer_adamw": adamw_optimizer.state_dict() if adamw_optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": epoch,
        "globalstep": globalstep,
        "cumulativeflops": cumulativeflops,
    }
    torch.save(state, path)
