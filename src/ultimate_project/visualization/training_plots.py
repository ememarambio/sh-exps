"""Training figure, histogram, and console logging utilities."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import torch

from ultimate_project.models.unet import DensePhaseUNet


def _cfg_get(cfg: Any, name: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


def _resolve_model_type(
    model: torch.nn.Module,
    model_type: str | None = None,
    cfg: Any = None,
) -> str:
    candidate = model_type if model_type is not None else _cfg_get(cfg, "model", None)
    if candidate is not None:
        kind = str(candidate).lower()
        if kind in ("vit", "unet"):
            return kind
        raise ValueError(f"Unsupported model_type {candidate!r}; expected 'vit' or 'unet'.")

    if _cfg_get(cfg, "unet", False):
        return "unet"
    if _cfg_get(cfg, "densevit", False):
        return "vit"

    from ultimate_project.training.distributed import unwrap_model

    base = unwrap_model(model)
    if isinstance(base, DensePhaseUNet):
        return "unet"
    return "vit"


def log_line(msg: str, pbar: Any = None) -> None:
    """Write a log line through ``tqdm.write`` when a progress bar is active, else ``print``."""
    if pbar is not None:
        pbar.write(msg)
    else:
        print(msg, flush=True)


@torch.no_grad()
def show_batch_training(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    pupil: torch.Tensor,
    device: torch.device | str,
    example_idx: int = 0,
    global_step: int = 0,
    *,
    model_type: str | None = None,
    precision: str | None = None,
    n_subaps: int | None = None,
    savefigpath: str | os.PathLike[str] | None = None,
    args: Any = None,
) -> tuple[Figure, float]:
    """Run single-sample inference and build a 4-panel + colorbar comparison figure."""
    resolved_type = _resolve_model_type(model, model_type=model_type, cfg=args)
    resolved_precision = (
        precision
        if precision is not None
        else str(_cfg_get(args, "precision", "fp32"))
    )
    resolved_savefig = (
        savefigpath if savefigpath is not None else _cfg_get(args, "savefigpath", None)
    )
    resolved_nsubaps = n_subaps
    if resolved_nsubaps is None and args is not None:
        resolved_nsubaps = _cfg_get(args, "n_subaps", _cfg_get(args, "nsubaps", None))

    from ultimate_project.training.distributed import make_batched_pupil, unwrap_model
    from ultimate_project.training.precision import autocast_context

    eval_model = unwrap_model(model)
    was_training = eval_model.training
    eval_model.eval()

    dev = torch.device(device)
    idx = min(max(0, int(example_idx)), inputs.shape[0] - 1)
    inputs_1 = inputs[idx : idx + 1].to(dev, non_blocking=dev.type == "cuda")
    labels_1 = labels[idx : idx + 1].to(dev, non_blocking=dev.type == "cuda")

    pupil_dev = pupil.to(dev)
    pupil_1 = make_batched_pupil(pupil_dev, 1)

    with autocast_context(dev, resolved_precision):
        if resolved_type == "unet":
            preds = eval_model(inputs_1, pupil_1)
        elif resolved_type == "vit":
            preds = eval_model(inputs_1)
        else:
            raise ValueError(f"Unsupported model_type {resolved_type!r}; expected 'vit' or 'unet'.")

    if preds.ndim == 3:
        preds = preds.unsqueeze(1)

    if was_training:
        eval_model.train()

    inp_np = inputs_1[0, 0].detach().float().cpu().numpy()
    gt_t = labels_1[0:1, 0].detach().float().cpu()
    pr_t = preds[0:1, 0].detach().float().cpu()
    pupil_cpu = (pupil_1[0].detach().cpu() > 0)

    gt_np = gt_t[0].numpy()
    pr_np = pr_t[0].numpy()
    mask_np = pupil_cpu.numpy()
    res_np = gt_np - pr_np

    valid_gt = gt_np[mask_np]
    valid_pr = pr_np[mask_np]
    valid_res = res_np[mask_np]

    vmin = float(min(valid_gt.min(), valid_pr.min()))
    vmax = float(max(valid_gt.max(), valid_pr.max()))
    rmax = float(np.max(np.abs(valid_res)))
    if rmax == 0.0:
        rmax = 1e-6

    from ultimate_project.evaluation.metrics import calculate_piston_removed_mse

    mse = calculate_piston_removed_mse(pr_t, gt_t, pupil_cpu)
    rmse = float(torch.sqrt(mse)[0].item())

    fig, axes = plt.subplots(
        1,
        5,
        figsize=(18, 4.5),
        gridspec_kw={"width_ratios": [1, 1, 1, 1, 0.06]},
    )
    ax_in, ax_gt, ax_pr, ax_res, cax = axes

    ax_in.imshow(inp_np, cmap="gray")
    ax_in.set_title("SHWFS frame")

    im_gt = ax_gt.imshow(gt_np, vmin=vmin, vmax=vmax, cmap="viridis")
    ax_gt.set_title("GT OPD")

    ax_pr.imshow(pr_np, vmin=vmin, vmax=vmax, cmap="viridis")
    ax_pr.set_title("Predicted OPD")

    ax_res.imshow(res_np, vmin=-rmax, vmax=rmax, cmap="RdBu_r")
    ax_res.set_title("Residual")
    ax_res.set_xlabel(f"RMSE = {rmse:.4f} microns")

    for ax in (ax_in, ax_gt, ax_pr, ax_res):
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)

    cbar = fig.colorbar(im_gt, cax=cax)
    cbar.set_label("OPD micron")

    if resolved_savefig is not None:
        out_dir = Path(resolved_savefig)
        out_dir.mkdir(parents=True, exist_ok=True)
        prefix = f"{resolved_nsubaps}x{resolved_nsubaps}_" if resolved_nsubaps is not None else ""
        fig.savefig(out_dir / f"{prefix}{resolved_type}_{global_step}.png")

    plt.close(fig)
    return fig, rmse


@torch.no_grad()
def log_validation_figure_from_batch(
    writer: Any,
    model: torch.nn.Module,
    pupil: torch.Tensor,
    batch: tuple[torch.Tensor, torch.Tensor] | None,
    device: torch.device | str,
    global_step: int,
    *,
    model_type: str | None = None,
    precision: str | None = None,
    n_subaps: int | None = None,
    savefigpath: str | os.PathLike[str] | None = None,
    args: Any = None,
) -> None:
    """Render and log a validation comparison figure to TensorBoard when ``writer`` and ``batch`` are present."""
    if writer is None or batch is None:
        return
    frame, phase = batch
    fig, rmse = show_batch_training(
        model=model,
        inputs=frame,
        labels=phase,
        pupil=pupil,
        device=device,
        example_idx=0,
        global_step=global_step,
        model_type=model_type,
        precision=precision,
        n_subaps=n_subaps,
        savefigpath=savefigpath,
        args=args,
    )
    writer.add_figure("val/dense_example", fig, global_step=global_step, close=True)
    writer.add_scalar("val/dense_rmse_subset", rmse, global_step)
    plt.close(fig)


def log_model_histograms(writer: Any, model: torch.nn.Module, global_step: int) -> None:
    """Log parameter and gradient histograms to TensorBoard when ``writer`` is active."""
    if writer is None:
        return
    from ultimate_project.training.distributed import unwrap_model

    model_to_log = unwrap_model(model)
    for name, param in model_to_log.named_parameters():
        writer.add_histogram(f"params/{name}", param.detach().float().cpu(), global_step)
        if param.grad is not None:
            writer.add_histogram(f"grads/{name}", param.grad.detach().float().cpu(), global_step)


__all__ = [
    "log_line",
    "show_batch_training",
    "log_validation_figure_from_batch",
    "log_model_histograms",
]
