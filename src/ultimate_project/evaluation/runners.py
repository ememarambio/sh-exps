"""Wavefront evaluation runners for RMSE and Karhunen-Loeve modal residual variance."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from ultimate_project.data.loaders import ShardInput, build_test_loader
from ultimate_project.data.stats import WAVELENGTH_UM, DatasetStats
from ultimate_project.evaluation.metrics import (
    calculate_marechal_strehl,
    calculate_piston_removed_mse,
)
from ultimate_project.models import MODEL_CHOICES, build_model
from ultimate_project.optics.kl_modes import build_kl_modes
from ultimate_project.optics.pupil import SUBARU_DIAMETER_M, load_or_generate_pupil
from ultimate_project.training.checkpoints import load_checkpoint
from ultimate_project.training.distributed import (
    get_cuda_mem_gb,
    make_batched_pupil,
    resolve_device,
)
from ultimate_project.training.precision import autocast_context

EVAL_MODES = ("rmse", "klvariance")


def _validate_model_type(model_type: str) -> None:
    if model_type not in MODEL_CHOICES:
        raise ValueError(
            f"Unsupported model_type {model_type!r}; expected one of {MODEL_CHOICES}."
        )


def _safe_lstsq(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Solve least squares with CPU fallback for backends lacking linalg.lstsq (e.g. MPS)."""
    try:
        return torch.linalg.lstsq(a, b).solution
    except NotImplementedError:
        return torch.linalg.lstsq(a.cpu(), b.cpu()).solution.to(a.device)


def _update_pbar(pbar: Any | None, main_process: bool, device: torch.device) -> None:
    if pbar is None or not main_process:
        return
    mem_gb = get_cuda_mem_gb(device)
    if mem_gb is not None:
        pbar.set_postfix(mem=f"{mem_gb[0]:.2f}/{mem_gb[1]:.2f} GB", refresh=False)
    pbar.update()


def _normalize_spatial_batch(tensor: torch.Tensor) -> torch.Tensor:
    """Normalize ``[B, 1, H, W]`` or ``[B, H, W]`` tensor to ``float32`` ``[B, H, W]``."""
    if tensor.ndim == 4:
        if tensor.shape[1] != 1:
            raise ValueError(
                f"Expected single-channel tensor [B, 1, H, W], got shape {tuple(tensor.shape)}."
            )
        return tensor[:, 0, :, :].to(torch.float32)
    if tensor.ndim == 3:
        return tensor.to(torch.float32)
    raise ValueError(f"Expected 3D or 4D phase tensor, got shape {tuple(tensor.shape)}.")


def _extract_piston_removed_pupil_vectors(
    field: torch.Tensor,
    pupil_mask: torch.Tensor,
) -> torch.Tensor:
    """Subtract per-sample pupil mean and return ``[N_pupil, B]`` float32 matrix."""
    field_bhw = _normalize_spatial_batch(field)
    vals = field_bhw[:, pupil_mask]  # [B, N_pupil]
    vals_centered = vals - vals.mean(dim=-1, keepdim=True)
    return vals_centered.T  # [N_pupil, B]


def _summarize_metrics(
    mse_chunks: list[torch.Tensor],
    rmse_chunks: list[torch.Tensor],
    sr_chunks: list[torch.Tensor],
    output_dir: Path,
    save: bool,
) -> dict[str, Any]:
    """Consolidate per-batch metric tensors into 1D float32 arrays and optionally save."""
    mse = torch.cat(mse_chunks, dim=0).numpy().astype(np.float32, copy=False)
    rmse = torch.cat(rmse_chunks, dim=0).numpy().astype(np.float32, copy=False)
    sr = torch.cat(sr_chunks, dim=0).numpy().astype(np.float32, copy=False)

    if save:
        output_dir.mkdir(parents=True, exist_ok=True)
        np.save(output_dir / "mse.npy", mse)
        np.save(output_dir / "rmse.npy", rmse)
        np.save(output_dir / "sr.npy", sr)

    return {
        "num_samples": int(mse.shape[0]),
        "mse": mse,
        "rmse": rmse,
        "sr": sr,
        "median_mse": float(np.median(mse)),
        "mean_mse": float(np.mean(mse)),
        "median_rmse": float(np.median(rmse)),
        "mean_rmse": float(np.mean(rmse)),
        "median_sr": float(np.median(sr)),
        "mean_sr": float(np.mean(sr)),
        "output_dir": output_dir,
    }


def predict_opd(
    model: nn.Module,
    model_type: str,
    frames: torch.Tensor,
    pupil: torch.Tensor,
) -> torch.Tensor:
    """Run forward inference for ``vit`` or ``unet`` and return ``[B, 1, H, W]`` OPD in um."""
    _validate_model_type(model_type)

    if model_type == "vit":
        pred = model(frames)
    else:
        pred = model(frames, make_batched_pupil(pupil, frames.shape[0]))

    if pred.ndim == 3:
        pred = pred.unsqueeze(1)
    elif pred.ndim != 4 or pred.shape[1] != 1:
        raise ValueError(
            f"Expected model {model_type!r} output of shape [B, 1, H, W], got {tuple(pred.shape)}."
        )
    return pred


@torch.inference_mode()
def evaluate_rmse(
    model: nn.Module,
    model_type: str,
    pupil: torch.Tensor,
    loader: Any,
    output_dir: str | Path,
    device: torch.device | str = "cpu",
    precision: str = "bf16",
    wavelength_um: float = WAVELENGTH_UM,
    pbar: Any | None = None,
    main_process: bool = True,
) -> dict[str, Any]:
    """Evaluate per-sample piston-removed MSE, RMSE, and Marechal Strehl across all loader samples."""
    _validate_model_type(model_type)
    dev = resolve_device(device)
    non_blocking = dev.type == "cuda"

    model.to(dev)
    model.eval()
    pupil_dev = pupil.to(device=dev, dtype=torch.float32)

    mse_chunks: list[torch.Tensor] = []
    rmse_chunks: list[torch.Tensor] = []
    sr_chunks: list[torch.Tensor] = []

    for batch in loader:
        if len(batch) != 2:
            raise ValueError(
                f"Expected 2-tuple (frame, phase) batch from loader, got length {len(batch)}."
            )
        frame = batch[0].to(dev, non_blocking=non_blocking)
        phase = batch[1].to(dev, non_blocking=non_blocking)

        with autocast_context(dev, precision):
            pred = predict_opd(model, model_type, frame, pupil_dev)

        batch_mse = calculate_piston_removed_mse(pred, phase, pupil_dev)
        batch_rmse = torch.sqrt(batch_mse)
        batch_sr = calculate_marechal_strehl(batch_mse, wavelength_um=wavelength_um)

        mse_chunks.append(batch_mse.detach().cpu())
        rmse_chunks.append(batch_rmse.detach().cpu())
        sr_chunks.append(batch_sr.detach().cpu())
        _update_pbar(pbar, main_process, dev)

    if not mse_chunks:
        raise ValueError("Evaluation loader yielded 0 samples.")

    out_path = Path(output_dir)
    return _summarize_metrics(mse_chunks, rmse_chunks, sr_chunks, out_path, save=main_process)


@torch.inference_mode()
def evaluate_klvariance(
    model: nn.Module,
    model_type: str,
    pupil: torch.Tensor,
    loader: Any,
    kl_modes_2d: torch.Tensor,
    output_dir: str | Path,
    device: torch.device | str = "cpu",
    precision: str = "bf16",
    save_gt: bool = False,
    pbar: Any | None = None,
    main_process: bool = True,
) -> dict[str, Any]:
    """Project piston-removed pupil residuals onto KL modes across all loader samples."""
    _validate_model_type(model_type)
    if kl_modes_2d.ndim != 3:
        raise ValueError(
            f"Expected kl_modes_2d of shape [M, H, W], got {tuple(kl_modes_2d.shape)}."
        )

    dev = resolve_device(device)
    non_blocking = dev.type == "cuda"

    model.to(dev)
    model.eval()
    pupil_dev = pupil.to(device=dev, dtype=torch.float32)
    if kl_modes_2d.shape[-2:] != pupil_dev.shape[-2:]:
        raise ValueError(
            f"KL mode spatial shape {tuple(kl_modes_2d.shape[-2:])} does not match "
            f"pupil shape {tuple(pupil_dev.shape[-2:])}."
        )

    pupil_mask = pupil_dev > 0
    if not torch.any(pupil_mask):
        raise ValueError("Pupil mask has zero valid pixels (pupil > 0).")

    # Restrict basis matrix to valid pupil pixels; outside-pupil entries are identically zero.
    a_basis = kl_modes_2d.to(device=dev, dtype=torch.float32)[:, pupil_mask].T  # [N_pupil, M]

    kl_model_chunks: list[torch.Tensor] = []
    kl_gt_chunks: list[torch.Tensor] = []

    for batch in loader:
        if len(batch) != 2:
            raise ValueError(
                f"Expected 2-tuple (frame, phase) batch from loader, got length {len(batch)}."
            )
        frame = batch[0].to(dev, non_blocking=non_blocking)
        phase = batch[1].to(dev, non_blocking=non_blocking)

        with autocast_context(dev, precision):
            pred = predict_opd(model, model_type, frame, pupil_dev)

        res_bhw = _normalize_spatial_batch(pred) - _normalize_spatial_batch(phase)
        res_bhw = torch.where(pupil_mask.unsqueeze(0), res_bhw, torch.zeros_like(res_bhw))
        b_res = _extract_piston_removed_pupil_vectors(res_bhw, pupil_mask)
        coeffs = _safe_lstsq(a_basis, b_res)  # [M, B_step]
        kl_model_chunks.append(coeffs.detach().cpu())

        if save_gt:
            gt_bhw = torch.where(
                pupil_mask.unsqueeze(0),
                _normalize_spatial_batch(phase),
                torch.zeros_like(res_bhw),
            )
            b_gt = _extract_piston_removed_pupil_vectors(gt_bhw, pupil_mask)
            gt_coeffs = _safe_lstsq(a_basis, b_gt)
            kl_gt_chunks.append(gt_coeffs.detach().cpu())

        _update_pbar(pbar, main_process, dev)

    if not kl_model_chunks:
        raise ValueError("Evaluation loader yielded 0 samples.")

    kl_model = torch.cat(kl_model_chunks, dim=1).numpy().astype(np.float32, copy=False)
    out_path = Path(output_dir)
    if main_process:
        out_path.mkdir(parents=True, exist_ok=True)
        np.save(out_path / f"kl_{model_type}.npy", kl_model)

    result: dict[str, Any] = {
        "num_modes": int(kl_model.shape[0]),
        "num_samples": int(kl_model.shape[1]),
        "kl_coeffs": kl_model,
        "kl_variance": np.var(kl_model, axis=1).astype(np.float32, copy=False),
        "output_dir": out_path,
    }

    if save_gt:
        kl_gt = torch.cat(kl_gt_chunks, dim=1).numpy().astype(np.float32, copy=False)
        if main_process:
            np.save(out_path / "kl_gt.npy", kl_gt)
        result["kl_gt"] = kl_gt
        result["kl_gt_variance"] = np.var(kl_gt, axis=1).astype(np.float32, copy=False)

    return result


def run_evaluation(
    eval_mode: str,
    model_type: str,
    test_shards: ShardInput,
    output_dir: str | Path,
    *,
    stats: DatasetStats | None = None,
    stats_path: str | Path | None = None,
    weights_path: str | Path | None = None,
    pupil_path: str | Path | None = None,
    pupil: torch.Tensor | None = None,
    n_subaps: int = 32,
    batch_size: int = 32,
    num_workers: int = 2,
    device: torch.device | str = "auto",
    precision: str = "bf16",
    wavelength_um: float = WAVELENGTH_UM,
    kl_modes: torch.Tensor | None = None,
    kl_cache: str | Path | None = None,
    kl_num_modes: int | None = None,
    r0: float = 0.118,
    L0: float = 20.0,
    low_res_n: int = 64,
    diameter_m: float = SUBARU_DIAMETER_M,
    save_gt: bool = False,
    pbar: Any | None = None,
    main_process: bool = True,
    distributed: bool = False,
    pin_memory: bool | None = None,
    model: nn.Module | None = None,
) -> dict[str, Any]:
    """Orchestrate pupil, KL basis, neural model loading, loader setup, and evaluation."""
    if eval_mode not in EVAL_MODES:
        raise ValueError(f"Unsupported eval_mode {eval_mode!r}; expected one of {EVAL_MODES}.")
    _validate_model_type(model_type)

    dev = resolve_device(device)
    pupil_dev = (
        load_or_generate_pupil(pupil_path=pupil_path, device=dev)
        if pupil is None
        else pupil.to(device=dev, dtype=torch.float32)
    )
    effective_wavelength = stats.wavelength_um if stats is not None else float(wavelength_um)

    if stats is None:
        if stats_path is None:
            raise ValueError(
                f"stats or stats_path must be provided when evaluating {model_type!r}."
            )
        stats = DatasetStats.from_file(stats_path, wavelength_um=effective_wavelength)

    if eval_mode == "klvariance" and kl_modes is None:
        req_modes = kl_num_modes if kl_num_modes is not None else 2500
        kl_modes, _ = build_kl_modes(
            pupil=pupil_dev,
            num_modes=req_modes,
            r0=r0,
            L0=L0,
            wavelength_um=effective_wavelength,
            low_res_n=low_res_n,
            diameter_m=diameter_m,
            device=dev,
            cache_path=kl_cache,
        )

    if model is None:
        if weights_path is None:
            raise ValueError(
                f"weights_path must be provided when evaluating {model_type!r} without a prebuilt model."
            )
        model = build_model(
            model_type,
            n_subaps=n_subaps,
            pupil=pupil_dev,
            device=dev,
        )
        load_checkpoint(
            weights_path,
            model=model,
            device=dev,
            load_optimizer=False,
            load_scheduler=False,
            load_scaler=False,
            strict=True,
        )
        model.to(dev)

    test_loader = build_test_loader(
        test_shards,
        stats=stats,
        batch_size=batch_size,
        num_workers=num_workers,
        distributed=distributed,
        partial=True,
        pin_memory=pin_memory,
    )

    if eval_mode == "rmse":
        return evaluate_rmse(
            model=model,
            model_type=model_type,
            pupil=pupil_dev,
            loader=test_loader,
            output_dir=output_dir,
            device=dev,
            precision=precision,
            wavelength_um=effective_wavelength,
            pbar=pbar,
            main_process=main_process,
        )

    assert kl_modes is not None
    kl_eval = kl_modes[:kl_num_modes] if kl_num_modes is not None else kl_modes
    return evaluate_klvariance(
        model=model,
        model_type=model_type,
        pupil=pupil_dev,
        loader=test_loader,
        kl_modes_2d=kl_eval,
        output_dir=output_dir,
        device=dev,
        precision=precision,
        save_gt=save_gt,
        pbar=pbar,
        main_process=main_process,
    )


__all__ = [
    "EVAL_MODES",
    "predict_opd",
    "evaluate_rmse",
    "evaluate_klvariance",
    "run_evaluation",
]
