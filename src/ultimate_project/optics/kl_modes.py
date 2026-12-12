"""Karhunen-Loeve modal basis synthesis for von Karman turbulence."""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
from typing import Union

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import gamma, kv

from ultimate_project.optics.pupil import (
    DEFAULT_PUPIL_GRID,
    PUPIL_SUPPORT_EPS,
    SUBARU_DIAMETER_M,
    _validate_pupil_tensor,
    generate_subaru_pupil,
)

R0_REFERENCE_WAVELENGTH_UM = 0.500
PathLike = Union[str, Path]


def _pupil_sha256(pupil_cpu: torch.Tensor) -> str:
    """Return a deterministic SHA-256 hex digest of a float32 CPU pupil tensor."""
    arr = np.ascontiguousarray(pupil_cpu.detach().to(device="cpu", dtype=torch.float32).numpy(), dtype="<f4")
    return hashlib.sha256(arr.tobytes()).hexdigest()


@torch.no_grad()
def cov_matrix(
    r: torch.Tensor,
    r0: float = 0.118,
    L0: float = 20.0,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Compute the von Karman phase covariance matrix for pairwise separations ``r``.

    Evaluates ``scipy.special.kv(5/6, ...)`` on CPU and returns the result on the
    target ``device`` preserving floating dtype (defaulting to ``torch.float32``
    for non-floating inputs).
    """
    if r0 <= 0.0:
        raise ValueError(f"r0 must be positive, got {r0}.")
    if L0 <= 0.0:
        raise ValueError(f"L0 must be positive, got {L0}.")

    target_device = r.device if device is None else torch.device(device)
    out_dtype = r.dtype if r.dtype in (torch.float32, torch.float64) else torch.float32

    gamma_11_6 = gamma(11.0 / 6.0)
    gamma_6_5 = gamma(6.0 / 5.0)
    constant = (
        (float(L0) / float(r0)) ** (5.0 / 3.0)
        * (gamma_11_6 / (2.0 ** (5.0 / 6.0) * math.pi ** (8.0 / 3.0)))
        * ((24.0 / 5.0) * gamma_6_5) ** (5.0 / 6.0)
    )
    variance = constant * (2.0 ** (-1.0 / 6.0)) * gamma(5.0 / 6.0)

    r_work = torch.clamp(r.detach().to(device="cpu", dtype=out_dtype), min=1e-12)
    arg_cpu = (2.0 * math.pi / float(L0)) * r_work
    kv_output = kv(5.0 / 6.0, arg_cpu.numpy())
    kv_tensor = torch.from_numpy(np.asarray(kv_output))

    cov_cpu = arg_cpu.pow(5.0 / 6.0) * kv_tensor * constant
    r_cpu = r.detach().to(device="cpu")
    cov_cpu = torch.where(r_cpu < 1e-10, torch.full_like(cov_cpu, variance), cov_cpu)

    return cov_cpu.to(device=target_device, dtype=out_dtype)


def _qr_orthonormalize_zero_mean(
    eigenvectors: torch.Tensor,
    target_device: torch.device,
) -> torch.Tensor:
    """Project out piston and run reduced QR, falling back to CPU if MPS lacks QR."""
    # Pre-center and unit-normalize columns so Householder QR stays well-conditioned.
    centered = eigenvectors - eigenvectors.mean(dim=0, keepdim=True)
    col_norms = centered.norm(dim=0, keepdim=True).clamp_min(1e-12)
    centered = centered / col_norms

    # Prepend the unit constant vector so QR enforces orthogonality to piston in float32.
    n_high = centered.shape[0]
    piston = torch.full(
        (n_high, 1),
        1.0 / math.sqrt(n_high),
        device=centered.device,
        dtype=centered.dtype,
    )
    augmented = torch.cat([piston, centered], dim=1)

    try:
        q_aug, _ = torch.linalg.qr(augmented, mode="reduced")
    except NotImplementedError:
        if target_device.type != "mps":
            raise
        q_aug, _ = torch.linalg.qr(augmented.cpu(), mode="reduced")
        q_aug = q_aug.to(device=target_device)

    return q_aug[:, 1:]


def _load_kl_cache(
    cache_file: Path,
    num_modes: int,
    r0: float,
    L0: float,
    grid_size: int,
    low_res_n: int,
    diameter_m: float,
    pupil_sha256: str,
    target_device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load cached KL modes and eigenvalues after validating physical and geometry metadata."""
    payload = torch.load(cache_file, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "kl_modes" not in payload or "eigenvalues_um2" not in payload:
        raise ValueError(f"Invalid KL cache format in {cache_file}. Delete or regenerate the cache.")

    metadata = payload.get("metadata", {})
    if not isinstance(metadata, dict) or not metadata:
        raise ValueError(
            f"KL cache {cache_file} is missing required metadata. Delete or regenerate the stale cache."
        )

    checks = [
        ("r0", float(r0)),
        ("L0", float(L0)),
        ("r0_wavelength_um", float(R0_REFERENCE_WAVELENGTH_UM)),
        ("diameter_m", float(diameter_m)),
    ]
    for key, expected in checks:
        if key not in metadata:
            raise ValueError(
                f"KL cache {cache_file} metadata missing '{key}'. Delete or regenerate the stale cache."
            )
        actual = float(metadata[key])
        if not math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-9):
            raise ValueError(
                f"KL cache {cache_file} metadata mismatch for '{key}': "
                f"cached={actual}, expected={expected}."
            )

    for int_key, expected_int in (("grid_size", int(grid_size)), ("low_res_n", int(low_res_n))):
        if int_key not in metadata:
            raise ValueError(
                f"KL cache {cache_file} metadata missing '{int_key}'. Delete or regenerate the stale cache."
            )
        actual_int = int(metadata[int_key])
        if actual_int != expected_int:
            raise ValueError(
                f"KL cache {cache_file} metadata mismatch for '{int_key}': "
                f"cached={actual_int}, expected={expected_int}."
            )

    cached_sha = metadata.get("pupil_sha256")
    if not isinstance(cached_sha, str) or not cached_sha:
        raise ValueError(
            f"KL cache {cache_file} metadata missing 'pupil_sha256'. Delete or regenerate the stale cache."
        )
    if cached_sha != pupil_sha256:
        raise ValueError(
            f"KL cache {cache_file} metadata mismatch for 'pupil_sha256': "
            f"cached={cached_sha[:12]}..., expected={pupil_sha256[:12]}.... "
            "Delete or regenerate the cache for the current pupil."
        )

    kl_modes = payload["kl_modes"]
    eigenvalues_um2 = payload["eigenvalues_um2"]
    cached_modes = int(metadata.get("num_modes", kl_modes.shape[0]))
    if cached_modes < num_modes or kl_modes.shape[0] < num_modes or eigenvalues_um2.shape[0] < num_modes:
        raise ValueError(
            f"KL cache {cache_file} has {min(cached_modes, kl_modes.shape[0])} modes, "
            f"but {num_modes} were requested."
        )

    return (
        kl_modes[:num_modes].to(device=target_device, dtype=torch.float32),
        eigenvalues_um2[:num_modes].to(device=target_device, dtype=torch.float32),
    )


@torch.no_grad()
def build_kl_modes(
    pupil: torch.Tensor | None = None,
    num_modes: int = 2500,
    r0: float = 0.118,
    L0: float = 20.0,
    wavelength_um: float = 0.658,
    low_res_n: int = 64,
    diameter_m: float = SUBARU_DIAMETER_M,
    device: str | torch.device = "cpu",
    cache_path: PathLike | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Synthesize piston-free Karhunen-Loeve modes and prior variances in ``um^2``.

    Runs the low-resolution piston-projected covariance eigendecomposition in CPU
    ``float64``, extends to the target pupil grid via Nystrom cross-covariance and
    reduced QR orthonormalization in ``float32`` on ``device``, and scales variances
    to ``um^2`` at ``wavelength_um``.
    """
    if num_modes <= 0:
        raise ValueError(f"num_modes must be positive, got {num_modes}.")
    if low_res_n <= 1:
        raise ValueError(f"low_res_n must be > 1, got {low_res_n}.")
    if wavelength_um <= 0.0:
        raise ValueError(f"wavelength_um must be positive, got {wavelength_um}.")
    if diameter_m <= 0.0:
        raise ValueError(f"diameter_m must be positive, got {diameter_m}.")

    target_device = torch.device(device)

    if pupil is None:
        pupil_cpu = generate_subaru_pupil(npix=DEFAULT_PUPIL_GRID, device="cpu", dtype=torch.float32)
    else:
        pupil_cpu = _validate_pupil_tensor(pupil.detach().to(device="cpu", dtype=torch.float32))

    if pupil_cpu.shape[0] != pupil_cpu.shape[1]:
        raise ValueError(f"Pupil must be square, got shape {tuple(pupil_cpu.shape)}.")
    mask_high_cpu = pupil_cpu > PUPIL_SUPPORT_EPS
    if not mask_high_cpu.any():
        raise ValueError(f"Pupil must have at least one illuminated pixel > {PUPIL_SUPPORT_EPS}.")
    grid_size = int(pupil_cpu.shape[0])
    pupil_sha = _pupil_sha256(pupil_cpu)

    if cache_path is not None:
        cache_file = Path(cache_path)
        if cache_file.exists():
            return _load_kl_cache(
                cache_file=cache_file,
                num_modes=num_modes,
                r0=r0,
                L0=L0,
                grid_size=grid_size,
                low_res_n=low_res_n,
                diameter_m=diameter_m,
                pupil_sha256=pupil_sha,
                target_device=target_device,
            )

    dx = float(diameter_m) / float(grid_size)
    dx_low = float(diameter_m) / float(low_res_n)

    support_high_f32 = mask_high_cpu.to(torch.float32).unsqueeze(0).unsqueeze(0)
    if low_res_n <= grid_size:
        low_frac = F.interpolate(
            support_high_f32,
            size=(low_res_n, low_res_n),
            mode="area",
        ).squeeze(0).squeeze(0)
    else:
        low_frac = F.interpolate(
            support_high_f32,
            size=(low_res_n, low_res_n),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0).squeeze(0)
    mask_low = low_frac >= 0.5
    if not mask_low.any():
        mask_low = low_frac > 0.0
    y_idx_low, x_idx_low = torch.where(mask_low)
    n_low_active = int(y_idx_low.numel())
    if num_modes >= n_low_active:
        raise ValueError(
            f"Requested num_modes={num_modes} must be strictly less than "
            f"active low-res pixels ({n_low_active}) for piston-free KL modes."
        )

    x_phys_low = ((x_idx_low.to(torch.float64) + 0.5) - 0.5 * float(low_res_n)) * dx_low
    y_phys_low = ((y_idx_low.to(torch.float64) + 0.5) - 0.5 * float(low_res_n)) * dx_low
    r_matrix_low = torch.sqrt(
        (x_phys_low.unsqueeze(1) - x_phys_low.unsqueeze(0)) ** 2
        + (y_phys_low.unsqueeze(1) - y_phys_low.unsqueeze(0)) ** 2
    )

    c_low = cov_matrix(r_matrix_low, r0=r0, L0=L0, device="cpu")
    c_low_centered = (
        c_low
        - c_low.mean(dim=0, keepdim=True)
        - c_low.mean(dim=1, keepdim=True)
        + c_low.mean()
    )
    c_low_centered = 0.5 * (c_low_centered + c_low_centered.T)

    eigenvalues_low, eigenvectors_low = torch.linalg.eigh(c_low_centered)
    idx_sort = torch.argsort(eigenvalues_low, descending=True)
    eigenvalues_low = eigenvalues_low[idx_sort][:num_modes]
    eigenvectors_low = eigenvectors_low[:, idx_sort][:, :num_modes]

    # Nystrom extension to the high-resolution pupil grid in float32 on target_device.
    y_idx_high, x_idx_high = torch.where(mask_high_cpu)

    x_phys_high = ((x_idx_high.to(device=target_device, dtype=torch.float32) + 0.5) - 0.5 * float(grid_size)) * dx
    y_phys_high = ((y_idx_high.to(device=target_device, dtype=torch.float32) + 0.5) - 0.5 * float(grid_size)) * dx
    x_phys_low_dev = x_phys_low.to(device=target_device, dtype=torch.float32)
    y_phys_low_dev = y_phys_low.to(device=target_device, dtype=torch.float32)

    r_cross = torch.sqrt(
        (x_phys_high.unsqueeze(1) - x_phys_low_dev.unsqueeze(0)) ** 2
        + (y_phys_high.unsqueeze(1) - y_phys_low_dev.unsqueeze(0)) ** 2
    )
    c_cross = cov_matrix(r_cross, r0=r0, L0=L0, device=target_device)
    c_cross_centered = (
        c_cross
        - c_cross.mean(dim=1, keepdim=True)
        - c_cross.mean(dim=0, keepdim=True)
        + c_cross.mean()
    )

    evals_low_f32 = eigenvalues_low.to(device=target_device, dtype=torch.float32).clamp_min(1e-12)
    evecs_low_f32 = eigenvectors_low.to(device=target_device, dtype=torch.float32)

    if target_device.type == "cuda":
        torch.cuda.empty_cache()
    eigenvectors = torch.matmul(c_cross_centered, evecs_low_f32 / evals_low_f32.unsqueeze(0))
    if target_device.type == "cuda":
        torch.cuda.empty_cache()

    q_modes = _qr_orthonormalize_zero_mean(eigenvectors, target_device=target_device)

    # Atmospheric OPD in non-dispersive air is achromatic: r0 is specified at 0.500 um,
    # so phase-to-OPD conversion cancels wavelength_um^2 identically.
    scale = ((float(grid_size) / float(low_res_n)) ** 2) * (
        (R0_REFERENCE_WAVELENGTH_UM / (2.0 * math.pi)) ** 2
    )
    eigenvalues_um2 = (eigenvalues_low.clamp_min(0.0) * scale).to(
        device=target_device, dtype=torch.float32
    )

    mask_high_dev = mask_high_cpu.to(device=target_device)
    kl_modes_2d = torch.zeros(
        (num_modes, grid_size, grid_size),
        device=target_device,
        dtype=torch.float32,
    )
    kl_modes_2d[:, mask_high_dev] = q_modes.T

    if cache_path is not None:
        cache_file = Path(cache_path)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_file = cache_file.with_name(f".{cache_file.name}.{os.getpid()}.tmp")
        payload = {
            "kl_modes": kl_modes_2d.detach().cpu(),
            "eigenvalues_um2": eigenvalues_um2.detach().cpu(),
            "metadata": {
                "r0": float(r0),
                "L0": float(L0),
                "r0_wavelength_um": float(R0_REFERENCE_WAVELENGTH_UM),
                "wavelength_um": float(wavelength_um),
                "grid_size": int(grid_size),
                "low_res_n": int(low_res_n),
                "diameter_m": float(diameter_m),
                "num_modes": int(num_modes),
                "pupil_sha256": pupil_sha,
            },
        }
        torch.save(payload, tmp_file)
        os.replace(tmp_file, cache_file)

    return kl_modes_2d, eigenvalues_um2
