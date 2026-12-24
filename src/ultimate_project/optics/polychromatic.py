"""Polychromatic filter throughput integration and IEEE FP32 Separable Matrix DTFT optics."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
import math
import threading
from typing import Any, Iterator, Sequence
import weakref

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch.utils.checkpoint

from ultimate_project.optics.ircs_filters import (
    IRCS_20MAS_PIXEL_SCALE_MAS,
    IRCS_52MAS_PIXEL_SCALE_MAS,
    ircs_h_filter,
    ircs_j_filter,
    ircs_kp_filter,
)
from ultimate_project.optics.pupil import PUPIL_SUPPORT_EPS, SUBARU_DIAMETER_M

_RAD_TO_MAS: float = 180.0 * 3600.0 * 1000.0 / math.pi
_REFERENCE_SPECTRUM_CHOICES: tuple[str, ...] = ("raw", "photon_flat_flam", "ab_flat_fnu")
_IEEE_FP32_MATMUL_LOCK = threading.RLock()
_TILT_WEIGHTS_CACHE_LOCK = threading.Lock()
_TILT_WEIGHTS_CACHE_MAX = 32
_TILT_WEIGHTS_CACHE: OrderedDict[
    tuple[Any, ...],
    tuple[
        weakref.ReferenceType[torch.Tensor],
        int,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ],
] = OrderedDict()


def _contains_bool(value: Any) -> bool:
    """Return True if value is or contains a Python/NumPy/PyTorch boolean."""
    if isinstance(value, (bool, np.bool_)):
        return True
    if torch.is_tensor(value):
        return value.dtype == torch.bool
    if isinstance(value, np.ndarray):
        return value.dtype == np.bool_
    if isinstance(value, (list, tuple)):
        return any(_contains_bool(item) for item in value)
    return False


def _validate_positive_float(value: Any, name: str) -> float:
    if _contains_bool(value):
        raise ValueError(f"{name} must be a finite positive float, got boolean {value!r}")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite positive float, got {value!r}") from exc
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return out


def _validate_finite_float(value: Any, name: str) -> float:
    if _contains_bool(value):
        raise ValueError(f"{name} must be a finite real float, got boolean {value!r}")
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a finite real float, got {value!r}")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite real float, got {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _validate_bool(value: Any, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a boolean, got {value!r}")
    return bool(value)


def _validate_optional_bool(value: Any, name: str, *, default: bool) -> bool:
    if value is None:
        return bool(default)
    return _validate_bool(value, name)


def _validate_rel_trim_tol(value: Any) -> float:
    tol = _validate_finite_float(value, "rel_trim_tol")
    if tol < 0.0 or tol >= 1.0:
        raise ValueError(f"rel_trim_tol must satisfy 0.0 <= rel_trim_tol < 1.0, got {value!r}")
    return tol


def _validate_reference_spectrum(value: Any) -> str:
    if not isinstance(value, str) or value not in _REFERENCE_SPECTRUM_CHOICES:
        raise ValueError(
            f"reference_spectrum must be one of {_REFERENCE_SPECTRUM_CHOICES}, got {value!r}"
        )
    return value


def _validate_zenith_angle_deg(value: Any) -> float:
    z = _validate_finite_float(value, "zenith_angle_deg")
    if z < 0.0 or z >= 85.0:
        raise ValueError(f"zenith_angle_deg must satisfy 0.0 <= zenith_angle_deg < 85.0, got {value!r}")
    return z


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    out = int(value)
    if out < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return out


def _validate_pupil(pupil: torch.Tensor) -> None:
    if pupil.ndim != 2 or not pupil.isfinite().all() or (pupil < 0).any() or not (pupil > PUPIL_SUPPORT_EPS).any():
        raise ValueError("Supply a finite nonnegative 2D amplitude calibration with illuminated pixels")


@contextmanager
def _optical_autocast_disabled(device: torch.device) -> Iterator[None]:
    """Disable AMP autocast on the given device type for full-precision optical math."""
    device_type = device.type if device.type in ("cpu", "cuda", "mps") else "cpu"
    with torch.amp.autocast(device_type, enabled=False):
        yield


@contextmanager
def _ieee_fp32_matmul_context() -> Iterator[None]:
    """Force full 24-bit IEEE FP32 matmuls safely across PyTorch legacy and 2.13+/2.15 APIs."""
    has_global_api = hasattr(torch, "get_float32_matmul_precision") and hasattr(
        torch, "set_float32_matmul_precision"
    )
    has_cuda_matmul = hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul")
    with _IEEE_FP32_MATMUL_LOCK:
        if has_global_api:
            try:
                prev_prec = torch.get_float32_matmul_precision()
            except RuntimeError:
                prev_prec = None
            if prev_prec is not None:
                changed = prev_prec != "highest"
                if changed:
                    torch.set_float32_matmul_precision("highest")
                try:
                    yield
                finally:
                    if changed:
                        torch.set_float32_matmul_precision(prev_prec)
                return
            if has_cuda_matmul and hasattr(torch.backends.cuda.matmul, "fp32_precision"):
                prev_fp32 = torch.backends.cuda.matmul.fp32_precision
                changed = prev_fp32 != "ieee"
                if changed:
                    torch.backends.cuda.matmul.fp32_precision = "ieee"
                try:
                    yield
                finally:
                    if changed:
                        torch.backends.cuda.matmul.fp32_precision = prev_fp32
                return
        if not has_cuda_matmul:
            yield
            return
        if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
            prev_fp32 = torch.backends.cuda.matmul.fp32_precision
            changed = prev_fp32 != "ieee"
            if changed:
                torch.backends.cuda.matmul.fp32_precision = "ieee"
            try:
                yield
            finally:
                if changed:
                    torch.backends.cuda.matmul.fp32_precision = prev_fp32
            return
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            yield
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def _reduce_broadcast_grad(grad: torch.Tensor, target_shape: torch.Size) -> torch.Tensor:
    """Sum gradient along broadcasted leading and size-1 dimensions to match ``target_shape``."""
    if grad.shape == target_shape:
        return grad
    ndim_diff = grad.ndim - len(target_shape)
    if ndim_diff > 0:
        grad = grad.sum(dim=tuple(range(ndim_diff)))
    reduce_dims = tuple(
        idx for idx, (g_sz, t_sz) in enumerate(zip(grad.shape, target_shape)) if t_sz == 1 and g_sz != 1
    )
    if reduce_dims:
        grad = grad.sum(dim=reduce_dims, keepdim=True)
    return grad


class _IEEEFP32MatmulFn(torch.autograd.Function):
    """Autograd matmul executing both forward and backward GEMMs in 24-bit IEEE FP32."""

    @staticmethod
    def forward(ctx: Any, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(a, b)
        with _optical_autocast_disabled(a.device), _ieee_fp32_matmul_context():
            return torch.matmul(a, b)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        a, b = ctx.saved_tensors
        grad_a: torch.Tensor | None = None
        grad_b: torch.Tensor | None = None
        with _optical_autocast_disabled(a.device), _ieee_fp32_matmul_context():
            g_out = grad_output.to(dtype=a.dtype)
            if ctx.needs_input_grad[0]:
                ga = torch.matmul(g_out, b.transpose(-2, -1))
                grad_a = _reduce_broadcast_grad(ga, a.shape)
            if ctx.needs_input_grad[1]:
                gb = torch.matmul(a.transpose(-2, -1), g_out)
                grad_b = _reduce_broadcast_grad(gb, b.shape)
        return grad_a, grad_b


def _safe_to(
    tensor: torch.Tensor,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """MPS-safe split ``.to(dtype=...)`` / ``.to(device=...)`` cast."""
    out = tensor
    if dtype is not None and device is not None:
        if device.type == "mps":
            if out.dtype != dtype:
                out = out.to(dtype=dtype)
            if out.device != device:
                out = out.to(device=device)
            return out
        if out.device != device:
            out = out.to(device=device)
        if out.dtype != dtype:
            out = out.to(dtype=dtype)
        return out
    if dtype is not None and out.dtype != dtype:
        out = out.to(dtype=dtype)
    if device is not None and out.device != device:
        out = out.to(device=device)
    return out


def _pairwise_matmul_raw(a: torch.Tensor, b: torch.Tensor, block_k: int) -> torch.Tensor:
    """Vectorized K-blocked power-of-two pairwise matmul cutting FP32 sequential-K rounding error."""
    k_len = int(a.shape[-1])
    if block_k <= 0 or k_len <= block_k:
        return torch.matmul(a, b)
    raw_blocks = (k_len + block_k - 1) // block_k
    num_blocks = 1 << (raw_blocks - 1).bit_length()
    blk = (k_len + num_blocks - 1) // num_blocks
    pad = num_blocks * blk - k_len
    if pad:
        a = F.pad(a, (0, pad))
        b = F.pad(b, (0, 0, 0, pad))
    a_blk = a.unflatten(-1, (num_blocks, blk)).movedim(-2, -3)
    b_blk = b.unflatten(-2, (num_blocks, blk))
    prod = torch.matmul(a_blk, b_blk)
    while prod.shape[-3] > 1:
        half = prod.shape[-3] // 2
        prod = prod[..., :half, :, :] + prod[..., half:, :, :]
    return prod.squeeze(-3)


class _PairwiseIEEEFP32MatmulFn(torch.autograd.Function):
    """Autograd K-blocked pairwise IEEE FP32 matmul saving only ``(a, b)``."""

    @staticmethod
    def forward(ctx: Any, a: torch.Tensor, b: torch.Tensor, block_k: int) -> torch.Tensor:
        ctx.save_for_backward(a, b)
        ctx.block_k = int(block_k)
        with _optical_autocast_disabled(a.device), _ieee_fp32_matmul_context():
            return _pairwise_matmul_raw(a, b, ctx.block_k)

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        a, b = ctx.saved_tensors
        grad_a: torch.Tensor | None = None
        grad_b: torch.Tensor | None = None
        with _optical_autocast_disabled(a.device), _ieee_fp32_matmul_context():
            g_out = grad_output.to(dtype=a.dtype)
            if ctx.needs_input_grad[0]:
                ga = torch.matmul(g_out, b.transpose(-2, -1))
                grad_a = _reduce_broadcast_grad(ga, a.shape)
            if ctx.needs_input_grad[1]:
                gb = torch.matmul(a.transpose(-2, -1), g_out)
                grad_b = _reduce_broadcast_grad(gb, b.shape)
        return grad_a, grad_b, None


def _dtft_pairwise_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """DTFT GEMM with vectorized pairwise K-blocking for large FP32 lag dimensions."""
    if a.dtype == torch.float32 and a.ndim >= 2 and b.ndim >= 2 and int(a.shape[-1]) > 64:
        return _PairwiseIEEEFP32MatmulFn.apply(a, b, 32)
    return _ieee_fp32_matmul(a, b)


def _ieee_fp32_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Matrix multiplication with forward and backward IEEE FP32 GEMM enforcement."""
    if a.ndim < 2 or b.ndim < 2:
        a_2d = a.unsqueeze(0) if a.ndim == 1 else a
        b_2d = b.unsqueeze(-1) if b.ndim == 1 else b
        out = _IEEEFP32MatmulFn.apply(a_2d, b_2d)
        if a.ndim == 1:
            out = out.squeeze(-2)
        if b.ndim == 1:
            out = out.squeeze(-1)
        return out
    return _IEEEFP32MatmulFn.apply(a, b)


def maunakea_ciddor_refractivity(
    wavelength_nm: float | torch.Tensor,
    *,
    pressure_hpa: float = 615.0,
    temperature_k: float = 275.15,
) -> float | torch.Tensor:
    """Compute Maunakea dry-air refractivity ``n(lambda) - 1`` via Peck & Reeder / Ciddor dispersion.

    Uses standard dry-air dispersion
    ``n_std(lambda_um) - 1 = 1e-8 * (5792105 / (238.0185 - sigma^2) + 167917 / (57.362 - sigma^2))``
    with ``sigma = 1000.0 / wavelength_nm`` (``um^-1``), scaled by
    ``(pressure_hpa / 1013.25) * (288.15 / temperature_k)``.
    """
    p_hpa = _validate_positive_float(pressure_hpa, "pressure_hpa")
    t_k = _validate_positive_float(temperature_k, "temperature_k")
    pt_scale = (p_hpa / 1013.25) * (288.15 / t_k)

    if torch.is_tensor(wavelength_nm):
        if _contains_bool(wavelength_nm):
            raise ValueError("wavelength_nm must contain finite positive numbers, not booleans")
        orig_device = wavelength_nm.device
        compute_device = torch.device("cpu") if orig_device.type == "mps" else orig_device
        wl = _safe_to(wavelength_nm, device=compute_device, dtype=torch.float64)
        if not torch.isfinite(wl).all() or (wl <= 0.0).any():
            raise ValueError("wavelength_nm must be finite and strictly positive")
        sigma_sq = (1000.0 / wl).square()
        if (sigma_sq >= 57.362).any():
            raise ValueError("wavelength_nm is below the Ciddor dry-air dispersion validity limit")
        n_minus_1 = (
            1e-8
            * (5792105.0 / (238.0185 - sigma_sq) + 167917.0 / (57.362 - sigma_sq))
            * pt_scale
        )
        out_dtype = torch.float32 if orig_device.type == "mps" else torch.float64
        return _safe_to(n_minus_1, device=orig_device, dtype=out_dtype)

    lam = _validate_positive_float(wavelength_nm, "wavelength_nm")
    sigma_sq = (1000.0 / lam) ** 2
    if sigma_sq >= 57.362:
        raise ValueError(f"wavelength_nm={lam} is below the Ciddor dry-air dispersion validity limit")
    n_std_m1 = 1e-8 * (5792105.0 / (238.0185 - sigma_sq) + 167917.0 / (57.362 - sigma_sq))
    return float(n_std_m1 * pt_scale)


def analytical_pixel_scale_mas(
    wavelength_nm: float,
    *,
    pupil_diameter_px: int = 256,
    fft_size: int = 512,
    diameter_m: float = SUBARU_DIAMETER_M,
) -> float:
    """Compute native focal-plane pixel scale in mas/px from ``(D_pupil_px / N_fft) * (lambda / D)``."""
    lam_nm = _validate_positive_float(wavelength_nm, "wavelength_nm")
    diam_m = _validate_positive_float(diameter_m, "diameter_m")
    pup_px = _validate_positive_int(pupil_diameter_px, "pupil_diameter_px")
    n_fft = _validate_positive_int(fft_size, "fft_size")
    rad_per_px = (float(pup_px) / float(n_fft)) * (lam_nm * 1e-9 / diam_m)
    return float(rad_per_px * _RAD_TO_MAS)


def _trapezoidal_widths(wavelengths_nm: torch.Tensor) -> torch.Tensor:
    """Compute positive trapezoidal integration widths ``d_lambda_m`` for strictly increasing 1D wavelengths."""
    m = wavelengths_nm.shape[0]
    if m == 1:
        return torch.ones((1,), dtype=wavelengths_nm.dtype, device=wavelengths_nm.device)
    widths = torch.empty_like(wavelengths_nm)
    widths[0] = 0.5 * (wavelengths_nm[1] - wavelengths_nm[0])
    widths[-1] = 0.5 * (wavelengths_nm[-1] - wavelengths_nm[-2])
    if m > 2:
        widths[1:-1] = 0.5 * (wavelengths_nm[2:] - wavelengths_nm[:-2])
    return widths


def _reference_spectrum_scale(wavelengths_nm: torch.Tensor, reference_spectrum: str) -> torch.Tensor:
    """Return 1D throughput scaling factor for ``reference_spectrum``."""
    if reference_spectrum == "raw":
        return torch.ones_like(wavelengths_nm)
    if reference_spectrum == "photon_flat_flam":
        return wavelengths_nm / 1250.0
    if reference_spectrum == "ab_flat_fnu":
        return 1250.0 / wavelengths_nm
    raise ValueError(
        f"reference_spectrum must be one of {_REFERENCE_SPECTRUM_CHOICES}, got {reference_spectrum!r}"
    )


def _resample_flux_preserving_matrix(
    wavelengths_nm: torch.Tensor,
    throughput: torch.Tensor,
    num_slices: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build exact 1D flux-preserving piecewise-linear resampling outputs and ``[K, M]`` integration matrix."""
    wl = _safe_to(wavelengths_nm.detach(), device=torch.device("cpu"), dtype=torch.float64)
    tr = _safe_to(throughput.detach(), device=torch.device("cpu"), dtype=torch.float64)
    if wl.ndim != 1 or tr.ndim != 1 or wl.shape[0] != tr.shape[0]:
        raise ValueError(
            f"Expected 1D wavelengths_nm and throughput of equal length, got {tuple(wl.shape)} and {tuple(tr.shape)}"
        )
    m_len = int(wl.shape[0])

    if num_slices == 1:
        widths = _trapezoidal_widths(wl)
        raw = tr * widths
        total = raw.sum()
        if float(total.item()) <= 0.0:
            raise ValueError("Filter throughput must have strictly positive integrated weight")
        norm_w = raw / total
        lam_eff = (norm_w * wl).sum().reshape(1)
        span = wl[-1] - wl[0]
        if float(span.item()) > 0.0:
            bin_mat = widths.unsqueeze(0)  # [1, M]
            bin_widths = span.reshape(1)
            avg_tr = (total / span).reshape(1)
        else:
            bin_mat = torch.full((1, m_len), 1.0 / float(m_len), dtype=torch.float64)
            bin_widths = torch.ones((1,), dtype=torch.float64)
            avg_tr = tr.mean().reshape(1)
        out_weights = torch.ones((1,), dtype=torch.float64)
        return lam_eff, avg_tr, out_weights, bin_mat, bin_widths

    edges = torch.linspace(wl[0].item(), wl[-1].item(), num_slices + 1, dtype=torch.float64)
    new_wl = torch.empty((num_slices,), dtype=torch.float64)
    bin_flux = torch.empty((num_slices,), dtype=torch.float64)
    bin_avg_tr = torch.empty((num_slices,), dtype=torch.float64)
    bin_widths = edges[1:] - edges[:-1]
    bin_mat = torch.zeros((num_slices, m_len), dtype=torch.float64)

    for k in range(num_slices):
        lo = edges[k]
        hi = edges[k + 1]
        interior = wl[(wl > lo) & (wl < hi)]
        knots = torch.cat([lo.reshape(1), interior, hi.reshape(1)])
        dx = knots[1:] - knots[:-1]  # [P-1]

        idx = (torch.searchsorted(wl, knots, right=True) - 1).clamp(0, m_len - 2)
        x0_w = wl[idx]
        x1_w = wl[idx + 1]
        alpha = ((knots - x0_w) / (x1_w - x0_w)).clamp(0.0, 1.0)
        y = tr[idx] + (tr[idx + 1] - tr[idx]) * alpha

        trap_w = torch.empty_like(knots)
        trap_w[0] = 0.5 * dx[0]
        trap_w[-1] = 0.5 * dx[-1]
        if knots.shape[0] > 2:
            trap_w[1:-1] = 0.5 * (dx[:-1] + dx[1:])
        bin_mat[k].scatter_add_(0, idx, trap_w * (1.0 - alpha))
        bin_mat[k].scatter_add_(0, idx + 1, trap_w * alpha)

        flux_k = (0.5 * (y[:-1] + y[1:]) * dx).sum()
        bin_flux[k] = flux_k
        bin_avg_tr[k] = flux_k / (hi - lo)

        x0 = knots[:-1]
        x1 = knots[1:]
        m0 = flux_k
        m1 = ((dx / 6.0) * (y[:-1] * (2.0 * x0 + x1) + y[1:] * (x0 + 2.0 * x1))).sum()
        if float(m0.item()) > 0.0:
            new_wl[k] = m1 / m0
        else:
            new_wl[k] = 0.5 * (lo + hi)

    total_flux = bin_flux.sum()
    if float(total_flux.item()) <= 0.0:
        raise ValueError("Filter throughput must have strictly positive integrated weight")
    weights = bin_flux / total_flux
    return new_wl, bin_avg_tr, weights, bin_mat, bin_widths


def _resample_flux_preserving(
    wavelengths_nm: torch.Tensor,
    throughput: torch.Tensor,
    num_slices: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Flux-preserving piecewise-linear resampling of 1D ``(wavelengths_nm [M], throughput [M])`` to ``K`` slices.

    Computes exact analytical integrals of the piecewise-linear curve ``T(lambda)`` over ``K`` uniform
    bins spanning ``[lambda_0, lambda_{M-1}]``, placing each slice at the flux centroid inside its bin.
    Preserves the composite trapezoidal integral identically and produces strictly increasing wavelengths.
    """
    new_wl, bin_avg_tr, weights, _, _ = _resample_flux_preserving_matrix(wavelengths_nm, throughput, num_slices)
    return new_wl, bin_avg_tr, weights


class SpectralFilter:
    """User-supplied 1D polychromatic filter throughput curve ``(wavelengths_nm [N], throughput [N])``.

    Trims leading and trailing out-of-band blocking tails below ``rel_trim_tol * max(throughput)``
    while keeping interior slices (including absorption notches) intact, optionally applies a 1D
    photon-counting ``reference_spectrum`` weight, computes normalized trapezoidal integration weights
    (with optional flux-preserving resampling to ``max_wavelengths``), defaults ``pixel_integration`` to
    ``(pixel_scale_mas is not None)``, and optionally computes scalar Maunakea Ciddor DAR shifts.
    """

    def __init__(
        self,
        wavelengths_nm: Any,
        throughput: Any,
        *,
        pixel_scale_mas: float | None = None,
        max_wavelengths: int | None = None,
        diameter_m: float = SUBARU_DIAMETER_M,
        pixel_integration: bool | None = None,
        rel_trim_tol: float = 1e-3,
        reference_spectrum: str = "raw",
        zenith_angle_deg: float = 0.0,
        parallactic_angle_deg: float = 0.0,
        name: str | None = None,
    ) -> None:
        if _contains_bool(wavelengths_nm):
            raise ValueError("wavelengths_nm must contain finite positive numeric values, not booleans")
        if _contains_bool(throughput):
            raise ValueError("throughput must contain finite nonnegative numeric values, not booleans")

        diam_m = _validate_positive_float(diameter_m, "diameter_m")
        px_scale = None if pixel_scale_mas is None else _validate_positive_float(pixel_scale_mas, "pixel_scale_mas")
        max_wl = None if max_wavelengths is None else _validate_positive_int(max_wavelengths, "max_wavelengths")
        px_integ = _validate_optional_bool(pixel_integration, "pixel_integration", default=(px_scale is not None))
        trim_tol = _validate_rel_trim_tol(rel_trim_tol)
        ref_spec = _validate_reference_spectrum(reference_spectrum)
        zenith_deg = _validate_zenith_angle_deg(zenith_angle_deg)
        pa_deg = _validate_finite_float(parallactic_angle_deg, "parallactic_angle_deg")

        wl_raw = wavelengths_nm if torch.is_tensor(wavelengths_nm) else torch.as_tensor(wavelengths_nm)
        tr_raw = throughput if torch.is_tensor(throughput) else torch.as_tensor(throughput)

        if wl_raw.ndim != 1 or wl_raw.shape[0] < 1:
            raise ValueError(f"wavelengths_nm must be a non-empty 1D array [N], got shape {tuple(wl_raw.shape)}")
        if tr_raw.ndim != 1:
            raise ValueError(
                f"throughput must be a 1D array [N], got shape {tuple(tr_raw.shape)}"
            )
        if tr_raw.shape[0] != wl_raw.shape[0]:
            raise ValueError(
                f"throughput length ({tr_raw.shape[0]}) must match wavelengths_nm ({wl_raw.shape[0]})"
            )

        target_device = tr_raw.device if torch.is_tensor(throughput) else wl_raw.device
        wants_f64 = wl_raw.dtype == torch.float64 or tr_raw.dtype == torch.float64
        target_dtype = torch.float64 if (wants_f64 and target_device.type != "mps") else torch.float32

        wl_cpu = _safe_to(wl_raw.detach(), device=torch.device("cpu"), dtype=torch.float64)
        tr_cpu = _safe_to(tr_raw.detach(), device=torch.device("cpu"), dtype=torch.float64)

        if not torch.isfinite(wl_cpu).all() or (wl_cpu <= 0.0).any():
            raise ValueError("wavelengths_nm must be finite and strictly positive")
        if wl_cpu.shape[0] > 1 and not (wl_cpu[1:] > wl_cpu[:-1]).all():
            raise ValueError("wavelengths_nm must be strictly increasing without duplicates")
        if not torch.isfinite(tr_cpu).all() or (tr_cpu < 0.0).any():
            raise ValueError("throughput must be finite and nonnegative")

        t_max = float(tr_cpu.max().item())
        if t_max <= 0.0:
            raise ValueError("throughput must have strictly positive integrated weight")

        above = (tr_cpu > 0.0) if trim_tol == 0.0 else (tr_cpu >= trim_tol * t_max)
        nz = torch.nonzero(above, as_tuple=False).flatten()
        if nz.numel() == 0:
            raise ValueError("throughput must have strictly positive integrated weight")
        i0 = int(nz[0].item())
        i1 = int(nz[-1].item())

        wl_active_cpu = wl_cpu[i0 : i1 + 1]
        tr_active_raw_cpu = tr_cpu[i0 : i1 + 1]
        spec_scale_cpu = _reference_spectrum_scale(wl_active_cpu, ref_spec)
        tr_active_cpu = tr_active_raw_cpu * spec_scale_cpu
        m_active = int(wl_active_cpu.shape[0])

        wants_grad = torch.is_tensor(throughput) and throughput.requires_grad

        if max_wl is not None and max_wl < m_active:
            pre_widths = _trapezoidal_widths(wl_active_cpu)
            pre_total = float((tr_active_cpu * pre_widths).sum().item())
            if pre_total <= 0.0:
                raise ValueError("Filter throughput must have strictly positive integrated weight")
            wl_out_cpu, tr_out_cpu, weights_cpu, bin_mat_cpu, bin_widths_cpu = _resample_flux_preserving_matrix(
                wl_active_cpu,
                tr_active_cpu,
                max_wl,
            )
            wl_tensor = _safe_to(wl_out_cpu, device=target_device, dtype=target_dtype)
            lambda_eff = (
                float(wl_out_cpu[0].item())
                if wl_out_cpu.shape[0] == 1
                else float((weights_cpu * wl_out_cpu).sum().item())
            )
            if wants_grad:
                tr_slice_dev = throughput.to(dtype=target_dtype)[i0 : i1 + 1]
                spec_scale_dev = _safe_to(spec_scale_cpu, device=target_device, dtype=target_dtype)
                tr_eff_dev = tr_slice_dev * spec_scale_dev
                bin_mat_dev = _safe_to(bin_mat_cpu, device=target_device, dtype=target_dtype)
                bin_widths_dev = _safe_to(bin_widths_cpu, device=target_device, dtype=target_dtype)
                bin_flux_dev = bin_mat_dev @ tr_eff_dev
                tr_tensor = bin_flux_dev / bin_widths_dev
                weights_tensor = bin_flux_dev / bin_flux_dev.sum()
            else:
                tr_tensor = _safe_to(tr_out_cpu, device=target_device, dtype=target_dtype)
                weights_tensor = _safe_to(weights_cpu, device=target_device, dtype=target_dtype)
        else:
            widths_cpu = _trapezoidal_widths(wl_active_cpu)
            raw_cpu = tr_active_cpu * widths_cpu
            total_cpu = float(raw_cpu.sum().item())
            if total_cpu <= 0.0:
                raise ValueError("Filter throughput must have strictly positive integrated weight")
            weights_cpu = raw_cpu / total_cpu
            lambda_eff = (
                float(wl_active_cpu[0].item())
                if m_active == 1
                else float((weights_cpu * wl_active_cpu).sum().item())
            )
            wl_tensor = _safe_to(wl_active_cpu, device=target_device, dtype=target_dtype)
            if wants_grad:
                tr_slice_dev = throughput.to(dtype=target_dtype)[i0 : i1 + 1]
                spec_scale_dev = _safe_to(spec_scale_cpu, device=target_device, dtype=target_dtype)
                tr_tensor = tr_slice_dev * spec_scale_dev
                widths_dev = _safe_to(widths_cpu, device=target_device, dtype=target_dtype)
                raw_dev = tr_tensor * widths_dev
                weights_tensor = raw_dev / raw_dev.sum()
            else:
                tr_tensor = _safe_to(tr_active_cpu, device=target_device, dtype=target_dtype)
                weights_tensor = _safe_to(weights_cpu, device=target_device, dtype=target_dtype)

        self._wavelengths_nm = wl_tensor
        self._throughput = tr_tensor
        self._weights = weights_tensor
        self._wavelengths_nm_f64 = _safe_to(wl_tensor.detach(), device=torch.device("cpu"), dtype=torch.float64)
        self._effective_wavelength_nm = lambda_eff
        self._pixel_scale_mas = px_scale
        self._diameter_m = diam_m
        self._pixel_integration = px_integ
        self._rel_trim_tol = trim_tol
        self._reference_spectrum = ref_spec
        self._zenith_angle_deg = zenith_deg
        self._parallactic_angle_deg = pa_deg
        self._name = name

    @classmethod
    def _from_processed(
        cls,
        *,
        wavelengths_nm: torch.Tensor,
        throughput: torch.Tensor,
        weights: torch.Tensor,
        wavelengths_nm_f64: torch.Tensor,
        effective_wavelength_nm: float,
        pixel_scale_mas: float | None,
        diameter_m: float,
        pixel_integration: bool = False,
        rel_trim_tol: float = 1e-3,
        reference_spectrum: str = "raw",
        zenith_angle_deg: float = 0.0,
        parallactic_angle_deg: float = 0.0,
        name: str | None,
    ) -> SpectralFilter:
        obj = cls.__new__(cls)
        obj._wavelengths_nm = wavelengths_nm
        obj._throughput = throughput
        obj._weights = weights
        obj._wavelengths_nm_f64 = wavelengths_nm_f64
        obj._effective_wavelength_nm = effective_wavelength_nm
        obj._pixel_scale_mas = pixel_scale_mas
        obj._diameter_m = diameter_m
        obj._pixel_integration = _validate_bool(pixel_integration, "pixel_integration")
        obj._rel_trim_tol = rel_trim_tol
        obj._reference_spectrum = reference_spectrum
        obj._zenith_angle_deg = zenith_angle_deg
        obj._parallactic_angle_deg = parallactic_angle_deg
        obj._name = name
        return obj

    @classmethod
    def monochromatic(
        cls,
        wavelength_nm: float | torch.Tensor,
        *,
        pixel_scale_mas: float | None = None,
        diameter_m: float = SUBARU_DIAMETER_M,
        pixel_integration: bool | None = None,
        reference_spectrum: str = "raw",
        zenith_angle_deg: float = 0.0,
        parallactic_angle_deg: float = 0.0,
        name: str | None = None,
    ) -> SpectralFilter:
        """Construct a 1-slice monochromatic filter at ``wavelength_nm``."""
        if torch.is_tensor(wavelength_nm):
            if _contains_bool(wavelength_nm) or wavelength_nm.numel() != 1:
                raise ValueError("monochromatic wavelength_nm must be a single finite positive scalar")
            lam = _validate_positive_float(wavelength_nm.detach().cpu().item(), "wavelength_nm")
            dtype = torch.float64 if (wavelength_nm.dtype == torch.float64 and wavelength_nm.device.type != "mps") else torch.float32
            wl = torch.tensor([lam], device=wavelength_nm.device, dtype=dtype)
            tr = torch.ones((1,), device=wavelength_nm.device, dtype=dtype)
        else:
            lam = _validate_positive_float(wavelength_nm, "wavelength_nm")
            wl = torch.tensor([lam], dtype=torch.float32)
            tr = torch.ones((1,), dtype=torch.float32)
        return cls(
            wl,
            tr,
            pixel_scale_mas=pixel_scale_mas,
            diameter_m=diameter_m,
            pixel_integration=pixel_integration,
            reference_spectrum=reference_spectrum,
            zenith_angle_deg=zenith_angle_deg,
            parallactic_angle_deg=parallactic_angle_deg,
            name=name,
        )

    @classmethod
    def from_throughput(
        cls,
        wavelengths_nm: Any,
        throughput: Any,
        *,
        pixel_scale_mas: float | None = None,
        max_wavelengths: int | None = None,
        diameter_m: float = SUBARU_DIAMETER_M,
        pixel_integration: bool | None = None,
        rel_trim_tol: float = 1e-3,
        reference_spectrum: str = "raw",
        zenith_angle_deg: float = 0.0,
        parallactic_angle_deg: float = 0.0,
        name: str | None = None,
    ) -> SpectralFilter:
        """Construct a 1D ``SpectralFilter`` from ``(wavelengths_nm, throughput)`` arrays."""
        return cls(
            wavelengths_nm,
            throughput,
            pixel_scale_mas=pixel_scale_mas,
            max_wavelengths=max_wavelengths,
            diameter_m=diameter_m,
            pixel_integration=pixel_integration,
            rel_trim_tol=rel_trim_tol,
            reference_spectrum=reference_spectrum,
            zenith_angle_deg=zenith_angle_deg,
            parallactic_angle_deg=parallactic_angle_deg,
            name=name,
        )

    @classmethod
    def top_hat(
        cls,
        min_nm: float,
        max_nm: float,
        num_wavelengths: int = 11,
        *,
        pixel_scale_mas: float | None = None,
        diameter_m: float = SUBARU_DIAMETER_M,
        pixel_integration: bool | None = None,
        reference_spectrum: str = "raw",
        zenith_angle_deg: float = 0.0,
        parallactic_angle_deg: float = 0.0,
        name: str | None = None,
    ) -> SpectralFilter:
        """Construct a uniform top-hat broadband filter spanning ``[min_nm, max_nm]``."""
        lo = _validate_positive_float(min_nm, "min_nm")
        hi = _validate_positive_float(max_nm, "max_nm")
        n_wl = _validate_positive_int(num_wavelengths, "num_wavelengths")
        if n_wl == 1:
            if lo > hi:
                raise ValueError(f"min_nm ({lo}) must be <= max_nm ({hi})")
            return cls.monochromatic(
                0.5 * (lo + hi),
                pixel_scale_mas=pixel_scale_mas,
                diameter_m=diameter_m,
                pixel_integration=pixel_integration,
                reference_spectrum=reference_spectrum,
                zenith_angle_deg=zenith_angle_deg,
                parallactic_angle_deg=parallactic_angle_deg,
                name=name,
            )
        if lo >= hi:
            raise ValueError(f"min_nm ({lo}) must be strictly less than max_nm ({hi})")
        wl = torch.linspace(lo, hi, n_wl, dtype=torch.float32)
        tr = torch.ones((n_wl,), dtype=torch.float32)
        return cls(
            wl,
            tr,
            pixel_scale_mas=pixel_scale_mas,
            diameter_m=diameter_m,
            pixel_integration=pixel_integration,
            reference_spectrum=reference_spectrum,
            zenith_angle_deg=zenith_angle_deg,
            parallactic_angle_deg=parallactic_angle_deg,
            name=name,
        )

    @property
    def wavelengths_nm(self) -> torch.Tensor:
        return self._wavelengths_nm

    @property
    def throughput(self) -> torch.Tensor:
        return self._throughput

    @property
    def weights(self) -> torch.Tensor:
        return self._weights

    @property
    def pixel_scale_mas(self) -> float | None:
        return self._pixel_scale_mas

    @property
    def diameter_m(self) -> float:
        return self._diameter_m

    @property
    def pixel_integration(self) -> bool:
        return self._pixel_integration

    @property
    def rel_trim_tol(self) -> float:
        return self._rel_trim_tol

    @property
    def reference_spectrum(self) -> str:
        return self._reference_spectrum

    @property
    def zenith_angle_deg(self) -> float:
        return self._zenith_angle_deg

    @property
    def parallactic_angle_deg(self) -> float:
        return self._parallactic_angle_deg

    @property
    def name(self) -> str | None:
        return self._name

    @property
    def num_wavelengths(self) -> int:
        return int(self._wavelengths_nm.shape[0])

    @property
    def effective_wavelength_nm(self) -> float:
        return self._effective_wavelength_nm

    def resolve_pixel_scale_mas(
        self,
        *,
        pupil_diameter_px: int = 256,
        fft_size: int = 512,
    ) -> float:
        """Resolve detector pixel scale in mas/px (explicit or ``(D_px/N_fft) * lambda_eff / D``)."""
        if self._pixel_scale_mas is not None:
            return self._pixel_scale_mas
        return analytical_pixel_scale_mas(
            self._effective_wavelength_nm,
            pupil_diameter_px=pupil_diameter_px,
            fft_size=fft_size,
            diameter_m=self._diameter_m,
        )

    def _zoom_factors_for_wavelengths(
        self,
        wavelengths_f64: torch.Tensor,
        *,
        pupil_diameter_px: int = 256,
        fft_size: int = 512,
    ) -> torch.Tensor:
        """Compute CPU ``float64`` zoom factors ``gamma(lambda)`` for arbitrary 1D ``wavelengths_f64``."""
        pup_px = _validate_positive_int(pupil_diameter_px, "pupil_diameter_px")
        n_fft = _validate_positive_int(fft_size, "fft_size")
        if self.num_wavelengths == 1 and self._pixel_scale_mas is None and int(wavelengths_f64.shape[0]) == 1:
            return torch.ones((1,), dtype=torch.float64)
        resolved_mas = self.resolve_pixel_scale_mas(pupil_diameter_px=pup_px, fft_size=n_fft)
        scale_coeff = (float(pup_px) / float(n_fft)) * (1e-9 / self._diameter_m) * _RAD_TO_MAS
        native_mas = wavelengths_f64 * scale_coeff
        return resolved_mas / native_mas

    def _dar_shifts_for_wavelengths(
        self,
        wavelengths_f64: torch.Tensor,
        *,
        pupil_diameter_px: int = 256,
        fft_size: int = 512,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute CPU ``float64`` Ciddor DAR shifts ``(dar_y_px, dar_x_px)`` relative to ``effective_wavelength_nm``."""
        pup_px = _validate_positive_int(pupil_diameter_px, "pupil_diameter_px")
        n_fft = _validate_positive_int(fft_size, "fft_size")
        if self._zenith_angle_deg == 0.0:
            zeros = torch.zeros_like(wavelengths_f64, dtype=torch.float64)
            return zeros, zeros.clone()
        n_wl = maunakea_ciddor_refractivity(wavelengths_f64)
        assert torch.is_tensor(n_wl)
        n_eff = maunakea_ciddor_refractivity(self._effective_wavelength_nm)
        assert isinstance(n_eff, float)
        tan_z = math.tan(math.radians(self._zenith_angle_deg))
        delta_mas = (n_wl - n_eff) * (tan_z * _RAD_TO_MAS)
        px_mas = self.resolve_pixel_scale_mas(pupil_diameter_px=pup_px, fft_size=n_fft)
        delta_px = delta_mas / px_mas
        pa_rad = math.radians(self._parallactic_angle_deg)
        return delta_px * math.cos(pa_rad), delta_px * math.sin(pa_rad)

    def zoom_factors(
        self,
        *,
        pupil_diameter_px: int = 256,
        fft_size: int = 512,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Compute dimensionless per-wavelength zoom ``gamma_m = resolved_mas / native_mas(lambda_m)``."""
        out_device = self._wavelengths_nm.device if device is None else torch.device(device)
        out_dtype = self._wavelengths_nm.dtype if dtype is None else dtype
        if out_device.type == "mps" and out_dtype == torch.float64:
            out_dtype = torch.float32

        gamma = self._zoom_factors_for_wavelengths(
            self._wavelengths_nm_f64,
            pupil_diameter_px=pupil_diameter_px,
            fft_size=fft_size,
        )
        return _safe_to(gamma, device=out_device, dtype=out_dtype)

    def dar_shifts_px(
        self,
        pupil_diameter_px: int = 256,
        fft_size: int = 512,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype = torch.float64,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute per-wavelength Maunakea Ciddor DAR pixel shifts ``(dar_y_px [M], dar_x_px [M])`` relative to ``lambda_eff``."""
        out_device = self._wavelengths_nm.device if device is None else torch.device(device)
        out_dtype = torch.float32 if (out_device.type == "mps" and dtype == torch.float64) else dtype

        dar_y, dar_x = self._dar_shifts_for_wavelengths(
            self._wavelengths_nm_f64,
            pupil_diameter_px=pupil_diameter_px,
            fft_size=fft_size,
        )
        return (
            _safe_to(dar_y, device=out_device, dtype=out_dtype),
            _safe_to(dar_x, device=out_device, dtype=out_dtype),
        )

    def to(
        self,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> SpectralFilter:
        """Return a view/copy with tensors moved to ``device`` and/or ``dtype``."""
        target_device = self._wavelengths_nm.device if device is None else torch.device(device)
        target_dtype = self._wavelengths_nm.dtype if dtype is None else dtype
        if target_device.type == "mps" and target_dtype == torch.float64:
            target_dtype = torch.float32
        return SpectralFilter._from_processed(
            wavelengths_nm=_safe_to(self._wavelengths_nm, device=target_device, dtype=target_dtype),
            throughput=_safe_to(self._throughput, device=target_device, dtype=target_dtype),
            weights=_safe_to(self._weights, device=target_device, dtype=target_dtype),
            wavelengths_nm_f64=self._wavelengths_nm_f64,
            effective_wavelength_nm=self._effective_wavelength_nm,
            pixel_scale_mas=self._pixel_scale_mas,
            diameter_m=self._diameter_m,
            pixel_integration=self._pixel_integration,
            rel_trim_tol=self._rel_trim_tol,
            reference_spectrum=self._reference_spectrum,
            zenith_angle_deg=self._zenith_angle_deg,
            parallactic_angle_deg=self._parallactic_angle_deg,
            name=self._name,
        )

    def __repr__(self) -> str:
        return (
            f"SpectralFilter(name={self._name!r}, num_wavelengths={self.num_wavelengths}, "
            f"effective_wavelength_nm={self._effective_wavelength_nm:.2f}, "
            f"pixel_scale_mas={self._pixel_scale_mas!r}, pixel_integration={self._pixel_integration!r}, "
            f"reference_spectrum={self._reference_spectrum!r}, zenith_angle_deg={self._zenith_angle_deg!r})"
        )


def canonical_j_filter(
    num_wavelengths: int = 11,
    *,
    pixel_scale_mas: float | None = None,
    diameter_m: float = SUBARU_DIAMETER_M,
    pixel_integration: bool | None = None,
    reference_spectrum: str = "raw",
    zenith_angle_deg: float = 0.0,
    parallactic_angle_deg: float = 0.0,
) -> SpectralFilter:
    """Canonical broadband J-band top-hat filter (1170..1330 nm)."""
    return SpectralFilter.top_hat(
        1170.0,
        1330.0,
        num_wavelengths=num_wavelengths,
        pixel_scale_mas=pixel_scale_mas,
        diameter_m=diameter_m,
        pixel_integration=pixel_integration,
        reference_spectrum=reference_spectrum,
        zenith_angle_deg=zenith_angle_deg,
        parallactic_angle_deg=parallactic_angle_deg,
        name="J",
    )


def canonical_h_filter(
    num_wavelengths: int = 11,
    *,
    pixel_scale_mas: float | None = None,
    diameter_m: float = SUBARU_DIAMETER_M,
    pixel_integration: bool | None = None,
    reference_spectrum: str = "raw",
    zenith_angle_deg: float = 0.0,
    parallactic_angle_deg: float = 0.0,
) -> SpectralFilter:
    """Canonical broadband H-band top-hat filter (1490..1780 nm)."""
    return SpectralFilter.top_hat(
        1490.0,
        1780.0,
        num_wavelengths=num_wavelengths,
        pixel_scale_mas=pixel_scale_mas,
        diameter_m=diameter_m,
        pixel_integration=pixel_integration,
        reference_spectrum=reference_spectrum,
        zenith_angle_deg=zenith_angle_deg,
        parallactic_angle_deg=parallactic_angle_deg,
        name="H",
    )


def canonical_ks_filter(
    num_wavelengths: int = 11,
    *,
    pixel_scale_mas: float | None = None,
    diameter_m: float = SUBARU_DIAMETER_M,
    pixel_integration: bool | None = None,
    reference_spectrum: str = "raw",
    zenith_angle_deg: float = 0.0,
    parallactic_angle_deg: float = 0.0,
) -> SpectralFilter:
    """Canonical broadband Ks-band top-hat filter (1990..2310 nm)."""
    return SpectralFilter.top_hat(
        1990.0,
        2310.0,
        num_wavelengths=num_wavelengths,
        pixel_scale_mas=pixel_scale_mas,
        diameter_m=diameter_m,
        pixel_integration=pixel_integration,
        reference_spectrum=reference_spectrum,
        zenith_angle_deg=zenith_angle_deg,
        parallactic_angle_deg=parallactic_angle_deg,
        name="Ks",
    )


def _coherent_chunk_power_sum(
    chunk_phase: torch.Tensor,
    pupil_fp: torch.Tensor,
    scale: float | torch.Tensor,
    n_pad: int,
    real_dtype: torch.dtype,
) -> torch.Tensor:
    """Compute per-chunk summed focal power ``sum_t |FFT2(pupil * exp(i * scale * phase))|^2``."""
    with _optical_autocast_disabled(chunk_phase.device):
        angle = chunk_phase.to(real_dtype) * scale
        field = pupil_fp * torch.complex(angle.cos(), angle.sin())
        focal_x = torch.fft.fft(field, n=n_pad, dim=-1)
        focal = torch.fft.fft(focal_x, n=n_pad, dim=-2)
        power = focal.real.square() + focal.imag.square()
        return power.sum(dim=-3)


def coherent_pupil_lag_otf(
    phase_ref: torch.Tensor,
    pupil: torch.Tensor,
    wavelength_nm: float | torch.Tensor,
    *,
    ref_nm: float = 1250.0,
    n_fft: int | None = None,
    frame_chunk: int = 4,
    validate_pupil: bool = True,
    _keep_c128: bool = False,
) -> torch.Tensor:
    """Compute time-averaged coherent pupil-lag OTF ``R_coh[..., 2*H_p - 1, 2*W_p - 1]``.

    Parameters
    ----------
    phase_ref:
        Reference-wavelength phase tensor ``[..., T, H_p, W_p]`` in radians at ``ref_nm``.
    pupil:
        2D calibrated pupil amplitude map ``[H_p, W_p]``.
    wavelength_nm:
        Positive scalar wavelength (returns ``[..., 2*H_p - 1, 2*W_p - 1]``) or 1D tensor ``[M]``
        (returns ``[..., M, 2*H_p - 1, 2*W_p - 1]``).
    ref_nm:
        Reference wavelength of ``phase_ref`` in nanometers (default ``1250.0``).
    n_fft:
        FFT padding size (must satisfy ``n_fft >= max(2*H_p - 1, 2*W_p - 1)``). Defaults to
        ``max(2*H_p, 2*W_p)``.
    frame_chunk:
        Number of frames processed per chunk to bound peak FFT memory.
    validate_pupil:
        Whether to run value-level pupil checks (finite, nonnegative, illuminated).
    """
    if validate_pupil:
        _validate_pupil(pupil)
    elif pupil.ndim != 2:
        raise ValueError("Supply a 2D pupil amplitude calibration")

    if phase_ref.ndim < 3 or phase_ref.shape[-2:] != pupil.shape or phase_ref.shape[-3] < 1:
        raise ValueError(
            f"Expected phase_ref shaped [..., T >= 1, {pupil.shape[0]}, {pupil.shape[1]}], "
            f"got {tuple(phase_ref.shape)}"
        )
    ref_val = _validate_positive_float(ref_nm, "ref_nm")
    chunk_size = _validate_positive_int(frame_chunk, "frame_chunk")

    h_p, w_p = int(pupil.shape[0]), int(pupil.shape[1])
    min_fft = max(2 * h_p - 1, 2 * w_p - 1)
    n_pad = max(2 * h_p, 2 * w_p) if n_fft is None else _validate_positive_int(n_fft, "n_fft")
    if n_pad < min_fft:
        raise ValueError(
            f"n_fft={n_pad} must be >= max(2*H_p - 1, 2*W_p - 1)={min_fft} for linear autocorrelation"
        )

    is_multi_wl = False
    if torch.is_tensor(wavelength_nm):
        if _contains_bool(wavelength_nm):
            raise ValueError("wavelength_nm must be finite positive numbers, not booleans")
        if wavelength_nm.ndim == 0:
            wl_list = [_validate_positive_float(wavelength_nm.detach().cpu().item(), "wavelength_nm")]
        elif wavelength_nm.ndim == 1 and wavelength_nm.shape[0] >= 1:
            is_multi_wl = True
            wl_cpu = _safe_to(wavelength_nm.detach(), device=torch.device("cpu"), dtype=torch.float64)
            if not torch.isfinite(wl_cpu).all() or (wl_cpu <= 0.0).any():
                raise ValueError("wavelength_nm must be finite and positive")
            wl_list = [float(v) for v in wl_cpu.tolist()]
        else:
            raise ValueError(
                f"wavelength_nm must be a positive scalar or non-empty 1D tensor, got shape {tuple(wavelength_nm.shape)}"
            )
    else:
        wl_list = [_validate_positive_float(wavelength_nm, "wavelength_nm")]

    t_frames = int(phase_ref.shape[-3])
    batch_shape = phase_ref.shape[:-3]
    c_y = n_pad // 2
    c_x = n_pad // 2
    row_slice = slice(c_y - (h_p - 1), c_y + h_p)
    col_slice = slice(c_x - (w_p - 1), c_x + w_p)

    with _optical_autocast_disabled(phase_ref.device):
        real_dtype = (
            torch.float64
            if (phase_ref.dtype == torch.float64 and phase_ref.device.type != "mps")
            else torch.float32
        )
        pupil_fp = _safe_to(pupil, device=phase_ref.device, dtype=real_dtype)
        pupil_energy = pupil_fp.square().sum()
        norm_denom = float(t_frames) * pupil_energy
        use_ckpt = torch.is_grad_enabled() and (phase_ref.requires_grad or pupil_fp.requires_grad)

        otfs: list[torch.Tensor] = []
        for lam in wl_list:
            scale = ref_val / lam
            power_sum = phase_ref.new_zeros((*batch_shape, n_pad, n_pad), dtype=real_dtype)
            for chunk in phase_ref.split(chunk_size, dim=-3):
                if use_ckpt:
                    chunk_power = torch.utils.checkpoint.checkpoint(
                        _coherent_chunk_power_sum,
                        chunk,
                        pupil_fp,
                        scale,
                        n_pad,
                        real_dtype,
                        use_reentrant=False,
                    )
                else:
                    chunk_power = _coherent_chunk_power_sum(chunk, pupil_fp, scale, n_pad, real_dtype)
                power_sum = power_sum + chunk_power
            power_mean = power_sum / norm_denom
            if real_dtype == torch.float32:
                if phase_ref.device.type != "mps":
                    r_full = torch.fft.fftshift(
                        torch.fft.ifft2(power_mean.to(dtype=torch.float64)), dim=(-2, -1)
                    )
                    r_crop = r_full[..., row_slice, col_slice]
                    otfs.append(r_crop if _keep_c128 else r_crop.to(dtype=torch.complex64))
                elif not power_mean.requires_grad:
                    r_full = torch.fft.fftshift(
                        torch.fft.ifft2(power_mean.to(device="cpu").to(dtype=torch.float64)), dim=(-2, -1)
                    )
                    r_crop = r_full[..., row_slice, col_slice]
                    otfs.append(
                        r_crop
                        if _keep_c128
                        else r_crop.to(dtype=torch.complex64).to(device=phase_ref.device)
                    )
                else:
                    r_full = torch.fft.fftshift(torch.fft.ifft2(power_mean), dim=(-2, -1))
                    otfs.append(r_full[..., row_slice, col_slice])
            else:
                r_full = torch.fft.fftshift(torch.fft.ifft2(power_mean), dim=(-2, -1))
                otfs.append(r_full[..., row_slice, col_slice])

    if is_multi_wl:
        return torch.stack(otfs, dim=-3)
    return otfs[0]


def _get_cached_tilt_fit_weights(
    pupil: torch.Tensor,
    target_device: torch.device,
    real_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return cached ``(w_y, w_x, y_1d, x_1d, mask_dev)`` least-squares tilt weights for ``pupil``."""
    cache_key = (id(pupil), tuple(pupil.shape), pupil.device, pupil.dtype, target_device, real_dtype)
    pupil_ver = pupil._version
    with _TILT_WEIGHTS_CACHE_LOCK:
        entry = _TILT_WEIGHTS_CACHE.get(cache_key)
        if entry is not None:
            ref, cached_ver, w_y, w_x, y_1d, x_1d, mask_dev = entry
            if ref() is pupil and cached_ver == pupil_ver:
                _TILT_WEIGHTS_CACHE.move_to_end(cache_key)
                return w_y, w_x, y_1d, x_1d, mask_dev

    h_p, w_p = int(pupil.shape[0]), int(pupil.shape[1])
    with torch.no_grad():
        mask_cpu = pupil.detach().to(device="cpu") > PUPIL_SUPPORT_EPS
        y_1d_cpu = torch.arange(h_p, dtype=torch.float64) - 0.5 * float(h_p)
        x_1d_cpu = torch.arange(w_p, dtype=torch.float64) - 0.5 * float(w_p)
        yy_cpu = y_1d_cpu[:, None].expand(h_p, w_p)
        xx_cpu = x_1d_cpu[None, :].expand(h_p, w_p)

        y_m = yy_cpu[mask_cpu]
        x_m = xx_cpu[mask_cpu]
        y0 = y_m - y_m.mean()
        x0 = x_m - x_m.mean()

        g_yy = float((y0 * y0).sum().item())
        g_yx = float((y0 * x0).sum().item())
        g_xx = float((x0 * x0).sum().item())
        gram = torch.tensor([[g_yy, g_yx], [g_yx, g_xx]], dtype=torch.float64)
        gram_inv = torch.linalg.pinv(gram, rcond=1e-12)

        w_y_cpu = torch.zeros((h_p, w_p), dtype=torch.float64)
        w_x_cpu = torch.zeros((h_p, w_p), dtype=torch.float64)
        w_y_cpu[mask_cpu] = gram_inv[0, 0] * y0 + gram_inv[0, 1] * x0
        w_x_cpu[mask_cpu] = gram_inv[1, 0] * y0 + gram_inv[1, 1] * x0

        w_y = _safe_to(w_y_cpu, device=target_device, dtype=real_dtype)
        w_x = _safe_to(w_x_cpu, device=target_device, dtype=real_dtype)
        y_1d = _safe_to(y_1d_cpu, device=target_device, dtype=real_dtype)
        x_1d = _safe_to(x_1d_cpu, device=target_device, dtype=real_dtype)
        mask_dev = mask_cpu.to(device=target_device)

    with _TILT_WEIGHTS_CACHE_LOCK:
        _TILT_WEIGHTS_CACHE[cache_key] = (weakref.ref(pupil), pupil_ver, w_y, w_x, y_1d, x_1d, mask_dev)
        _TILT_WEIGHTS_CACHE.move_to_end(cache_key)
        while len(_TILT_WEIGHTS_CACHE) > _TILT_WEIGHTS_CACHE_MAX:
            _TILT_WEIGHTS_CACHE.popitem(last=False)

    return w_y, w_x, y_1d, x_1d, mask_dev


def _pairwise_sum_last_dim(x: torch.Tensor) -> torch.Tensor:
    """Batch-invariant pairwise summation along the last dimension."""
    cur = x
    while cur.shape[-1] > 1:
        n = int(cur.shape[-1])
        half = n // 2
        acc = cur[..., :half] + cur[..., half : 2 * half]
        if n % 2 == 1:
            acc = torch.cat((acc, cur[..., -1:]), dim=-1)
        cur = acc
    return cur.squeeze(-1)


def fit_exposure_mean_tilt(
    phase_ref: torch.Tensor,
    pupil: torch.Tensor,
    *,
    validate_pupil: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit and remove the exposure-mean linear tip-tilt plane over illuminated pixels ``pupil > 1e-6``.

    Fits ``g_bar_y * y + g_bar_x * x`` (in ``rad/px`` at ``ref_nm`` on centered pixel coordinates
    ``y = arange(H_p) - H_p / 2``, ``x = arange(W_p) - W_p / 2``) via exact demeaned 2x2
    least-squares projection of the exposure-mean phase across frames ``T``, returning
    ``(g_bar_y, g_bar_x, tilde_phi)`` where ``tilde_phi`` is masked to ``0`` outside ``pupil > 1e-6``.
    """
    if validate_pupil:
        _validate_pupil(pupil)
    elif pupil.ndim != 2:
        raise ValueError("Supply a 2D pupil amplitude calibration")

    if phase_ref.ndim < 3 or phase_ref.shape[-2:] != pupil.shape or phase_ref.shape[-3] < 1:
        raise ValueError(
            f"Expected phase_ref shaped [..., T >= 1, {pupil.shape[0]}, {pupil.shape[1]}], "
            f"got {tuple(phase_ref.shape)}"
        )

    with _optical_autocast_disabled(phase_ref.device):
        real_dtype = (
            torch.float64
            if (phase_ref.dtype == torch.float64 and phase_ref.device.type != "mps")
            else torch.float32
        )
        w_y, w_x, y_1d, x_1d, mask_dev = _get_cached_tilt_fit_weights(pupil, phase_ref.device, real_dtype)

        phase_fp = phase_ref.to(dtype=real_dtype)
        phi_mean = phase_fp.mean(dim=-3)
        weighted_xy = torch.stack(
            ((phi_mean * w_y).flatten(-2), (phi_mean * w_x).flatten(-2)),
            dim=-2,
        )
        g_bar_xy = _pairwise_sum_last_dim(weighted_xy)
        g_bar_y = g_bar_xy[..., 0]
        g_bar_x = g_bar_xy[..., 1]

        plane = g_bar_y[..., None, None, None] * y_1d[:, None] + g_bar_x[..., None, None, None] * x_1d[None, :]
        tilde_phi = torch.where(mask_dev, phase_fp - plane, torch.zeros_like(phase_fp))
        return g_bar_y, g_bar_x, tilde_phi


def _chebyshev_nodes_and_interp_matrix(
    s_query_f64: torch.Tensor,
    num_nodes: int,
    *,
    s_bounds: tuple[float, float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute first-kind Chebyshev nodes on ``[s_min, s_max]`` and exact ``[M, P]`` barycentric weights."""
    if s_bounds is None:
        s_min = float(s_query_f64.min().item())
        s_max = float(s_query_f64.max().item())
    else:
        s_min, s_max = float(s_bounds[0]), float(s_bounds[1])
    s_mid = 0.5 * (s_min + s_max)
    s_half = 0.5 * (s_max - s_min)

    p_idx = torch.arange(num_nodes, dtype=torch.float64)
    theta = math.pi * (2.0 * p_idx + 1.0) / (2.0 * float(num_nodes))
    u_nodes = -torch.cos(theta)  # strictly increasing in (-1, 1)
    w_bary = ((-1.0) ** (float(num_nodes - 1) - p_idx)) * torch.sin(theta)
    s_nodes = s_mid + s_half * u_nodes

    u_query = (s_query_f64 - s_mid) / s_half
    diff = u_query[:, None] - u_nodes[None, :]  # [M, P]
    near = diff.abs() <= 1e-14
    any_near = near.any(dim=1)
    safe_diff = torch.where(near, torch.ones_like(diff), diff)
    terms = w_bary[None, :] / safe_diff
    interp = terms / terms.sum(dim=1, keepdim=True)
    if bool(any_near.any().item()):
        near_f = near.to(dtype=torch.float64)
        interp = torch.where(any_near[:, None], near_f / near_f.sum(dim=1, keepdim=True), interp)
    return s_nodes, interp


def chebyshev_psf_quadrature(
    spectral_filter: SpectralFilter,
    *,
    pupil_diameter_px: int,
    ref_fft_size: int,
    stamp: int | tuple[int, int],
    max_shift_px: float = 0.0,
    ref_nm: float = 1250.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Select adaptive ``Q`` second-kind Chebyshev PSF nodes and fold ``M`` filter weights ``w_cheb = w_M @ B``.

    Chooses ``Q = min(M, max(32, ceil(16 + 3.2 * r_max_lam_d * delta_s)))`` where
    ``r_max_lam_d = (gamma_max * pupil_diameter_px / ref_fft_size) * (0.5 * max(S_y, S_x) + max_shift_px)``
    and ``delta_s = (lambda_max - lambda_min) / lambda_eff``. When ``M <= Q``, ``delta_s <= 1e-12``, or
    the shift-centered primary-Brillouin Nyquist boundary enters the stamp
    (``(gamma_max / ref_fft_size) * (0.5 * max(S_y, S_x) + max_shift_px + box_half) > 0.5 + 1e-12``),
    returns the exact ``M`` measured wavelengths and weights with ``b_mat = None`` to avoid Chebyshev
    Gibbs ringing across the Heaviside Brillouin step. Otherwise constructs ``Q`` second-kind Chebyshev
    (Chebyshev-Lobatto) nodes in ``s = ref_nm / lambda`` spanning ``[lambda_min, lambda_max]`` exactly
    and folds all ``M`` filter weights linearly onto the ``Q`` nodes, preserving autograd flow when
    ``spectral_filter.weights.requires_grad`` is ``True``.
    """
    if not isinstance(spectral_filter, SpectralFilter):
        raise TypeError(f"Expected a SpectralFilter instance, got {type(spectral_filter).__name__}")
    pup_px = _validate_positive_int(pupil_diameter_px, "pupil_diameter_px")
    n_ref = _validate_positive_int(ref_fft_size, "ref_fft_size")
    ref_val = _validate_positive_float(ref_nm, "ref_nm")
    shift_max = _validate_finite_float(max_shift_px, "max_shift_px")
    if shift_max < 0.0:
        raise ValueError(f"max_shift_px must be nonnegative, got {max_shift_px!r}")
    if isinstance(stamp, tuple):
        if len(stamp) != 2:
            raise ValueError(f"stamp tuple must have length 2, got {stamp!r}")
        stamp_max = max(_validate_positive_int(stamp[0], "stamp[0]"), _validate_positive_int(stamp[1], "stamp[1]"))
    else:
        stamp_max = _validate_positive_int(stamp, "stamp")

    wl_m_f64 = spectral_filter._wavelengths_nm_f64
    m_count = int(wl_m_f64.shape[0])
    w_src = spectral_filter.weights

    if m_count <= 32:
        w_out = w_src if w_src.requires_grad else _safe_to(w_src.detach(), device=torch.device("cpu"), dtype=torch.float64)
        return wl_m_f64, w_out, None

    lam_min = float(wl_m_f64[0].item())
    lam_max = float(wl_m_f64[-1].item())
    delta_s = (lam_max - lam_min) / float(spectral_filter.effective_wavelength_nm)
    if delta_s <= 1e-12:
        w_out = w_src if w_src.requires_grad else _safe_to(w_src.detach(), device=torch.device("cpu"), dtype=torch.float64)
        return wl_m_f64, w_out, None

    gamma_max = float(
        spectral_filter._zoom_factors_for_wavelengths(
            wl_m_f64[:1],
            pupil_diameter_px=pup_px,
            fft_size=n_ref,
        )[0].item()
    )
    box_half = 0.5 if spectral_filter.pixel_integration else 0.0
    brillouin_max = (gamma_max / float(n_ref)) * (0.5 * float(stamp_max) + shift_max + box_half)
    if brillouin_max > (0.5 + 1e-12):
        w_out = w_src if w_src.requires_grad else _safe_to(w_src.detach(), device=torch.device("cpu"), dtype=torch.float64)
        return wl_m_f64, w_out, None
    r_max_lam_d = (gamma_max * float(pup_px) / float(n_ref)) * (0.5 * float(stamp_max) + shift_max)
    q_nodes = min(m_count, max(32, int(math.ceil(16.0 + 3.2 * r_max_lam_d * delta_s))))
    if q_nodes >= m_count:
        w_out = w_src if w_src.requires_grad else _safe_to(w_src.detach(), device=torch.device("cpu"), dtype=torch.float64)
        return wl_m_f64, w_out, None

    s_m_f64 = ref_val / wl_m_f64
    s_min = float(s_m_f64[-1].item())
    s_max = float(s_m_f64[0].item())
    s_mid = 0.5 * (s_min + s_max)
    s_half = 0.5 * (s_max - s_min)

    q_idx = torch.arange(q_nodes, dtype=torch.float64)
    u_nodes = torch.cos(math.pi * q_idx / float(q_nodes - 1))  # +1 -> -1 so wl_nodes is strictly increasing
    u_nodes[0] = 1.0
    u_nodes[-1] = -1.0
    w_bary = (-1.0) ** q_idx
    w_bary[0] = 0.5 * w_bary[0]
    w_bary[-1] = 0.5 * w_bary[-1]

    s_nodes = s_mid + s_half * u_nodes
    s_nodes[0] = s_max
    s_nodes[-1] = s_min
    wl_nodes_f64 = ref_val / s_nodes
    wl_nodes_f64[0] = wl_m_f64[0]
    wl_nodes_f64[-1] = wl_m_f64[-1]

    u_query = (s_m_f64 - s_mid) / s_half
    diff = u_query[:, None] - u_nodes[None, :]  # [M, Q]
    near = diff.abs() <= 1e-14
    any_near = near.any(dim=1)
    safe_diff = torch.where(near, torch.ones_like(diff), diff)
    terms = w_bary[None, :] / safe_diff
    b_mat_f64 = terms / terms.sum(dim=1, keepdim=True)
    if bool(any_near.any().item()):
        near_f = near.to(dtype=torch.float64)
        b_mat_f64 = torch.where(any_near[:, None], near_f / near_f.sum(dim=1, keepdim=True), b_mat_f64)

    if w_src.requires_grad:
        b_dev = _safe_to(b_mat_f64, device=w_src.device, dtype=w_src.dtype)
        w_cheb = _ieee_fp32_matmul(w_src, b_dev)
    else:
        w_m_f64 = _safe_to(w_src.detach(), device=torch.device("cpu"), dtype=torch.float64)
        w_cheb = torch.matmul(w_m_f64, b_mat_f64)
    return wl_nodes_f64, w_cheb, b_mat_f64


def interpolate_chebyshev_otf_slice(
    r_nodes: torch.Tensor,
    interp_row: torch.Tensor,
) -> torch.Tensor:
    """Interpolate a single wavelength OTF slice ``[..., L_y, L_x]`` from Chebyshev nodes ``[..., P, L_y, L_x]``."""
    if r_nodes.ndim < 3:
        raise ValueError(f"Expected r_nodes shaped [..., P, L_y, L_x], got {tuple(r_nodes.shape)}")
    p_nodes, l_y, l_x = int(r_nodes.shape[-3]), int(r_nodes.shape[-2]), int(r_nodes.shape[-1])
    if interp_row.numel() != p_nodes or interp_row.ndim not in (1, 2):
        raise ValueError(
            f"Expected interp_row with {p_nodes} entries shaped [P] or [1, P], got {tuple(interp_row.shape)}"
        )
    batch_shape = r_nodes.shape[:-3]
    with _optical_autocast_disabled(r_nodes.device):
        if r_nodes.is_complex():
            real_dtype = (
                torch.float64
                if (r_nodes.dtype == torch.complex128 and r_nodes.device.type != "mps")
                else torch.float32
            )
            row = _safe_to(interp_row, device=r_nodes.device, dtype=real_dtype).reshape(1, p_nodes)
            re_flat = r_nodes.real.to(dtype=real_dtype).reshape(*batch_shape, p_nodes, l_y * l_x)
            im_flat = r_nodes.imag.to(dtype=real_dtype).reshape(*batch_shape, p_nodes, l_y * l_x)
            re_slice = _ieee_fp32_matmul(row, re_flat).reshape(*batch_shape, l_y, l_x)
            im_slice = _ieee_fp32_matmul(row, im_flat).reshape(*batch_shape, l_y, l_x)
            return torch.complex(re_slice, im_slice)
        real_dtype = (
            torch.float64
            if (r_nodes.dtype == torch.float64 and r_nodes.device.type != "mps")
            else torch.float32
        )
        row = _safe_to(interp_row, device=r_nodes.device, dtype=real_dtype).reshape(1, p_nodes)
        flat = r_nodes.to(dtype=real_dtype).reshape(*batch_shape, p_nodes, l_y * l_x)
        return _ieee_fp32_matmul(row, flat).reshape(*batch_shape, l_y, l_x)


def de_tilted_chebyshev_coherent_otf(
    phase_ref: torch.Tensor,
    pupil: torch.Tensor,
    wavelengths_nm: float | torch.Tensor,
    *,
    ref_nm: float = 1250.0,
    n_fft: int | None = None,
    frame_chunk: int = 4,
    validate_pupil: bool = True,
    return_tilt: bool = False,
    return_nodes: bool = False,
    _keep_c128: bool = False,
) -> (
    torch.Tensor
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
):
    """Synthesize multi-wavelength coherent OTF via pure-CPU batch-invariant De-Tilted Chebyshev interpolation.

    Factorizes the exposure-mean pupil tip-tilt plane ``g_bar . r`` out of ``phase_ref`` so
    ``R_coh[ell; s_m] = exp(+i * s_m * (g_bar_y * ell_y + g_bar_x * ell_x)) * R_coh_tilde[ell; s_m]``
    with ``s_m = ref_nm / lambda_m``, evaluates ``R_coh_tilde`` at pure-CPU batch-invariant
    ``P = min(M, max(3, ceil(2.5 + 25.0 * delta_s)))`` Chebyshev nodes using pruned 1D-2D FFTs
    (exact ``M``-slice evaluation when ``M <= 3``, ``P >= M``, or ``delta_s <= 1e-12``), and either:
    - ``return_nodes=True``: returns ``(r_nodes [..., P, L_y, L_x], interp_mat [M, P], g_bar_y, g_bar_x)``
      so callers can stream wavelength slices in ``O(P)`` memory via ``interpolate_chebyshev_otf_slice``,
    - ``return_tilt=True``: returns ``(R_coh_tilde, g_bar_y, g_bar_x)`` so callers fold tilt into DTFT, or
    - default: restores exact linear tilt phase and returns ``R_coh``.
    """
    if validate_pupil:
        _validate_pupil(pupil)
    elif pupil.ndim != 2:
        raise ValueError("Supply a 2D pupil amplitude calibration")

    if phase_ref.ndim < 3 or phase_ref.shape[-2:] != pupil.shape or phase_ref.shape[-3] < 1:
        raise ValueError(
            f"Expected phase_ref shaped [..., T >= 1, {pupil.shape[0]}, {pupil.shape[1]}], "
            f"got {tuple(phase_ref.shape)}"
        )
    ref_val = _validate_positive_float(ref_nm, "ref_nm")
    chunk_size = _validate_positive_int(frame_chunk, "frame_chunk")
    ret_tilt = _validate_bool(return_tilt, "return_tilt")
    ret_nodes = _validate_bool(return_nodes, "return_nodes")

    h_p, w_p = int(pupil.shape[0]), int(pupil.shape[1])
    min_fft = max(2 * h_p - 1, 2 * w_p - 1)
    n_pad = max(2 * h_p, 2 * w_p) if n_fft is None else _validate_positive_int(n_fft, "n_fft")
    if n_pad < min_fft:
        raise ValueError(
            f"n_fft={n_pad} must be >= max(2*H_p - 1, 2*W_p - 1)={min_fft} for linear autocorrelation"
        )

    is_multi_wl = False
    if torch.is_tensor(wavelengths_nm):
        if _contains_bool(wavelengths_nm):
            raise ValueError("wavelengths_nm must be finite positive numbers, not booleans")
        if wavelengths_nm.ndim == 0:
            wl_f64 = torch.tensor(
                [_validate_positive_float(wavelengths_nm.detach().cpu().item(), "wavelengths_nm")],
                dtype=torch.float64,
            )
        elif wavelengths_nm.ndim == 1 and wavelengths_nm.shape[0] >= 1:
            is_multi_wl = True
            wl_f64 = wavelengths_nm.detach().to(device="cpu").to(dtype=torch.float64)
            if not torch.isfinite(wl_f64).all() or (wl_f64 <= 0.0).any():
                raise ValueError("wavelengths_nm must be finite and positive")
        else:
            raise ValueError(
                f"wavelengths_nm must be a positive scalar or non-empty 1D tensor, got shape {tuple(wavelengths_nm.shape)}"
            )
    else:
        wl_f64 = torch.tensor([_validate_positive_float(wavelengths_nm, "wavelengths_nm")], dtype=torch.float64)

    m_wl = int(wl_f64.shape[0])
    batch_shape = phase_ref.shape[:-3]

    with _optical_autocast_disabled(phase_ref.device):
        real_dtype = (
            torch.float64
            if (phase_ref.dtype == torch.float64 and phase_ref.device.type != "mps")
            else torch.float32
        )
        s_m_f64 = ref_val / wl_f64
        delta_s = float((s_m_f64.max() - s_m_f64.min()).item())
        p_nodes = min(m_wl, max(3, int(math.ceil(2.5 + 25.0 * delta_s))))
        exact_eval = (m_wl <= 3) or (delta_s <= 1e-12) or (p_nodes >= m_wl)

        if ret_nodes:
            g_bar_y, g_bar_x, tilde_phi = fit_exposure_mean_tilt(phase_ref, pupil, validate_pupil=False)
            if exact_eval:
                r_nodes = coherent_pupil_lag_otf(
                    tilde_phi,
                    pupil,
                    wl_f64,
                    ref_nm=ref_val,
                    n_fft=n_pad,
                    frame_chunk=chunk_size,
                    validate_pupil=False,
                    _keep_c128=_keep_c128,
                )  # [..., M, L_y, L_x]
                interp_dtype = torch.float64 if r_nodes.dtype == torch.complex128 else real_dtype
                interp_mat = torch.eye(m_wl, device=r_nodes.device, dtype=interp_dtype)
                return r_nodes, interp_mat, g_bar_y, g_bar_x
            s_nodes_f64, interp_f64 = _chebyshev_nodes_and_interp_matrix(s_m_f64, p_nodes)
            lam_nodes_f64 = ref_val / s_nodes_f64
            r_nodes = coherent_pupil_lag_otf(
                tilde_phi,
                pupil,
                lam_nodes_f64,
                ref_nm=ref_val,
                n_fft=n_pad,
                frame_chunk=chunk_size,
                validate_pupil=False,
                _keep_c128=_keep_c128,
            )  # [..., P, L_y, L_x]
            interp_dtype = torch.float64 if r_nodes.dtype == torch.complex128 else real_dtype
            interp_mat = _safe_to(interp_f64, device=r_nodes.device, dtype=interp_dtype)
            return r_nodes, interp_mat, g_bar_y, g_bar_x

        if exact_eval:
            if not ret_tilt:
                return coherent_pupil_lag_otf(
                    phase_ref,
                    pupil,
                    wavelengths_nm,
                    ref_nm=ref_val,
                    n_fft=n_pad,
                    frame_chunk=chunk_size,
                    validate_pupil=False,
                )
            g_bar_y, g_bar_x, tilde_phi = fit_exposure_mean_tilt(phase_ref, pupil, validate_pupil=False)
            r_tilde = coherent_pupil_lag_otf(
                tilde_phi,
                pupil,
                wavelengths_nm,
                ref_nm=ref_val,
                n_fft=n_pad,
                frame_chunk=chunk_size,
                validate_pupil=False,
            )
            return r_tilde, g_bar_y, g_bar_x

        g_bar_y, g_bar_x, tilde_phi = fit_exposure_mean_tilt(phase_ref, pupil, validate_pupil=False)
        s_nodes_f64, interp_f64 = _chebyshev_nodes_and_interp_matrix(s_m_f64, p_nodes)
        lam_nodes_f64 = ref_val / s_nodes_f64
        r_nodes = coherent_pupil_lag_otf(
            tilde_phi,
            pupil,
            lam_nodes_f64,
            ref_nm=ref_val,
            n_fft=n_pad,
            frame_chunk=chunk_size,
            validate_pupil=False,
        )  # [..., P, L_y, L_x]

        l_y, l_x = int(r_nodes.shape[-2]), int(r_nodes.shape[-1])
        interp_mat = _safe_to(interp_f64, device=phase_ref.device, dtype=real_dtype)
        re_interp = _ieee_fp32_matmul(interp_mat, r_nodes.real.reshape(*batch_shape, p_nodes, l_y * l_x))
        im_interp = _ieee_fp32_matmul(interp_mat, r_nodes.imag.reshape(*batch_shape, p_nodes, l_y * l_x))
        r_tilde = torch.complex(
            re_interp.reshape(*batch_shape, m_wl, l_y, l_x),
            im_interp.reshape(*batch_shape, m_wl, l_y, l_x),
        )

        if ret_tilt:
            out_tilde = r_tilde if is_multi_wl else r_tilde[..., 0, :, :]
            return out_tilde, g_bar_y, g_bar_x

        trig_dtype = torch.float64 if phase_ref.device.type != "mps" else real_dtype
        s_dev = _safe_to(s_m_f64, device=phase_ref.device, dtype=trig_dtype)
        ell_y = torch.arange(l_y, device=phase_ref.device, dtype=trig_dtype) - float(h_p - 1)
        ell_x = torch.arange(l_x, device=phase_ref.device, dtype=trig_dtype) - float(w_p - 1)
        ang_y = s_dev[:, None] * g_bar_y.to(trig_dtype)[..., None, None] * ell_y[None, :]
        ang_x = s_dev[:, None] * g_bar_x.to(trig_dtype)[..., None, None] * ell_x[None, :]
        tilt_y = torch.complex(ang_y.cos().to(real_dtype), ang_y.sin().to(real_dtype))
        tilt_x = torch.complex(ang_x.cos().to(real_dtype), ang_x.sin().to(real_dtype))
        r_out = r_tilde * tilt_y[..., :, None] * tilt_x[..., None, :]
        return r_out if is_multi_wl else r_out[..., 0, :, :]


def cholesky_tip_tilt_structure_function(
    cholesky_logits: torch.Tensor,
    pupil_shape: tuple[int, int],
    *,
    softplus_bias: float = -3.0,
) -> torch.Tensor:
    """Map 3-parameter Cholesky tip-tilt jitter logits ``[..., 3]`` onto quadratic ``D_TT[..., 2*H_p - 1, 2*W_p - 1]``.

    Parameterizes a strictly PSD 2x2 tip-tilt covariance ``Sigma_TT = L_TT @ L_TT^T`` with
    ``s_x = softplus(z_11 + softplus_bias)``, ``rho = tanh(z_21)``, ``s_y = softplus(z_22 + softplus_bias)``
    on normalized lag coordinates ``(ell_y / R_y, ell_x / R_x)`` (``R_y = max(H_p / 2, 1)``,
    ``R_x = max(W_p / 2, 1)``), yielding exact non-periodic Bochner-positive quadratic growth
    ``D_TT = ||L_TT^T [ell_x / R_x, ell_y / R_y]||_2^2 >= 0`` all the way to ``|ell| = D - 1``.
    """
    if cholesky_logits.ndim < 1 or cholesky_logits.shape[-1] != 3:
        raise ValueError(
            f"Expected cholesky_logits with shape [..., 3], got {tuple(cholesky_logits.shape)}"
        )
    if len(pupil_shape) != 2:
        raise ValueError(f"pupil_shape must be a 2-tuple (H_p, W_p), got {pupil_shape!r}")
    h_p = _validate_positive_int(pupil_shape[0], "pupil_shape[0]")
    w_p = _validate_positive_int(pupil_shape[1], "pupil_shape[1]")
    bias_val = _validate_finite_float(softplus_bias, "softplus_bias")

    with _optical_autocast_disabled(cholesky_logits.device):
        real_dtype = (
            torch.float64
            if (cholesky_logits.dtype == torch.float64 and cholesky_logits.device.type != "mps")
            else torch.float32
        )
        z = cholesky_logits.to(dtype=real_dtype)
        r_y = max(float(h_p) / 2.0, 1.0)
        r_x = max(float(w_p) / 2.0, 1.0)
        ell_y = (torch.arange(2 * h_p - 1, device=z.device, dtype=real_dtype) - float(h_p - 1)) / r_y
        ell_x = (torch.arange(2 * w_p - 1, device=z.device, dtype=real_dtype) - float(w_p - 1)) / r_x

        s_x = F.softplus(z[..., 0] + bias_val)[..., None, None]
        rho = torch.tanh(z[..., 1])[..., None, None]
        s_y = F.softplus(z[..., 2] + bias_val)[..., None, None]

        proj_1 = s_x * ell_x[None, :] + rho * s_y * ell_y[:, None]
        proj_2_sq = (1.0 - rho.square()).clamp_min(0.0) * (s_y * ell_y[:, None]).square()
        return proj_1.square() + proj_2_sq


def build_compact_hann_psd_templates(
    n_fft: int,
    num_rings: int = 6,
    *,
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct ``R`` variance-normalized compact log-Hann radial PSD templates and ``4`` even angular harmonics.

    Each isotropic radial template ``radial_templates[r]`` is supported strictly on
    ``|ln |kappa| - c_r| <= Delta`` inside ``0 < |kappa| <= N / 2`` (``w_0 = 1`` if ``num_rings == 1``),
    locally weighted by ``|kappa|^(-11/3)``, exact DFT-reflection symmetrized with ``DC == 0``, and
    individually normalized so ``2.0 * radial_templates[r].mean() == 1.0`` (``1.0 rad^2`` asymptotic
    structure-function variance ``2 * B_r[0] == 1.0``).

    Returns
    -------
    radial_templates:
        ``[num_rings, n_fft, n_fft]`` nonnegative DFT-even radial templates.
    angular_harmonics:
        ``[4, n_fft, n_fft]`` DFT-even angular harmonic maps ``{cos 2phi, sin 2phi, cos 4phi, sin 4phi}``
        with ``DC == 0``.
    """
    n = _validate_positive_int(n_fft, "n_fft")
    if n < 2:
        raise ValueError(f"n_fft must be >= 2, got {n}")
    rings = _validate_positive_int(num_rings, "num_rings")
    target_device = torch.device("cpu") if device is None else torch.device(device)
    if target_device.type == "mps" and dtype == torch.float64:
        raise ValueError("MPS devices do not support float64 tensors")
    if dtype not in (torch.float32, torch.float64):
        raise ValueError(f"Expected float32 or float64 dtype, got {dtype}")

    freqs = torch.fft.fftfreq(n, dtype=torch.float64) * float(n)
    ky, kx = torch.meshgrid(freqs, freqs, indexing="ij")
    kr = torch.hypot(ky, kx)
    active = (kr > 0.0) & (kr <= 0.5 * float(n))
    phi = torch.atan2(ky, kx)

    kolm = torch.zeros_like(kr)
    kolm[active] = kr[active].pow(-11.0 / 3.0)

    max_log_k = math.log(max(0.5 * float(n), 1.0))
    log_k = torch.where(active, torch.log(kr.clamp_min(1.0)), torch.zeros_like(kr))
    idx = (-torch.arange(n, dtype=torch.long)) % n

    radial_list: list[torch.Tensor] = []
    if rings == 1 or max_log_k <= 0.0:
        centers = torch.zeros((rings,), dtype=torch.float64)
        delta = 0.0
    else:
        centers = torch.linspace(0.0, max_log_k, rings, dtype=torch.float64)
        delta = max_log_k / float(rings - 1)

    for r in range(rings):
        if rings == 1 or delta <= 0.0:
            w_r = active.to(torch.float64)
        else:
            dist = (log_k - centers[r]).abs()
            in_band = active & (dist <= delta)
            w_r = torch.where(
                in_band,
                0.5 * (1.0 + torch.cos(math.pi * (log_k - centers[r]) / delta)),
                torch.zeros_like(kr),
            )
        t_r = w_r * kolm
        if float(t_r.sum().item()) <= 0.0:
            # Fallback only for degenerate rings >> n_fft where no integer lattice point lands inside (c_r +/- delta).
            dist_act = torch.where(active, (log_k - centers[r]).abs(), torch.full_like(kr, float("inf")))
            t_r = (dist_act <= dist_act.min() + 1e-12).to(torch.float64) * kolm
        t_r = 0.5 * (t_r + t_r[idx[:, None], idx[None, :]])
        t_r[0, 0] = 0.0
        t_r = t_r / (2.0 * t_r.mean())
        radial_list.append(t_r)

    radial_templates = torch.stack(radial_list, dim=0)  # [R, N, N]

    mask_f = active.to(torch.float64)
    harmonics = torch.stack(
        [
            torch.cos(2.0 * phi) * mask_f,
            torch.sin(2.0 * phi) * mask_f,
            torch.cos(4.0 * phi) * mask_f,
            torch.sin(4.0 * phi) * mask_f,
        ],
        dim=0,
    )
    harmonics = 0.5 * (harmonics + harmonics[:, idx[:, None], idx[None, :]])
    harmonics[:, 0, 0] = 0.0

    return (
        _safe_to(radial_templates, device=target_device, dtype=dtype),
        _safe_to(harmonics, device=target_device, dtype=dtype),
    )


def _hann_ring_logit_dim(num_rings: int) -> int:
    """Return canonical compact log-Hann ring logit count: ``5`` for ``R=1`` else ``5*(R-1) + 1``."""
    rings = _validate_positive_int(num_rings, "num_rings")
    return 5 if rings == 1 else (5 * (rings - 1) + 1)


def uncertainty_logit_dim(num_rings: int) -> int:
    """Return canonical total uncertainty logit count: ``3 + 5`` (``R=1``) or ``3 + 5*(R-1) + 1`` (``R>=2``)."""
    return 3 + _hann_ring_logit_dim(num_rings)


def compact_hann_psd_from_logits(
    ring_logits: torch.Tensor,
    radial_templates: torch.Tensor,
    angular_harmonics: torch.Tensor,
    *,
    softplus_bias: float = -3.0,
) -> torch.Tensor:
    """Map compact log-Hann ring logits onto nonnegative DFT-even PSD ``Phi[..., N, N]``.

    Expects canonical shape ``[..., 5]`` when ``R == 1`` and ``[..., 5 * (R - 1) + 1]`` when
    ``R >= 2`` (outermost ring ``r = R - 1`` isotropic-only with 1 radial amplitude logit and no
    angular harmonics).

    Uses per-ring amplitude ``amp_r = softplus(a_{r,0} + softplus_bias) / R`` (keeping total step-0
    integrated variance invariant to ``R`` so ``R_uncert > 0.90`` at zero logits) and strictly
    nonnegative angular modulation ``softplus(sum_{m=1}^4 a_{r,m} H_m) / ln(2)`` (identically ``1.0``
    when angular logits are zero) on anisotropic rings.
    """
    if radial_templates.ndim != 3 or radial_templates.shape[0] < 1:
        raise ValueError(
            f"Expected radial_templates with shape [R >= 1, N, N], got {tuple(radial_templates.shape)}"
        )
    r_rings, n_y, n_x = radial_templates.shape
    if angular_harmonics.shape != (4, n_y, n_x):
        raise ValueError(
            f"Expected angular_harmonics with shape {(4, n_y, n_x)}, got {tuple(angular_harmonics.shape)}"
        )
    bias_val = _validate_finite_float(softplus_bias, "softplus_bias")
    canon_dim = _hann_ring_logit_dim(r_rings)

    if ring_logits.ndim < 1 or ring_logits.shape[-1] != canon_dim:
        raise ValueError(
            f"Expected ring_logits with canonical shape [..., {canon_dim}] for {r_rings} Hann rings, "
            f"got {tuple(ring_logits.shape)}"
        )
    batch_shape = ring_logits.shape[:-1]
    flat_in = ring_logits.reshape(-1, canon_dim)

    with _optical_autocast_disabled(ring_logits.device):
        real_dtype = (
            torch.float64
            if (ring_logits.dtype == torch.float64 and ring_logits.device.type != "mps")
            else torch.float32
        )
        radial_flat = _safe_to(radial_templates, device=ring_logits.device, dtype=real_dtype).reshape(r_rings, n_y * n_x)
        harm_flat = _safe_to(angular_harmonics, device=ring_logits.device, dtype=real_dtype).reshape(4, n_y * n_x)

        inv_r = 1.0 / float(r_rings)
        inv_ln2 = 1.0 / math.log(2.0)

        if r_rings == 1:
            logits_fp = flat_in.to(dtype=real_dtype)
            amp_0 = (F.softplus(logits_fp[:, 0] + bias_val) * inv_r)[:, None]
            ang_field_0 = _ieee_fp32_matmul(logits_fp[:, 1:], harm_flat)
            ang_mod_0 = F.softplus(ang_field_0) * inv_ln2
            psd_flat = (amp_0 * radial_flat[0:1, :]) * ang_mod_0
            return psd_flat.reshape(*batch_shape, n_y, n_x)

        inner_fp = flat_in[:, : 5 * (r_rings - 1)].reshape(-1, r_rings - 1, 5).to(dtype=real_dtype)
        outer_fp = flat_in[:, -1].to(dtype=real_dtype)
        s_total = int(inner_fp.shape[0])
        psd_flat = inner_fp.new_zeros((s_total, n_y * n_x))
        for r in range(r_rings - 1):
            amp_r = (F.softplus(inner_fp[:, r, 0] + bias_val) * inv_r)[:, None]
            ang_field_r = _ieee_fp32_matmul(inner_fp[:, r, 1:], harm_flat)
            ang_mod_r = F.softplus(ang_field_r) * inv_ln2
            psd_flat = psd_flat + (amp_r * radial_flat[r : r + 1, :]) * ang_mod_r
        amp_outer = (F.softplus(outer_fp + bias_val) * inv_r)[:, None]
        psd_flat = psd_flat + amp_outer * radial_flat[r_rings - 1 : r_rings, :]
        return psd_flat.reshape(*batch_shape, n_y, n_x)


def uncertainty_structure_function_from_logits(
    logits: torch.Tensor,
    pupil_shape: tuple[int, int],
    radial_templates: torch.Tensor,
    angular_harmonics: torch.Tensor,
    *,
    softplus_bias: float = -3.0,
) -> torch.Tensor:
    """Combine 3-parameter Cholesky tip-tilt jitter and compact log-Hann PSD logits into ``D_sigma2``."""
    if radial_templates.ndim != 3 or radial_templates.shape[0] < 1:
        raise ValueError(
            f"Expected radial_templates with shape [R >= 1, N, N], got {tuple(radial_templates.shape)}"
        )
    r_rings = int(radial_templates.shape[0])
    canon_dim = uncertainty_logit_dim(r_rings)
    if logits.ndim < 1 or logits.shape[-1] != canon_dim:
        raise ValueError(
            f"Expected logits with canonical shape [..., {canon_dim}] for {r_rings} Hann rings, "
            f"got {tuple(logits.shape)}"
        )
    d_tt = cholesky_tip_tilt_structure_function(logits[..., :3], pupil_shape, softplus_bias=softplus_bias)
    psd_hann = compact_hann_psd_from_logits(
        logits[..., 3:],
        radial_templates,
        angular_harmonics,
        softplus_bias=softplus_bias,
    )
    d_hann = psd_to_structure_function(psd_hann, pupil_shape, validate=False)
    return d_tt + d_hann


def build_dyadic_octave_hann_psd_templates(
    n_fft: int,
    num_rings: int = 9,
    *,
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct ``R`` scale-invariant ``1/k^2`` dyadic-octave log-Hann radial PSD templates and ``4`` even harmonics.

    Places log-frequency ring centers at ``linspace(0, ln(n_fft / 2), num_rings)`` (``Delta = ln(2)`` at
    ``n_fft = 512, num_rings = 9``, spanning exact dyadic octaves ``{0.5, 1, 2, 4, 8, 16, 32, 64, 128}``
    ``cycles/D`` for ``D = n_fft / 2 = 256 px``), weights each compact raised-cosine log-Hann window by
    ``|kappa|^(-2)`` (constant variance per octave ``2*pi*kappa d(kappa) * kappa^(-2) = 2*pi d(ln kappa)``),
    applies exact DFT reflection symmetrization ``(-k) mod n_fft`` with ``DC == 0.0``, and normalizes each
    ring so ``2.0 * radial_templates[r].mean() == 1.0``.
    """
    n = _validate_positive_int(n_fft, "n_fft")
    if n < 2:
        raise ValueError(f"n_fft must be >= 2, got {n}")
    rings = _validate_positive_int(num_rings, "num_rings")
    target_device = torch.device("cpu") if device is None else torch.device(device)
    if target_device.type == "mps" and dtype == torch.float64:
        raise ValueError("MPS devices do not support float64 tensors")
    if dtype not in (torch.float32, torch.float64):
        raise ValueError(f"Expected float32 or float64 dtype, got {dtype}")

    freqs = torch.fft.fftfreq(n, dtype=torch.float64) * float(n)
    ky, kx = torch.meshgrid(freqs, freqs, indexing="ij")
    kr = torch.hypot(ky, kx)
    active = (kr > 0.0) & (kr <= 0.5 * float(n))
    phi = torch.atan2(ky, kx)

    inv_k2 = torch.zeros_like(kr)
    inv_k2[active] = kr[active].pow(-2.0)

    max_log_k = math.log(max(0.5 * float(n), 1.0))
    log_k = torch.zeros_like(kr)
    log_k[active] = torch.log(kr[active])
    idx = (-torch.arange(n, dtype=torch.long)) % n

    if rings == 1 or max_log_k <= 0.0:
        w_all = active.to(torch.float64).unsqueeze(0).expand(rings, n, n)
        diff = torch.zeros((rings, n, n), dtype=torch.float64)
    else:
        centers = torch.linspace(0.0, max_log_k, rings, dtype=torch.float64)[:, None, None]
        delta = max_log_k / float(rings - 1)
        diff = log_k.unsqueeze(0) - centers
        in_band = active.unsqueeze(0) & (diff.abs() <= delta)
        w_all = torch.where(
            in_band,
            0.5 * (1.0 + torch.cos(math.pi * diff / delta)),
            torch.zeros_like(diff),
        )

    radial_templates = w_all * inv_k2.unsqueeze(0)
    empty_rings = radial_templates.sum(dim=(-2, -1)) <= 0.0
    if bool(empty_rings.any().item()):
        # Fallback only for degenerate num_rings >> n_fft where no integer lattice point lands inside (c_r +/- delta).
        dist_act = torch.where(
            active.unsqueeze(0),
            diff[empty_rings].abs(),
            torch.full_like(diff[empty_rings], float("inf")),
        )
        min_dist = dist_act.amin(dim=(-2, -1), keepdim=True)
        radial_templates = radial_templates.clone()
        radial_templates[empty_rings] = (dist_act <= min_dist + 1e-12).to(torch.float64) * inv_k2.unsqueeze(0)

    radial_templates = 0.5 * (radial_templates + radial_templates[:, idx[:, None], idx[None, :]])
    radial_templates[:, 0, 0] = 0.0
    radial_templates = radial_templates / (2.0 * radial_templates.mean(dim=(-2, -1), keepdim=True))

    mask_f = active.to(torch.float64)
    harmonics = torch.stack(
        [
            torch.cos(2.0 * phi) * mask_f,
            torch.sin(2.0 * phi) * mask_f,
            torch.cos(4.0 * phi) * mask_f,
            torch.sin(4.0 * phi) * mask_f,
        ],
        dim=0,
    )
    harmonics = 0.5 * (harmonics + harmonics[:, idx[:, None], idx[None, :]])
    harmonics[:, 0, 0] = 0.0

    return (
        radial_templates.to(dtype=dtype).to(device=target_device),
        harmonics.to(dtype=dtype).to(device=target_device),
    )


def _all_anisotropic_hann_ring_logit_dim(num_rings: int) -> int:
    """Return all-anisotropic log-Hann ring logit count: ``5 * R`` (all ``4`` even harmonics on every ring)."""
    rings = _validate_positive_int(num_rings, "num_rings")
    return 5 * rings


def all_anisotropic_uncertainty_logit_dim(num_rings: int = 9) -> int:
    """Return total all-anisotropic uncertainty logit count: ``3 + 5 * R`` (``48`` at ``R = 9``)."""
    return 3 + _all_anisotropic_hann_ring_logit_dim(num_rings)


def all_anisotropic_hann_psd_from_logits(
    ring_logits: torch.Tensor,
    radial_templates: torch.Tensor,
    angular_harmonics: torch.Tensor,
    *,
    softplus_bias: float = -3.0,
) -> torch.Tensor:
    """Map all-anisotropic ``5 * R`` log-Hann ring logits onto nonnegative DFT-even PSD ``Phi[..., N, N]``.

    Expects canonical shape ``[..., 5 * R]`` where every ring ``r = 0..R-1`` (including the outer ring
    ``r = R - 1``) carries 1 radial amplitude logit ``a_{r,0}`` and 4 angular modulation logits
    ``a_{r,1..4}`` over ``{cos 2phi, sin 2phi, cos 4phi, sin 4phi}``, weighted by
    ``amp_r = softplus(a_{r,0} + softplus_bias) / R`` and ``softplus(sum_{m=1}^4 a_{r,m} H_m) / ln(2) >= 0``.
    """
    if radial_templates.ndim != 3 or radial_templates.shape[0] < 1:
        raise ValueError(
            f"Expected radial_templates with shape [R >= 1, N, N], got {tuple(radial_templates.shape)}"
        )
    r_rings, n_y, n_x = radial_templates.shape
    if angular_harmonics.shape != (4, n_y, n_x):
        raise ValueError(
            f"Expected angular_harmonics with shape {(4, n_y, n_x)}, got {tuple(angular_harmonics.shape)}"
        )
    bias_val = _validate_finite_float(softplus_bias, "softplus_bias")
    canon_dim = _all_anisotropic_hann_ring_logit_dim(r_rings)

    if ring_logits.ndim < 1 or ring_logits.shape[-1] != canon_dim:
        raise ValueError(
            f"Expected ring_logits with canonical shape [..., {canon_dim}] for {r_rings} all-anisotropic Hann rings, "
            f"got {tuple(ring_logits.shape)}"
        )
    batch_shape = ring_logits.shape[:-1]
    flat_in = ring_logits.reshape(-1, r_rings, 5)
    s_total = int(flat_in.shape[0])

    with _optical_autocast_disabled(ring_logits.device):
        real_dtype = (
            torch.float64
            if (ring_logits.dtype == torch.float64 and ring_logits.device.type != "mps")
            else torch.float32
        )
        n_pix = n_y * n_x
        radial_flat = radial_templates.to(dtype=real_dtype).to(device=ring_logits.device).reshape(r_rings, n_pix)
        harm_flat = angular_harmonics.to(dtype=real_dtype).to(device=ring_logits.device).reshape(4, n_pix)

        inv_r = 1.0 / float(r_rings)
        inv_ln2 = 1.0 / math.log(2.0)

        logits_fp = flat_in.to(dtype=real_dtype)
        amp = F.softplus(logits_fp[:, :, 0] + bias_val) * inv_r
        ang_field = _ieee_fp32_matmul(logits_fp[:, :, 1:].reshape(s_total * r_rings, 4), harm_flat)
        ang_mod = (F.softplus(ang_field) * inv_ln2).reshape(s_total, r_rings, n_pix)
        mod_templates = ang_mod * radial_flat.unsqueeze(0)
        psd_flat = _ieee_fp32_matmul(amp.unsqueeze(1), mod_templates).squeeze(1)
        return psd_flat.reshape(*batch_shape, n_y, n_x)


def all_anisotropic_uncertainty_structure_function_from_logits(
    logits: torch.Tensor,
    pupil_shape: tuple[int, int],
    radial_templates: torch.Tensor,
    angular_harmonics: torch.Tensor,
    *,
    softplus_bias: float = -3.0,
) -> torch.Tensor:
    """Combine 3-parameter Cholesky tip-tilt jitter and all-anisotropic ``5 * R`` log-Hann PSD logits into ``D_sigma2``."""
    if radial_templates.ndim != 3 or radial_templates.shape[0] < 1:
        raise ValueError(
            f"Expected radial_templates with shape [R >= 1, N, N], got {tuple(radial_templates.shape)}"
        )
    r_rings = int(radial_templates.shape[0])
    canon_dim = all_anisotropic_uncertainty_logit_dim(r_rings)
    if logits.ndim < 1 or logits.shape[-1] != canon_dim:
        raise ValueError(
            f"Expected logits with canonical shape [..., {canon_dim}] for {r_rings} all-anisotropic Hann rings, "
            f"got {tuple(logits.shape)}"
        )
    d_tt = cholesky_tip_tilt_structure_function(logits[..., :3], pupil_shape, softplus_bias=softplus_bias)
    psd_hann = all_anisotropic_hann_psd_from_logits(
        logits[..., 3:],
        radial_templates,
        angular_harmonics,
        softplus_bias=softplus_bias,
    )
    d_hann = psd_to_structure_function(psd_hann, pupil_shape, validate=False)
    return d_tt + d_hann


def psd_to_structure_function(
    psd: torch.Tensor,
    pupil_shape: tuple[int, int],
    *,
    validate: bool = True,
) -> torch.Tensor:
    """Map nonnegative phase PSD ``Phi[..., N_y, N_x]`` to pupil-lag structure function ``D_sigma2[..., 2*H_p - 1, 2*W_p - 1]``.

    Computes ``B = fftshift(ifft2(Phi).real)`` sliced to the linear lag support ``[2*H_p - 1, 2*W_p - 1]``
    and ``D_sigma2 = (2 * (B_center - B)).clamp_min(0.0)`` with center lag ``(H_p - 1, W_p - 1)`` pinned to ``0.0``.
    """
    if psd.ndim < 2:
        raise ValueError(f"Expected psd with at least 2 dimensions [..., N_y, N_x], got {tuple(psd.shape)}")
    if len(pupil_shape) != 2:
        raise ValueError(f"pupil_shape must be a 2-tuple (H_p, W_p), got {pupil_shape!r}")
    h_p = _validate_positive_int(pupil_shape[0], "pupil_shape[0]")
    w_p = _validate_positive_int(pupil_shape[1], "pupil_shape[1]")

    n_y, n_x = int(psd.shape[-2]), int(psd.shape[-1])
    if n_y < 2 * h_p - 1 or n_x < 2 * w_p - 1:
        raise ValueError(
            f"PSD grid ({n_y}, {n_x}) must be at least ({2 * h_p - 1}, {2 * w_p - 1}) for pupil_shape={(h_p, w_p)}"
        )

    with _optical_autocast_disabled(psd.device):
        real_dtype = (
            torch.float64
            if (psd.dtype == torch.float64 and psd.device.type != "mps")
            else torch.float32
        )
        psd_fp = psd.to(dtype=real_dtype)
        if validate:
            if not torch.isfinite(psd_fp).all():
                raise ValueError("PSD contains non-finite values")
            if (psd_fp < 0.0).any():
                raise ValueError("PSD must be nonnegative for Bochner-positive structure functions")

        b_full = torch.fft.fftshift(torch.fft.ifft2(psd_fp).real, dim=(-2, -1))
        c_y, c_x = n_y // 2, n_x // 2
        b_crop = b_full[..., c_y - (h_p - 1) : c_y + h_p, c_x - (w_p - 1) : c_x + w_p]
        b_center = b_crop[..., h_p - 1 : h_p, w_p - 1 : w_p]
        d_sigma2 = (2.0 * (b_center - b_crop)).clamp_min(0.0)

        # Autograd-safe exact zero pinning at lag (0, 0).
        pin_mask = torch.ones((2 * h_p - 1, 2 * w_p - 1), device=psd.device, dtype=real_dtype)
        pin_mask[h_p - 1, w_p - 1] = 0.0
        return d_sigma2 * pin_mask


def uncertainty_pupil_lag_otf(
    d_sigma2: torch.Tensor,
    wavelength_nm: float | torch.Tensor,
    *,
    ref_nm: float = 1250.0,
    max_exponent: float = 40.0,
) -> torch.Tensor:
    """Compute uncertainty OTF ``R_uncert = exp(-clamp(0.5 * (ref_nm / lambda_m)^2 * D_sigma2, max=40.0))``.

    Parameters
    ----------
    d_sigma2:
        Nonnegative structure function ``[..., L_y, L_x]`` at ``ref_nm``.
    wavelength_nm:
        Positive scalar wavelength (returns ``[..., L_y, L_x]``) or 1D tensor ``[M]``
        (returns ``[..., M, L_y, L_x]``).
    ref_nm:
        Reference wavelength of ``d_sigma2`` in nanometers (default ``1250.0``).
    max_exponent:
        Upper clamp on ``0.5 * s_m^2 * D_sigma2`` to prevent float32 underflow (default ``40.0``).
    """
    if d_sigma2.ndim < 2:
        raise ValueError(f"Expected d_sigma2 with shape [..., L_y, L_x], got {tuple(d_sigma2.shape)}")
    ref_val = _validate_positive_float(ref_nm, "ref_nm")
    max_exp = _validate_positive_float(max_exponent, "max_exponent")

    with _optical_autocast_disabled(d_sigma2.device):
        real_dtype = (
            torch.float64
            if (d_sigma2.dtype == torch.float64 and d_sigma2.device.type != "mps")
            else torch.float32
        )
        d_fp = d_sigma2.to(dtype=real_dtype)

        if torch.is_tensor(wavelength_nm):
            if _contains_bool(wavelength_nm):
                raise ValueError("wavelength_nm must be finite positive numbers, not booleans")
            if wavelength_nm.ndim == 0:
                lam = _validate_positive_float(wavelength_nm.detach().cpu().item(), "wavelength_nm")
                s_sq = (ref_val / lam) ** 2
                tau = torch.clamp(0.5 * s_sq * d_fp, min=0.0, max=max_exp)
                return torch.exp(-tau)
            if wavelength_nm.ndim == 1 and wavelength_nm.shape[0] >= 1:
                wl_cpu = _safe_to(wavelength_nm.detach(), device=torch.device("cpu"), dtype=torch.float64)
                if not torch.isfinite(wl_cpu).all() or (wl_cpu <= 0.0).any():
                    raise ValueError("wavelength_nm must be finite and positive")
                s_sq = _safe_to((ref_val / wl_cpu).square(), device=d_sigma2.device, dtype=real_dtype)
                tau = torch.clamp(0.5 * s_sq[:, None, None] * d_fp[..., None, :, :], min=0.0, max=max_exp)
                return torch.exp(-tau)
            raise ValueError(
                f"wavelength_nm must be a positive scalar or non-empty 1D tensor, got shape {tuple(wavelength_nm.shape)}"
            )

        lam = _validate_positive_float(wavelength_nm, "wavelength_nm")
        s_sq = (ref_val / lam) ** 2
        tau = torch.clamp(0.5 * s_sq * d_fp, min=0.0, max=max_exp)
        return torch.exp(-tau)


def build_dtft_matrices(
    lag_len: int,
    stamp: int,
    ref_fft_size: int,
    gamma: float = 1.0,
    *,
    shift_px: float | torch.Tensor = 0.0,
    pixel_integration: bool = False,
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build cosine and sine Matrix DTFT projection matrices ``(C, S)`` of shape ``[..., stamp, lag_len]``.

    Evaluates ``angle = (2*pi * gamma / ref_fft_size) * ((m - shift_px) * ell)`` (supporting scalar
    ``float`` or batched ``torch.Tensor`` ``shift_px`` with autograd preservation), applies the
    shift-centered primary-Brillouin discrete-pupil Nyquist mask
    ``|(gamma / ref_fft_size) * (m - shift_px)| <= 0.5`` to suppress discrete grating-lobe ghosts,
    and optionally multiplies by the analytical square-pixel box MTF
    ``torch.sinc((gamma / ref_fft_size) * ell)`` when ``pixel_integration=True``.
    """
    l_len = _validate_positive_int(lag_len, "lag_len")
    if l_len % 2 == 0:
        raise ValueError(f"lag_len must be odd (2*H_p - 1), got {l_len}")
    s_len = _validate_positive_int(stamp, "stamp")
    n_ref = _validate_positive_int(ref_fft_size, "ref_fft_size")
    gamma_val = _validate_positive_float(gamma, "gamma")
    px_integ = _validate_bool(pixel_integration, "pixel_integration")

    if torch.is_tensor(shift_px):
        if _contains_bool(shift_px):
            raise ValueError("shift_px must be finite real numbers, not booleans")
        if not torch.isfinite(shift_px).all():
            raise ValueError("shift_px must be finite")
        target_device = shift_px.device if device is None else torch.device(device)
    else:
        shift_val = _validate_finite_float(shift_px, "shift_px")
        target_device = torch.device("cpu") if device is None else torch.device(device)

    if target_device.type == "mps" and dtype == torch.float64:
        raise ValueError("MPS devices do not support float64 tensors")
    if dtype not in (torch.float32, torch.float64):
        raise ValueError(f"Expected float32 or float64 dtype, got {dtype}")

    with _optical_autocast_disabled(target_device):
        if torch.is_tensor(shift_px):
            if target_device.type == "mps":
                if shift_px.requires_grad:
                    compute_device = target_device
                    trig_dtype = torch.float32
                else:
                    compute_device = torch.device("cpu")
                    trig_dtype = torch.float64
            else:
                compute_device = target_device
                trig_dtype = torch.float64
            m = torch.arange(s_len, device=compute_device, dtype=trig_dtype) - float(s_len // 2)
            ell = torch.arange(l_len, device=compute_device, dtype=trig_dtype) - float(l_len // 2)
            # Move off MPS before widening to float64 (PyTorch MPS raises "Undefined type Double" if combined).
            shift_t = shift_px.to(device=compute_device).to(dtype=trig_dtype)
            m_shifted = m.view(*([1] * shift_t.ndim), s_len) - shift_t.unsqueeze(-1)  # [..., stamp]
            angle = (2.0 * math.pi * gamma_val / float(n_ref)) * (
                m_shifted.unsqueeze(-1) * ell.view(*([1] * (shift_t.ndim + 1)), l_len)
            )
            box_half = 0.5 if px_integ else 0.0
            brillouin = (((gamma_val / float(n_ref)) * (m_shifted.abs() + box_half)) <= (0.5 + 1e-12)).to(
                dtype=trig_dtype
            ).unsqueeze(-1)
            cos_mat = torch.cos(angle) * brillouin
            sin_mat = torch.sin(angle) * brillouin
            if px_integ:
                sinc_mtf = torch.sinc((gamma_val / float(n_ref)) * ell).view(
                    *([1] * (shift_t.ndim + 1)), l_len
                )
                cos_mat = cos_mat * sinc_mtf
                sin_mat = sin_mat * sinc_mtf
            return (
                cos_mat.to(dtype=dtype).to(device=target_device),
                sin_mat.to(dtype=dtype).to(device=target_device),
            )

        compute_device = torch.device("cpu") if target_device.type == "mps" else target_device
        m = torch.arange(s_len, device=compute_device, dtype=torch.float64) - float(s_len // 2)
        ell = torch.arange(l_len, device=compute_device, dtype=torch.float64) - float(l_len // 2)
        m_shifted = m - shift_val
        angle = (2.0 * math.pi * gamma_val / float(n_ref)) * (m_shifted[:, None] * ell[None, :])
        box_half = 0.5 if px_integ else 0.0
        brillouin = (((gamma_val / float(n_ref)) * (m_shifted.abs() + box_half)) <= (0.5 + 1e-12)).to(
            dtype=torch.float64
        )[:, None]
        cos_mat = torch.cos(angle) * brillouin
        sin_mat = torch.sin(angle) * brillouin
        if px_integ:
            sinc_mtf = torch.sinc((gamma_val / float(n_ref)) * ell)[None, :]
            cos_mat = cos_mat * sinc_mtf
            sin_mat = sin_mat * sinc_mtf
        return (
            _safe_to(cos_mat, device=target_device, dtype=dtype),
            _safe_to(sin_mat, device=target_device, dtype=dtype),
        )


def build_batched_dtft_matrices(
    lag_len: int,
    stamp: int,
    ref_fft_size: int,
    gammas: torch.Tensor,
    *,
    shift_px: float | torch.Tensor = 0.0,
    pixel_integration: bool = False,
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.float32,
    _validate: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build chunk-batched Matrix-DTFT cosine/sine factors ``[..., C, stamp, lag_len]`` with MPS-safe split casts.

    Constructs ``float64`` trig tables (plus shift-centered primary-Brillouin Nyquist mask and optional
    ``sinc`` pixel-box MTF) on CPU when ``device.type == "mps"`` (unless ``shift_px.requires_grad`` is
    ``True`` on MPS, where autograd-preserving ``float32`` on MPS is used) and casts once per chunk via
    split ``.to(dtype=...).to(device=...)``.
    """
    if _validate:
        l_len = _validate_positive_int(lag_len, "lag_len")
        if l_len % 2 == 0:
            raise ValueError(f"lag_len must be odd (2*H_p - 1), got {l_len}")
        s_len = _validate_positive_int(stamp, "stamp")
        n_ref = _validate_positive_int(ref_fft_size, "ref_fft_size")
        px_integ = _validate_bool(pixel_integration, "pixel_integration")

        if not torch.is_tensor(gammas) or _contains_bool(gammas) or gammas.ndim != 1 or gammas.shape[0] < 1:
            raise ValueError("gammas must be a non-empty 1D tensor of positive zoom factors")
        c_len = int(gammas.shape[0])
        gammas_f64 = _safe_to(gammas.detach(), device=torch.device("cpu"), dtype=torch.float64)
        if not bool(torch.isfinite(gammas_f64).all().item()) or bool((gammas_f64 <= 0.0).any().item()):
            raise ValueError("gammas must be finite and strictly positive")

        if torch.is_tensor(shift_px):
            if _contains_bool(shift_px):
                raise ValueError("shift_px must be finite real numbers, not booleans")
            if shift_px.ndim >= 1 and int(shift_px.shape[-1]) not in (1, c_len):
                raise ValueError(
                    f"Expected tensor shift_px with trailing size 1 or {c_len}, got shape {tuple(shift_px.shape)}"
                )
            if not bool(torch.isfinite(shift_px).all().item()):
                raise ValueError("shift_px must be finite")
            target_device = shift_px.device if device is None else torch.device(device)
            shift_req_grad = bool(shift_px.requires_grad)
        else:
            shift_val = _validate_finite_float(shift_px, "shift_px")
            target_device = gammas.device if device is None else torch.device(device)
            shift_req_grad = False

        if target_device.type == "mps" and dtype == torch.float64:
            raise ValueError("MPS devices do not support float64 tensors")
        if dtype not in (torch.float32, torch.float64):
            raise ValueError(f"Expected float32 or float64 dtype, got {dtype}")
    else:
        l_len = int(lag_len)
        s_len = int(stamp)
        n_ref = int(ref_fft_size)
        px_integ = bool(pixel_integration)
        c_len = int(gammas.shape[0])
        gammas_f64 = gammas
        if torch.is_tensor(shift_px):
            target_device = shift_px.device if device is None else torch.device(device)
            shift_req_grad = bool(shift_px.requires_grad)
        else:
            shift_val = float(shift_px)
            target_device = gammas.device if device is None else torch.device(device)
            shift_req_grad = False

    with _optical_autocast_disabled(target_device):
        if target_device.type == "mps":
            if shift_req_grad:
                trig_dev = target_device
                trig_dtype = torch.float32
            else:
                trig_dev = torch.device("cpu")
                trig_dtype = torch.float64
        else:
            trig_dev = target_device
            trig_dtype = torch.float64

        m = torch.arange(s_len, device=trig_dev, dtype=trig_dtype) - float(s_len // 2)
        ell = torch.arange(l_len, device=trig_dev, dtype=trig_dtype) - float(l_len // 2)
        gn = _safe_to(gammas_f64 / float(n_ref), device=trig_dev, dtype=trig_dtype)  # [C]

        if torch.is_tensor(shift_px):
            shift_t = _safe_to(shift_px, device=trig_dev, dtype=trig_dtype)
            if shift_t.ndim == 0:
                shift_t = shift_t.unsqueeze(0)
            lead_ndim = shift_t.ndim - 1
            gn_view = gn.view(*([1] * lead_ndim), c_len, 1)
            m_view = m.view(*([1] * (lead_ndim + 1)), s_len)
            m_shifted = m_view - shift_t.unsqueeze(-1)  # [..., 1 or C, S]
        else:
            lead_ndim = 0
            gn_view = gn.view(c_len, 1)
            m_shifted = (m - shift_val).unsqueeze(0).expand(c_len, s_len)  # [C, S]

        ell_view = ell.view(*([1] * (lead_ndim + 2)), l_len)
        angle = (2.0 * math.pi) * gn_view.unsqueeze(-1) * (m_shifted.unsqueeze(-1) * ell_view)
        box_half = 0.5 if px_integ else 0.0
        brillouin = ((gn_view * (m_shifted.abs() + box_half)) <= (0.5 + 1e-12)).to(dtype=trig_dtype).unsqueeze(-1)
        cos_mat = torch.cos(angle) * brillouin
        sin_mat = torch.sin(angle) * brillouin
        if px_integ:
            sinc_mtf = torch.sinc(gn.unsqueeze(-1) * ell.unsqueeze(0)).view(*([1] * lead_ndim), c_len, 1, l_len)
            cos_mat = cos_mat * sinc_mtf
            sin_mat = sin_mat * sinc_mtf
        return (
            _safe_to(cos_mat, device=target_device, dtype=dtype),
            _safe_to(sin_mat, device=target_device, dtype=dtype),
        )


def _shifts_equal_for_reuse(
    shift_y: float | torch.Tensor,
    shift_x: float | torch.Tensor,
) -> bool:
    if not torch.is_tensor(shift_y) and not torch.is_tensor(shift_x):
        return float(shift_y) == float(shift_x)
    if torch.is_tensor(shift_y) and torch.is_tensor(shift_x):
        if shift_y is shift_x:
            return True
        if shift_y.requires_grad or shift_x.requires_grad:
            return False
        if shift_y.device.type != "cpu" or shift_x.device.type != "cpu":
            return False
        return shift_y.shape == shift_x.shape and bool(torch.equal(shift_y, shift_x))
    return False


def batched_separable_matrix_dtft(
    otf_chunk: torch.Tensor,
    stamp: int | tuple[int, int],
    ref_fft_size: int,
    gammas: torch.Tensor,
    *,
    shift_y_px: float | torch.Tensor = 0.0,
    shift_x_px: float | torch.Tensor = 0.0,
    pixel_integration: bool = False,
    cos_y: torch.Tensor | None = None,
    sin_y: torch.Tensor | None = None,
    cos_x: torch.Tensor | None = None,
    sin_x: torch.Tensor | None = None,
    _validate: bool = True,
) -> torch.Tensor:
    """Vectorized chunk-batched Matrix DTFT mapping ``[..., C, L_y, L_x] -> [..., C, S_y, S_x]``.

    Executes outside AMP autocast with forward/backward 24-bit IEEE ``float32`` GEMMs (or ``float64``
    when ``otf_chunk`` is double precision on non-MPS), primary-Brillouin masking, optional ``sinc``
    pixel integration, and per-slice ``.clamp_min(0.0)`` Bochner nonnegativity.
    """
    if _validate:
        if otf_chunk.ndim < 3:
            raise ValueError(f"Expected otf_chunk with shape [..., C, L_y, L_x], got {tuple(otf_chunk.shape)}")
        c_len, l_y, l_x = int(otf_chunk.shape[-3]), int(otf_chunk.shape[-2]), int(otf_chunk.shape[-1])
        if c_len < 1 or l_y % 2 == 0 or l_x % 2 == 0:
            raise ValueError(f"OTF chunk must have C >= 1 and odd (L_y, L_x), got {(c_len, l_y, l_x)}")
        batch_chunk_shape = otf_chunk.shape[:-2]

        if isinstance(stamp, tuple):
            if len(stamp) != 2:
                raise ValueError(f"stamp tuple must have length 2, got {stamp!r}")
            stamp_y = _validate_positive_int(stamp[0], "stamp[0]")
            stamp_x = _validate_positive_int(stamp[1], "stamp[1]")
        else:
            stamp_y = _validate_positive_int(stamp, "stamp")
            stamp_x = stamp_y

        n_ref = _validate_positive_int(ref_fft_size, "ref_fft_size")
        px_integ = _validate_bool(pixel_integration, "pixel_integration")
        if not torch.is_tensor(gammas) or _contains_bool(gammas) or gammas.ndim != 1 or int(gammas.shape[0]) != c_len:
            raise ValueError(f"Expected 1D gammas of length {c_len}, got {type(gammas).__name__}")
        gammas_f64 = _safe_to(gammas.detach(), device=torch.device("cpu"), dtype=torch.float64)
        if not bool(torch.isfinite(gammas_f64).all().item()) or bool((gammas_f64 <= 0.0).any().item()):
            raise ValueError("gammas must be finite and strictly positive")

        shift_y_val = _validate_shift_arg(shift_y_px, "shift_y_px", batch_chunk_shape)
        shift_x_val = _validate_shift_arg(shift_x_px, "shift_x_px", batch_chunk_shape)
        if (cos_y is None) != (sin_y is None):
            raise ValueError("Provide both cos_y and sin_y or neither")
        if (cos_x is None) != (sin_x is None):
            raise ValueError("Provide both cos_x and sin_x or neither")
    else:
        c_len, l_y, l_x = int(otf_chunk.shape[-3]), int(otf_chunk.shape[-2]), int(otf_chunk.shape[-1])
        batch_chunk_shape = otf_chunk.shape[:-2]
        if isinstance(stamp, tuple):
            stamp_y, stamp_x = int(stamp[0]), int(stamp[1])
        else:
            stamp_y = stamp_x = int(stamp)
        n_ref = int(ref_fft_size)
        px_integ = bool(pixel_integration)
        gammas_f64 = gammas
        shift_y_val = shift_y_px
        shift_x_val = shift_x_px

    with _optical_autocast_disabled(otf_chunk.device):
        wants_f64 = otf_chunk.dtype in (torch.float64, torch.complex128) and otf_chunk.device.type != "mps"
        real_dtype = torch.float64 if wants_f64 else torch.float32

        if otf_chunk.is_complex():
            a_mat = otf_chunk.real.to(dtype=real_dtype)
            b_mat = otf_chunk.imag.to(dtype=real_dtype)
        else:
            a_mat = otf_chunk.to(dtype=real_dtype)
            b_mat = None

        if cos_y is None or sin_y is None:
            c_y, s_y = build_batched_dtft_matrices(
                l_y,
                stamp_y,
                n_ref,
                gammas_f64,
                shift_px=shift_y_val,
                pixel_integration=px_integ,
                device=otf_chunk.device,
                dtype=real_dtype,
                _validate=False,
            )
        else:
            c_y = _safe_to(cos_y, device=otf_chunk.device, dtype=real_dtype)
            s_y = _safe_to(sin_y, device=otf_chunk.device, dtype=real_dtype)
            if _validate:
                _validate_precomputed_dtft_pair(
                    c_y, s_y, stamp_len=stamp_y, lag_len=l_y, batch_shape=batch_chunk_shape, name="y"
                )

        if cos_x is None or sin_x is None:
            can_reuse = (
                cos_y is None
                and l_x == l_y
                and stamp_x == stamp_y
                and _shifts_equal_for_reuse(shift_y_val, shift_x_val)
            )
            if can_reuse:
                c_x, s_x = c_y, s_y
            else:
                c_x, s_x = build_batched_dtft_matrices(
                    l_x,
                    stamp_x,
                    n_ref,
                    gammas_f64,
                    shift_px=shift_x_val,
                    pixel_integration=px_integ,
                    device=otf_chunk.device,
                    dtype=real_dtype,
                    _validate=False,
                )
        else:
            c_x = _safe_to(cos_x, device=otf_chunk.device, dtype=real_dtype)
            s_x = _safe_to(sin_x, device=otf_chunk.device, dtype=real_dtype)
            if _validate:
                _validate_precomputed_dtft_pair(
                    c_x, s_x, stamp_len=stamp_x, lag_len=l_x, batch_shape=batch_chunk_shape, name="x"
                )

        c_xt = c_x.transpose(-2, -1)
        s_xt = s_x.transpose(-2, -1)
        if b_mat is None:
            raw = _dtft_pairwise_matmul(_dtft_pairwise_matmul(c_y, a_mat), c_xt) - _dtft_pairwise_matmul(
                _dtft_pairwise_matmul(s_y, a_mat), s_xt
            )
        else:
            re_y = _dtft_pairwise_matmul(c_y, a_mat) + _dtft_pairwise_matmul(s_y, b_mat)
            im_y = _dtft_pairwise_matmul(c_y, b_mat) - _dtft_pairwise_matmul(s_y, a_mat)
            raw = _dtft_pairwise_matmul(re_y, c_xt) + _dtft_pairwise_matmul(im_y, s_xt)

        jacobian = _safe_to(
            gammas_f64.square() / float(n_ref * n_ref),
            device=otf_chunk.device,
            dtype=real_dtype,
        ).view(*([1] * (raw.ndim - 3)), c_len, 1, 1)
        return (jacobian * raw).clamp_min(0.0)


def synthesize_polychromatic_psf_from_otf_nodes(
    r_nodes: torch.Tensor,
    interp_mat: torch.Tensor,
    spectral_filter: SpectralFilter,
    *,
    stamp: int | tuple[int, int],
    ref_fft_size: int,
    pupil_diameter_px: int,
    ref_nm: float = 1250.0,
    g_bar_y: torch.Tensor | None = None,
    g_bar_x: torch.Tensor | None = None,
    d_sigma2: torch.Tensor | None = None,
    max_exponent: float = 40.0,
    slice_chunk: int = 32,
    max_shift_px: float | None = None,
    dtft_dtype: torch.dtype | None = None,
    dtft_device: str | torch.device | None = None,
    accum_dtype: torch.dtype | None = None,
    accum_device: torch.device | None = None,
) -> torch.Tensor:
    """Synthesize polychromatic PSF ``[..., S_y, S_x]`` from ``O(P)`` coherent OTF nodes via projected ``O(Q)`` Chebyshev DTFT.

    When ``max_shift_px`` is ``None`` (default), uses the deterministic, batch-invariant geometric bound
    ``0.5 * max(S_y, S_x) + max(|DAR|)`` for adaptive node selection and the primary-Brillouin step guard,
    avoiding device-to-host syncs and covering arbitrary in-stamp star tilts (including unfactored
    :class:`PolychromaticMeanOTFAccumulator` OTFs). Callers with a known tight shift bound (e.g.
    ``max_shift_px <= 1.0`` for on-axis undersampled references) may pass ``max_shift_px`` explicitly.
    """
    if r_nodes.ndim < 3:
        raise ValueError(f"Expected r_nodes shaped [..., P, L_y, L_x], got {tuple(r_nodes.shape)}")
    if not isinstance(spectral_filter, SpectralFilter):
        raise TypeError(f"Expected a SpectralFilter instance, got {type(spectral_filter).__name__}")
    step = _validate_positive_int(slice_chunk, "slice_chunk")
    n_ref = _validate_positive_int(ref_fft_size, "ref_fft_size")
    pup_px = _validate_positive_int(pupil_diameter_px, "pupil_diameter_px")
    ref_val = _validate_positive_float(ref_nm, "ref_nm")

    if isinstance(stamp, tuple):
        if len(stamp) != 2:
            raise ValueError(f"stamp tuple must have length 2, got {stamp!r}")
        stamp_y = _validate_positive_int(stamp[0], "stamp[0]")
        stamp_x = _validate_positive_int(stamp[1], "stamp[1]")
    else:
        stamp_y = _validate_positive_int(stamp, "stamp")
        stamp_x = stamp_y

    lead_shape = r_nodes.shape[:-3]
    p_nodes, l_y, l_x = int(r_nodes.shape[-3]), int(r_nodes.shape[-2]), int(r_nodes.shape[-1])
    if p_nodes < 1 or l_y % 2 == 0 or l_x % 2 == 0:
        raise ValueError(f"r_nodes must have P >= 1 and odd (L_y, L_x), got {(p_nodes, l_y, l_x)}")
    wl_m_f64 = spectral_filter._wavelengths_nm_f64
    m_count = int(wl_m_f64.shape[0])
    if not torch.is_tensor(interp_mat) or interp_mat.ndim != 2 or tuple(interp_mat.shape) != (m_count, p_nodes):
        raise ValueError(
            f"Expected 2D interp_mat with shape ({m_count}, {p_nodes}), got "
            f"{tuple(interp_mat.shape) if torch.is_tensor(interp_mat) else type(interp_mat).__name__}"
        )
    if (g_bar_y is None) != (g_bar_x is None):
        raise ValueError("Provide both g_bar_y and g_bar_x or neither")
    has_tilt = g_bar_y is not None and g_bar_x is not None
    if has_tilt:
        assert g_bar_y is not None and g_bar_x is not None
        if not torch.is_tensor(g_bar_y) or not torch.is_tensor(g_bar_x) or _contains_bool(g_bar_y) or _contains_bool(g_bar_x):
            raise ValueError("g_bar_y and g_bar_x must be real tensors")
        if tuple(g_bar_y.shape) != tuple(lead_shape) or tuple(g_bar_x.shape) != tuple(lead_shape):
            raise ValueError(
                f"Expected g_bar_y and g_bar_x with shape {tuple(lead_shape)}, got "
                f"{tuple(g_bar_y.shape)} and {tuple(g_bar_x.shape)}"
            )
        if not bool((torch.isfinite(g_bar_y) & torch.isfinite(g_bar_x)).all().item()):
            raise ValueError("g_bar_y and g_bar_x must be finite")

    nodes_device = r_nodes.device
    work_device = nodes_device if dtft_device is None else torch.device(dtft_device)

    with _optical_autocast_disabled(work_device):
        nodes_wants_f64 = r_nodes.dtype in (torch.float64, torch.complex128) and nodes_device.type != "mps"
        nodes_real_dtype = torch.float64 if nodes_wants_f64 else torch.float32
        if dtft_dtype is None:
            dtft_real_dtype = (
                torch.float64
                if (nodes_real_dtype == torch.float64 and work_device.type != "mps")
                else torch.float32
            )
        else:
            if dtft_dtype not in (torch.float32, torch.float64):
                raise ValueError(f"Expected float32 or float64 dtft_dtype, got {dtft_dtype}")
            if work_device.type == "mps" and dtft_dtype == torch.float64:
                raise ValueError("MPS devices do not support float64 DTFT execution")
            dtft_real_dtype = dtft_dtype
        dtft_complex_dtype = torch.complex128 if dtft_real_dtype == torch.float64 else torch.complex64

        if max_shift_px is not None:
            delta_max_px = _validate_finite_float(max_shift_px, "max_shift_px")
            if delta_max_px < 0.0:
                raise ValueError(f"max_shift_px must be nonnegative, got {max_shift_px!r}")
        elif m_count > 32:
            ep_wl = torch.stack((wl_m_f64[0], wl_m_f64[-1]))
            dar_y_ep, dar_x_ep = spectral_filter._dar_shifts_for_wavelengths(
                ep_wl, pupil_diameter_px=pup_px, fft_size=n_ref
            )
            max_dar = max(float(dar_y_ep.abs().max().item()), float(dar_x_ep.abs().max().item()))
            delta_max_px = 0.5 * float(max(stamp_y, stamp_x)) + max_dar
        else:
            delta_max_px = 0.0

        wl_eval_f64, w_eval, b_mat_f64 = chebyshev_psf_quadrature(
            spectral_filter,
            pupil_diameter_px=pup_px,
            ref_fft_size=n_ref,
            stamp=(stamp_y, stamp_x),
            max_shift_px=delta_max_px,
            ref_nm=ref_val,
        )

        # Project O(P) first-kind OTF nodes onto the Q second-kind PSF wavelengths when M > Q and P < M.
        if b_mat_f64 is not None and p_nodes < m_count:
            s_m_min = ref_val / float(wl_m_f64[-1].item())
            s_m_max = ref_val / float(wl_m_f64[0].item())
            _, interp_q_f64 = _chebyshev_nodes_and_interp_matrix(
                ref_val / wl_eval_f64,
                p_nodes,
                s_bounds=(s_m_min, s_m_max),
            )
            interp_eval = _safe_to(interp_q_f64, device=nodes_device, dtype=nodes_real_dtype)
        else:
            wl_eval_f64 = wl_m_f64
            w_eval = (
                spectral_filter.weights
                if spectral_filter.weights.requires_grad
                else _safe_to(spectral_filter.weights.detach(), device=torch.device("cpu"), dtype=torch.float64)
            )
            interp_eval = _safe_to(interp_mat, device=nodes_device, dtype=nodes_real_dtype)

        q_count = int(wl_eval_f64.shape[0])
        gammas_eval_f64 = spectral_filter._zoom_factors_for_wavelengths(
            wl_eval_f64, pupil_diameter_px=pup_px, fft_size=n_ref
        )
        dar_y_eval_f64, dar_x_eval_f64 = spectral_filter._dar_shifts_for_wavelengths(
            wl_eval_f64, pupil_diameter_px=pup_px, fft_size=n_ref
        )
        px_integ = bool(spectral_filter.pixel_integration)

        if has_tilt:
            assert g_bar_y is not None and g_bar_x is not None
            tilt_scale_f64 = (ref_val / wl_eval_f64) * float(n_ref) / (2.0 * math.pi * gammas_eval_f64)
            tilt_req_grad = bool(g_bar_y.requires_grad or g_bar_x.requires_grad)
            if work_device.type == "mps":
                if not tilt_req_grad:
                    shift_dev = torch.device("cpu")
                    shift_dtype = torch.float64
                else:
                    shift_dev = work_device
                    shift_dtype = torch.float32
            else:
                shift_dev = work_device
                shift_dtype = torch.float64
            gy_shift = _safe_to(g_bar_y if tilt_req_grad else g_bar_y.detach(), device=shift_dev, dtype=shift_dtype)
            gx_shift = _safe_to(g_bar_x if tilt_req_grad else g_bar_x.detach(), device=shift_dev, dtype=shift_dtype)
            ts_shift = _safe_to(tilt_scale_f64, device=shift_dev, dtype=shift_dtype)
            dy_shift = _safe_to(dar_y_eval_f64, device=shift_dev, dtype=shift_dtype)
            dx_shift = _safe_to(dar_x_eval_f64, device=shift_dev, dtype=shift_dtype)
        else:
            gy_shift = None
            gx_shift = None
            ts_shift = None
            dy_shift = None
            dx_shift = None

        use_external_accum = (accum_dtype is not None or accum_device is not None) and not w_eval.requires_grad
        out_device = work_device if accum_device is None else accum_device
        out_dtype = dtft_real_dtype if accum_dtype is None else accum_dtype
        if out_device.type == "mps" and out_dtype == torch.float64:
            out_device = torch.device("cpu")

        if use_external_accum:
            w_eval_acc = _safe_to(w_eval, device=out_device, dtype=out_dtype)
            out = torch.zeros((*lead_shape, stamp_y, stamp_x), device=out_device, dtype=out_dtype)
        else:
            w_eval_acc = _safe_to(w_eval, device=work_device, dtype=dtft_real_dtype)
            out = torch.zeros((*lead_shape, stamp_y, stamp_x), device=work_device, dtype=dtft_real_dtype)

        # Bound peak chunk memory (including vectorized K-blocked GEMM staging) on large 511 x 511 OTFs.
        lead_count = math.prod(lead_shape) if lead_shape else 1
        max_otf_elems = 16_777_216
        per_slice_elems = max(1, lead_count * l_y * l_x)
        eff_chunk = max(1, min(step, max_otf_elems // per_slice_elems))

        if r_nodes.is_complex():
            re_flat = r_nodes.real.to(dtype=nodes_real_dtype).reshape(*lead_shape, p_nodes, l_y * l_x)
            im_flat = r_nodes.imag.to(dtype=nodes_real_dtype).reshape(*lead_shape, p_nodes, l_y * l_x)
        else:
            re_flat = r_nodes.to(dtype=nodes_real_dtype).reshape(*lead_shape, p_nodes, l_y * l_x)
            im_flat = None

        for s0 in range(0, q_count, eff_chunk):
            s1 = min(s0 + eff_chunk, q_count)
            c_len = s1 - s0
            row_c = interp_eval[s0:s1]
            re_c = _ieee_fp32_matmul(row_c, re_flat).reshape(*lead_shape, c_len, l_y, l_x)
            if im_flat is not None:
                im_c = _ieee_fp32_matmul(row_c, im_flat).reshape(*lead_shape, c_len, l_y, l_x)
                r_c = torch.complex(re_c, im_c)
            else:
                r_c = re_c

            target_r_dtype = dtft_complex_dtype if r_c.is_complex() else dtft_real_dtype
            if r_c.device != work_device or r_c.dtype != target_r_dtype:
                r_c = _safe_to(r_c, device=work_device, dtype=target_r_dtype)

            if d_sigma2 is not None:
                r_unc_c = uncertainty_pupil_lag_otf(
                    d_sigma2,
                    wl_eval_f64[s0:s1],
                    ref_nm=ref_val,
                    max_exponent=max_exponent,
                )
                r_c = r_c * r_unc_c

            if has_tilt:
                assert (
                    gy_shift is not None
                    and gx_shift is not None
                    and ts_shift is not None
                    and dy_shift is not None
                    and dx_shift is not None
                )
                shift_y_c: torch.Tensor = gy_shift.unsqueeze(-1) * ts_shift[s0:s1] + dy_shift[s0:s1]
                shift_x_c: torch.Tensor = gx_shift.unsqueeze(-1) * ts_shift[s0:s1] + dx_shift[s0:s1]
            else:
                shift_y_c = dar_y_eval_f64[s0:s1]
                shift_x_c = dar_x_eval_f64[s0:s1]

            psf_c = batched_separable_matrix_dtft(
                r_c,
                (stamp_y, stamp_x),
                n_ref,
                gammas_eval_f64[s0:s1],
                shift_y_px=shift_y_c,
                shift_x_px=shift_x_c,
                pixel_integration=px_integ,
                _validate=False,
            )
            w_c = w_eval_acc[s0:s1].view(*([1] * len(lead_shape)), c_len, 1, 1)
            if use_external_accum:
                psf_c_acc = _safe_to(psf_c, device=out_device, dtype=out_dtype)
                out = out + (w_c * psf_c_acc).sum(dim=-3)
            else:
                out = out + (w_c * psf_c).sum(dim=-3)

        return out.clamp_min(0.0)


def _validate_shift_arg(
    shift_px: float | torch.Tensor,
    name: str,
    batch_shape: torch.Size,
) -> float | torch.Tensor:
    if torch.is_tensor(shift_px):
        if _contains_bool(shift_px):
            raise ValueError(f"{name} must be finite real numbers, not booleans")
        if not torch.isfinite(shift_px).all():
            raise ValueError(f"{name} must be finite")
        try:
            bcast = torch.broadcast_shapes(shift_px.shape, batch_shape)
        except RuntimeError as exc:
            raise ValueError(
                f"{name} shape {tuple(shift_px.shape)} is not broadcastable to OTF batch shape {tuple(batch_shape)}"
            ) from exc
        if bcast != batch_shape:
            raise ValueError(
                f"{name} shape {tuple(shift_px.shape)} must broadcast into OTF batch shape {tuple(batch_shape)}"
            )
        return shift_px
    return _validate_finite_float(shift_px, name)


def _validate_precomputed_dtft_pair(
    c_mat: torch.Tensor,
    s_mat: torch.Tensor,
    *,
    stamp_len: int,
    lag_len: int,
    batch_shape: torch.Size,
    name: str,
) -> None:
    if c_mat.shape != s_mat.shape or c_mat.ndim < 2 or c_mat.shape[-2:] != (stamp_len, lag_len):
        raise ValueError(
            f"cos_{name}/sin_{name} must have shape [..., {stamp_len}, {lag_len}], "
            f"got {tuple(c_mat.shape)} and {tuple(s_mat.shape)}"
        )
    if c_mat.ndim > 2:
        try:
            bcast = torch.broadcast_shapes(c_mat.shape[:-2], batch_shape)
        except RuntimeError as exc:
            raise ValueError(
                f"cos_{name}/sin_{name} batch shape {tuple(c_mat.shape[:-2])} does not broadcast to {tuple(batch_shape)}"
            ) from exc
        if bcast != batch_shape:
            raise ValueError(
                f"cos_{name}/sin_{name} batch shape {tuple(c_mat.shape[:-2])} must broadcast into {tuple(batch_shape)}"
            )


def separable_matrix_dtft(
    otf: torch.Tensor,
    stamp: int | tuple[int, int],
    ref_fft_size: int,
    gamma: float = 1.0,
    *,
    shift_y_px: float | torch.Tensor = 0.0,
    shift_x_px: float | torch.Tensor = 0.0,
    pixel_integration: bool = False,
    cos_y: torch.Tensor | None = None,
    sin_y: torch.Tensor | None = None,
    cos_x: torch.Tensor | None = None,
    sin_x: torch.Tensor | None = None,
) -> torch.Tensor:
    """Project pupil-lag OTF ``R_total = A + i B`` onto focal stamp via IEEE FP32 separable Matrix DTFT.

    Computes:
    ``(gamma^2 / ref_fft_size^2) * ((C_y @ A + S_y @ B) @ C_x^T + (C_y @ B - S_y @ A) @ S_x^T)``
    followed by ``.clamp_min(0.0)``, disabling AMP autocast and enforcing forward+backward 24-bit
    IEEE FP32 GEMMs.
    """
    if otf.ndim < 2:
        raise ValueError(f"Expected otf with shape [..., 2*H_p - 1, 2*W_p - 1], got {tuple(otf.shape)}")
    l_y, l_x = int(otf.shape[-2]), int(otf.shape[-1])
    if l_y % 2 == 0 or l_x % 2 == 0:
        raise ValueError(f"OTF lag dimensions must be odd (2*H_p - 1, 2*W_p - 1), got {(l_y, l_x)}")
    batch_shape = otf.shape[:-2]

    if isinstance(stamp, tuple):
        if len(stamp) != 2:
            raise ValueError(f"stamp tuple must have length 2, got {stamp!r}")
        stamp_y = _validate_positive_int(stamp[0], "stamp[0]")
        stamp_x = _validate_positive_int(stamp[1], "stamp[1]")
    else:
        stamp_y = _validate_positive_int(stamp, "stamp")
        stamp_x = stamp_y

    n_ref = _validate_positive_int(ref_fft_size, "ref_fft_size")
    gamma_val = _validate_positive_float(gamma, "gamma")
    shift_y_val = _validate_shift_arg(shift_y_px, "shift_y_px", batch_shape)
    shift_x_val = _validate_shift_arg(shift_x_px, "shift_x_px", batch_shape)
    px_integ = _validate_bool(pixel_integration, "pixel_integration")

    if (cos_y is None) != (sin_y is None):
        raise ValueError("Provide both cos_y and sin_y or neither")
    if (cos_x is None) != (sin_x is None):
        raise ValueError("Provide both cos_x and sin_x or neither")

    with _optical_autocast_disabled(otf.device):
        wants_f64 = otf.dtype in (torch.float64, torch.complex128) and otf.device.type != "mps"
        real_dtype = torch.float64 if wants_f64 else torch.float32

        if otf.is_complex():
            a_mat = otf.real.to(dtype=real_dtype)
            b_mat = otf.imag.to(dtype=real_dtype)
        else:
            a_mat = otf.to(dtype=real_dtype)
            b_mat = None

        if cos_y is None or sin_y is None:
            c_y, s_y = build_dtft_matrices(
                l_y,
                stamp_y,
                n_ref,
                gamma=gamma_val,
                shift_px=shift_y_val,
                pixel_integration=px_integ,
                device=otf.device,
                dtype=real_dtype,
            )
        else:
            c_y = _safe_to(cos_y, device=otf.device, dtype=real_dtype)
            s_y = _safe_to(sin_y, device=otf.device, dtype=real_dtype)
            _validate_precomputed_dtft_pair(
                c_y, s_y, stamp_len=stamp_y, lag_len=l_y, batch_shape=batch_shape, name="y"
            )

        if cos_x is None or sin_x is None:
            can_reuse = (
                cos_y is None
                and l_x == l_y
                and stamp_x == stamp_y
                and not torch.is_tensor(shift_y_val)
                and not torch.is_tensor(shift_x_val)
                and shift_x_val == shift_y_val
            )
            if can_reuse:
                c_x, s_x = c_y, s_y
            else:
                c_x, s_x = build_dtft_matrices(
                    l_x,
                    stamp_x,
                    n_ref,
                    gamma=gamma_val,
                    shift_px=shift_x_val,
                    pixel_integration=px_integ,
                    device=otf.device,
                    dtype=real_dtype,
                )
        else:
            c_x = _safe_to(cos_x, device=otf.device, dtype=real_dtype)
            s_x = _safe_to(sin_x, device=otf.device, dtype=real_dtype)
            _validate_precomputed_dtft_pair(
                c_x, s_x, stamp_len=stamp_x, lag_len=l_x, batch_shape=batch_shape, name="x"
            )

        jacobian = (gamma_val * gamma_val) / float(n_ref * n_ref)
        c_xt = c_x.transpose(-2, -1)
        s_xt = s_x.transpose(-2, -1)
        if b_mat is None:
            raw = _ieee_fp32_matmul(_ieee_fp32_matmul(c_y, a_mat), c_xt) - _ieee_fp32_matmul(
                _ieee_fp32_matmul(s_y, a_mat), s_xt
            )
        else:
            re_y = _ieee_fp32_matmul(c_y, a_mat) + _ieee_fp32_matmul(s_y, b_mat)
            im_y = _ieee_fp32_matmul(c_y, b_mat) - _ieee_fp32_matmul(s_y, a_mat)
            raw = _ieee_fp32_matmul(re_y, c_xt) + _ieee_fp32_matmul(im_y, s_xt)
        return (jacobian * raw).clamp_min(0.0)


def integrated_polychromatic_on_axis_psf(
    phase_j: torch.Tensor,
    pupil: torch.Tensor,
    spectral_filter: SpectralFilter,
    cfg: Any,
    *,
    use_chebyshev: bool = False,
    slice_chunk: int = 32,
) -> torch.Tensor:
    """Propagate ``[B, T, H_p, W_p]`` J-band phase across 1D ``spectral_filter`` (``D_sigma2 = 0``).

    Returns ``[B, stamp, stamp]`` on the resolved detector pixel grid. When ``use_chebyshev=True``,
    evaluates ``O(P)`` de-tilted Chebyshev coherent OTF nodes paired with chunk-batched projected
    ``O(Q)`` Chebyshev PSF-node quadrature (exact ``M`` slices when ``M <= Q``). When
    ``use_chebyshev=False``, evaluates all ``M`` exact wavelengths in vectorized ``slice_chunk``
    batches with zero Chebyshev OTF or PSF approximation.
    """
    if not isinstance(spectral_filter, SpectralFilter):
        raise TypeError(f"Expected a SpectralFilter instance, got {type(spectral_filter).__name__}")
    _validate_pupil(pupil)
    if phase_j.ndim != 4 or phase_j.shape[-2:] != pupil.shape or phase_j.shape[0] < 1 or phase_j.shape[1] < 1:
        raise ValueError("Expected a nonempty [B, T, H_p, W_p] phase window on the calibrated pupil grid")
    use_cheb = _validate_bool(use_chebyshev, "use_chebyshev")
    step = _validate_positive_int(slice_chunk, "slice_chunk")

    b_size, _, h_p, w_p = phase_j.shape
    ref_fft_size = _validate_positive_int(cfg.fft_size, "cfg.fft_size")
    stamp = _validate_positive_int(cfg.stamp, "cfg.stamp")
    ref_nm = _validate_positive_float(cfg.ref_nm, "cfg.ref_nm")
    frame_chunk = _validate_positive_int(cfg.frame_chunk, "cfg.frame_chunk")
    if ref_fft_size < max(h_p, w_p):
        raise ValueError("FFT grid must contain the full pupil")

    n_fft_otf = max(ref_fft_size, 2 * h_p, 2 * w_p) if ref_fft_size < max(2 * h_p - 1, 2 * w_p - 1) else ref_fft_size
    pupil_px = max(h_p, w_p)

    with _optical_autocast_disabled(phase_j.device):
        real_dtype = (
            torch.float64
            if (phase_j.dtype == torch.float64 and phase_j.device.type != "mps")
            else torch.float32
        )
        sf = spectral_filter.to(device=phase_j.device, dtype=real_dtype)
        wl_cpu = sf._wavelengths_nm_f64

        if use_cheb and sf.num_wavelengths > 3:
            keep_c128 = (real_dtype == torch.float32) and (
                phase_j.device.type != "mps" or not phase_j.requires_grad
            )
            r_nodes, interp_mat, g_bar_y, g_bar_x = de_tilted_chebyshev_coherent_otf(
                phase_j,
                pupil,
                wl_cpu,
                ref_nm=ref_nm,
                n_fft=n_fft_otf,
                frame_chunk=frame_chunk,
                validate_pupil=False,
                return_nodes=True,
                _keep_c128=keep_c128,
            )
            return synthesize_polychromatic_psf_from_otf_nodes(
                r_nodes,
                interp_mat,
                sf,
                stamp=stamp,
                ref_fft_size=ref_fft_size,
                pupil_diameter_px=pupil_px,
                ref_nm=ref_nm,
                g_bar_y=g_bar_y,
                g_bar_x=g_bar_x,
                slice_chunk=step,
                dtft_dtype=real_dtype,
                dtft_device=phase_j.device,
            )

        gammas_cpu = sf._zoom_factors_for_wavelengths(
            wl_cpu,
            pupil_diameter_px=pupil_px,
            fft_size=ref_fft_size,
        )
        dar_y_cpu, dar_x_cpu = sf._dar_shifts_for_wavelengths(
            wl_cpu,
            pupil_diameter_px=pupil_px,
            fft_size=ref_fft_size,
        )
        px_integ = sf.pixel_integration
        m_count = sf.num_wavelengths
        l_y, l_x = 2 * h_p - 1, 2 * w_p - 1
        eff_chunk = max(1, min(step, 16_777_216 // max(1, b_size * l_y * l_x)))
        out = phase_j.new_zeros((b_size, stamp, stamp), dtype=real_dtype)

        for s0 in range(0, m_count, eff_chunk):
            s1 = min(s0 + eff_chunk, m_count)
            c_len = s1 - s0
            r_coh_c = coherent_pupil_lag_otf(
                phase_j,
                pupil,
                wl_cpu[s0:s1],
                ref_nm=ref_nm,
                n_fft=n_fft_otf,
                frame_chunk=frame_chunk,
                validate_pupil=False,
            )
            psf_c = batched_separable_matrix_dtft(
                r_coh_c,
                stamp,
                ref_fft_size,
                gammas_cpu[s0:s1],
                shift_y_px=dar_y_cpu[s0:s1],
                shift_x_px=dar_x_cpu[s0:s1],
                pixel_integration=px_integ,
                _validate=False,
            )
            w_c = sf.weights[s0:s1].view(1, c_len, 1, 1)
            out = out + (w_c * psf_c).sum(dim=1)
        return out.clamp_min(0.0)


class PolychromaticMeanOTFAccumulator:
    """Linear frame-weighted Chebyshev coherent-OTF / focal-power accumulator for polychromatic Mean-PSF synthesis.

    Accumulates frame-weighted focal power ``sum_{w,t} |FFT2(pupil * exp(i * s_p * phi_{w,t}))|^2``
    in ``float64`` across per-filter Chebyshev wavelength nodes
    ``P_F = min(M_F, max(16, ceil(4 + 35 * delta_s_F)))`` while keeping tip/tilt inside the complex
    coherent OTF so both Chebyshev interpolation and ``separable_matrix_dtft`` are strictly
    window-invariant linear operators. After optional DDP ``all_reduce_``, runs a single
    ``fftshift(ifft2(...))`` per node to obtain dataset-mean OTF nodes ``R_bar_coh`` (cast to
    ``torch.complex64`` for consistent 24-bit IEEE ``float32`` MFT GEMMs across ``cpu``/``mps``/``cuda``)
    and synthesizes all filters in one chunk-batched ``separable_matrix_dtft`` pass accumulated in
    ``float64``.
    """

    def __init__(
        self,
        pupil: torch.Tensor,
        filters: Sequence[SpectralFilter],
        *,
        ref_nm: float = 1250.0,
        fft_size: int = 512,
        stamp: int = 128,
        frame_chunk: int = 4,
        node_chunk: int = 8,
        device: str | torch.device | None = None,
    ) -> None:
        _validate_pupil(pupil)
        if not filters:
            raise ValueError("Supply at least one SpectralFilter to PolychromaticMeanOTFAccumulator")
        for filt in filters:
            if not isinstance(filt, SpectralFilter):
                raise TypeError(f"Expected SpectralFilter instances, got {type(filt).__name__}")

        self.ref_nm = _validate_positive_float(ref_nm, "ref_nm")
        self.fft_size = _validate_positive_int(fft_size, "fft_size")
        self.stamp = _validate_positive_int(stamp, "stamp")
        self.frame_chunk = _validate_positive_int(frame_chunk, "frame_chunk")
        self.node_chunk = _validate_positive_int(node_chunk, "node_chunk")

        h_p, w_p = int(pupil.shape[0]), int(pupil.shape[1])
        if self.fft_size < max(h_p, w_p):
            raise ValueError("fft_size must contain the full pupil")
        self.pupil_shape: tuple[int, int] = (h_p, w_p)
        self.n_fft_otf: int = (
            max(self.fft_size, 2 * h_p, 2 * w_p)
            if self.fft_size < max(2 * h_p - 1, 2 * w_p - 1)
            else self.fft_size
        )

        self.device = pupil.device if device is None else torch.device(device)
        self.accum_device = torch.device("cpu") if self.device.type == "mps" else self.device
        # Split dtype/device casts to avoid MPS float64 conversion errors in either direction.
        self.pupil_fp32 = pupil.detach().to(dtype=torch.float32).to(device=self.device)
        pupil_f64_cpu = pupil.detach().to(device="cpu").to(dtype=torch.float64)
        self.pupil_energy_f64 = float(pupil_f64_cpu.square().sum().item())

        self._filters: tuple[SpectralFilter, ...] = tuple(filters)
        self._filter_plans: list[tuple[SpectralFilter, slice, torch.Tensor, torch.Tensor]] = []
        all_scales: list[float] = []
        nodes_per_filter: list[int] = []

        offset = 0
        for filt in self._filters:
            wl_f64 = filt._wavelengths_nm_f64
            m_f = int(wl_f64.shape[0])
            s_m_f64 = self.ref_nm / wl_f64
            delta_s = float((s_m_f64.max() - s_m_f64.min()).item())
            p_f = min(m_f, max(16, int(math.ceil(4.0 + 35.0 * delta_s))))
            if delta_s <= 1e-12 or p_f >= m_f:
                lam_nodes_f64 = wl_f64.clone()
                interp_f64 = torch.eye(m_f, dtype=torch.float64)
                p_f = m_f
            else:
                s_nodes_f64, interp_f64 = _chebyshev_nodes_and_interp_matrix(s_m_f64, p_f)
                lam_nodes_f64 = self.ref_nm / s_nodes_f64

            node_slice = slice(offset, offset + p_f)
            self._filter_plans.append((filt, node_slice, lam_nodes_f64, interp_f64))
            all_scales.extend(self.ref_nm / float(lam) for lam in lam_nodes_f64.tolist())
            nodes_per_filter.append(p_f)
            offset += p_f

        self._node_scales: tuple[float, ...] = tuple(all_scales)
        self._node_scales_t = torch.tensor(all_scales, dtype=torch.float32, device=self.device)
        self._nodes_per_filter: tuple[int, ...] = tuple(nodes_per_filter)
        self.power_sum = torch.zeros(
            (offset, self.n_fft_otf, self.n_fft_otf),
            device=self.accum_device,
            dtype=torch.float64,
        )
        self.total_frames: int = 0

    @property
    def num_nodes(self) -> int:
        return len(self._node_scales)

    @property
    def nodes_per_filter(self) -> tuple[int, ...]:
        return self._nodes_per_filter

    def add_phase_window(self, phase_ref: torch.Tensor) -> None:
        """Accumulate a ``[T, H_p, W_p]`` or ``[B, T, H_p, W_p]`` phase window (``ref_nm`` radians)."""
        if phase_ref.ndim == 4:
            if phase_ref.shape[0] < 1 or phase_ref.shape[1] < 1:
                raise ValueError(f"Expected nonempty phase_ref, got shape {tuple(phase_ref.shape)}")
            phase_3d = phase_ref.reshape(-1, phase_ref.shape[-2], phase_ref.shape[-1])
        elif phase_ref.ndim == 3:
            if phase_ref.shape[0] < 1:
                raise ValueError(f"Expected nonempty phase_ref, got shape {tuple(phase_ref.shape)}")
            phase_3d = phase_ref
        else:
            raise ValueError(
                f"Expected phase_ref shaped [T, {self.pupil_shape[0]}, {self.pupil_shape[1]}] or "
                f"[B, T, {self.pupil_shape[0]}, {self.pupil_shape[1]}], got {tuple(phase_ref.shape)}"
            )
        if tuple(phase_3d.shape[-2:]) != self.pupil_shape:
            raise ValueError(
                f"Expected phase_ref spatial shape {self.pupil_shape}, got {tuple(phase_3d.shape[-2:])}"
            )

        t_frames = int(phase_3d.shape[0])
        p_tot = len(self._node_scales)
        non_blocking = self.device.type == "cuda"
        with torch.no_grad(), _optical_autocast_disabled(self.device):
            # Narrow to float32 before moving to self.device (MPS rejects float64 transfer).
            phase_dev = phase_3d.detach().to(dtype=torch.float32).to(
                device=self.device, non_blocking=non_blocking
            )
            if not bool(torch.isfinite(phase_dev).all().item()):
                raise ValueError("phase_ref contains non-finite values")
            chunks = phase_dev.split(self.frame_chunk, dim=0)
            is_mps = self.device.type == "mps"
            for n0 in range(0, p_tot, self.node_chunk):
                n1 = min(n0 + self.node_chunk, p_tot)
                scales_c = self._node_scales_t[n0:n1, None, None, None]
                if is_mps:
                    win_power = torch.zeros(
                        (n1 - n0, self.n_fft_otf, self.n_fft_otf),
                        device=self.device,
                        dtype=torch.float32,
                    )
                    for chunk in chunks:
                        win_power = win_power + _coherent_chunk_power_sum(
                            chunk.unsqueeze(0), self.pupil_fp32, scales_c, self.n_fft_otf, torch.float32
                        )
                    self.power_sum[n0:n1].add_(win_power.to(device="cpu").to(dtype=torch.float64))
                else:
                    acc_slice = self.power_sum[n0:n1]
                    for chunk in chunks:
                        chunk_power = _coherent_chunk_power_sum(
                            chunk.unsqueeze(0), self.pupil_fp32, scales_c, self.n_fft_otf, torch.float32
                        )
                        acc_slice.add_(chunk_power.to(dtype=torch.float64))
        self.total_frames += t_frames

    def all_reduce_(self, group: Any = None) -> None:
        """Sum accumulated focal power and total frame counts across all initialized DDP ranks."""
        if not (dist.is_available() and dist.is_initialized()):
            return
        reduce_dev = self.device if self.device.type == "cuda" else torch.device("cpu")
        if self.power_sum.device == reduce_dev:
            p_buf = self.power_sum
        else:
            p_buf = self.power_sum.to(device=reduce_dev)
        cnt_t = torch.tensor([self.total_frames], device=reduce_dev, dtype=torch.int64)
        dist.all_reduce(p_buf, op=dist.ReduceOp.SUM, group=group)
        dist.all_reduce(cnt_t, op=dist.ReduceOp.SUM, group=group)
        if p_buf is not self.power_sum:
            self.power_sum.copy_(p_buf.to(device=self.accum_device))
        self.total_frames = int(cnt_t.item())

    def _mean_otf_nodes_c128(self) -> list[torch.Tensor]:
        """Compute per-filter dataset-mean coherent OTF nodes ``R_bar_coh`` (``complex128`` on ``self.accum_device``)."""
        if self.total_frames <= 0:
            raise ValueError("Cannot compute mean OTF nodes from zero accumulated frames")
        h_p, w_p = self.pupil_shape
        c_y = self.n_fft_otf // 2
        c_x = self.n_fft_otf // 2
        row_slice = slice(c_y - (h_p - 1), c_y + h_p)
        col_slice = slice(c_x - (w_p - 1), c_x + w_p)
        denom = float(self.total_frames) * self.pupil_energy_f64

        per_filter_nodes: list[torch.Tensor] = []
        with torch.no_grad(), _optical_autocast_disabled(self.device):
            for _filt, node_slice, _lam_nodes, _interp in self._filter_plans:
                power_mean = self.power_sum[node_slice] / denom
                r_full = torch.fft.fftshift(torch.fft.ifft2(power_mean, dim=(-2, -1)), dim=(-2, -1))
                per_filter_nodes.append(r_full[:, row_slice, col_slice])
        return per_filter_nodes

    def mean_otf_nodes(self) -> list[torch.Tensor]:
        """Compute per-filter dataset-mean coherent OTF nodes ``R_bar_coh`` (``complex64`` on ``self.device``)."""
        return [
            # Explicitly cast to complex64 BEFORE moving to self.device (MPS forbids complex128).
            r_crop.to(dtype=torch.complex64).to(device=self.device)
            for r_crop in self._mean_otf_nodes_c128()
        ]

    def synthesize_mean_psfs(self, *, slice_chunk: int = 32) -> torch.Tensor:
        """Synthesize ``[N_filt, stamp, stamp]`` dataset-mean polychromatic PSFs in IEEE ``float64``."""
        step = _validate_positive_int(slice_chunk, "slice_chunk")
        per_filter_nodes = self._mean_otf_nodes_c128()
        h_p, w_p = self.pupil_shape
        pupil_px = max(h_p, w_p)

        stamps_out: list[torch.Tensor] = []
        with torch.no_grad(), _optical_autocast_disabled(self.device):
            for (filt, _node_slice, _lam_nodes, interp_f64), r_nodes_f in zip(
                self._filter_plans, per_filter_nodes
            ):
                psf_f64 = synthesize_polychromatic_psf_from_otf_nodes(
                    r_nodes_f,
                    interp_f64,
                    filt,
                    stamp=self.stamp,
                    ref_fft_size=self.fft_size,
                    pupil_diameter_px=pupil_px,
                    ref_nm=self.ref_nm,
                    slice_chunk=step,
                    dtft_dtype=torch.float32,
                    dtft_device=self.device,
                    accum_dtype=torch.float64,
                    accum_device=self.accum_device,
                )
                stamps_out.append(psf_f64)

        return torch.stack(stamps_out, dim=0)


__all__ = [
    "IRCS_20MAS_PIXEL_SCALE_MAS",
    "IRCS_52MAS_PIXEL_SCALE_MAS",
    "PolychromaticMeanOTFAccumulator",
    "SpectralFilter",
    "all_anisotropic_hann_psd_from_logits",
    "all_anisotropic_uncertainty_logit_dim",
    "all_anisotropic_uncertainty_structure_function_from_logits",
    "analytical_pixel_scale_mas",
    "batched_separable_matrix_dtft",
    "build_batched_dtft_matrices",
    "build_compact_hann_psd_templates",
    "build_dtft_matrices",
    "build_dyadic_octave_hann_psd_templates",
    "canonical_h_filter",
    "canonical_j_filter",
    "canonical_ks_filter",
    "chebyshev_psf_quadrature",
    "cholesky_tip_tilt_structure_function",
    "coherent_pupil_lag_otf",
    "compact_hann_psd_from_logits",
    "de_tilted_chebyshev_coherent_otf",
    "fit_exposure_mean_tilt",
    "integrated_polychromatic_on_axis_psf",
    "interpolate_chebyshev_otf_slice",
    "ircs_h_filter",
    "ircs_j_filter",
    "ircs_kp_filter",
    "maunakea_ciddor_refractivity",
    "psd_to_structure_function",
    "separable_matrix_dtft",
    "synthesize_polychromatic_psf_from_otf_nodes",
    "uncertainty_logit_dim",
    "uncertainty_pupil_lag_otf",
    "uncertainty_structure_function_from_logits",
]
