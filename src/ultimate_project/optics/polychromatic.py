"""Polychromatic filter throughput integration and IEEE FP32 Separable Matrix DTFT optics."""

from __future__ import annotations

from contextlib import contextmanager
import math
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn.functional as F

from ultimate_project.optics.pupil import SUBARU_DIAMETER_M

_RAD_TO_MAS: float = 180.0 * 3600.0 * 1000.0 / math.pi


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


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    out = int(value)
    if out < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return out


def _validate_pupil(pupil: torch.Tensor) -> None:
    if pupil.ndim != 2 or not pupil.isfinite().all() or (pupil < 0).any() or not (pupil > 0).any():
        raise ValueError("Supply a finite nonnegative 2D amplitude calibration with illuminated pixels")


@contextmanager
def _optical_autocast_disabled(device: torch.device) -> Iterator[None]:
    """Disable AMP autocast on the given device type for full-precision optical math."""
    device_type = device.type if device.type in ("cpu", "cuda", "mps") else "cpu"
    with torch.amp.autocast(device_type, enabled=False):
        yield


@contextmanager
def _ieee_fp32_matmul_context() -> Iterator[None]:
    """Force full 24-bit IEEE FP32 matmuls on CUDA Tensor Cores (disabling TF32)."""
    has_cuda_matmul = hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul")
    if not has_cuda_matmul:
        yield
        return
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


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


def _resample_flux_preserving(
    wavelengths_nm: torch.Tensor,
    throughput: torch.Tensor,
    num_slices: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Flux-preserving piecewise-linear resampling of ``(wavelengths_nm [M], throughput [..., M])`` to ``K`` slices.

    Computes exact analytical integrals of the piecewise-linear curve ``T(lambda)`` over ``K`` uniform
    bins spanning ``[lambda_0, lambda_{M-1}]``, placing each slice at the mean-curve flux centroid inside
    its bin. Preserves the composite trapezoidal integral identically for every star and produces
    strictly increasing wavelengths.
    """
    wl = wavelengths_nm.to(device="cpu", dtype=torch.float64)
    tr = throughput.to(device="cpu", dtype=torch.float64)
    lead_shape = tr.shape[:-1]
    tr_2d = tr.reshape(-1, wl.shape[0])  # [S, M]
    mean_tr = tr_2d.mean(dim=0)  # [M]

    if num_slices == 1:
        widths = _trapezoidal_widths(wl)
        raw = tr_2d * widths[None, :]
        totals = raw.sum(dim=-1, keepdim=True)
        norm_w = raw / totals
        mean_w = norm_w.mean(dim=0)
        lam_eff = (mean_w * wl).sum().reshape(1)
        span = wl[-1] - wl[0]
        avg_tr = (totals / span) if span.item() > 0.0 else tr_2d.mean(dim=-1, keepdim=True)
        out_weights = torch.ones((*lead_shape, 1), dtype=torch.float64)
        return lam_eff, avg_tr.reshape(*lead_shape, 1), out_weights

    edges = torch.linspace(wl[0].item(), wl[-1].item(), num_slices + 1, dtype=torch.float64)

    def _interp_at(x_vals: torch.Tensor) -> torch.Tensor:
        # Linear interpolation of tr_2d [S, M] at sorted x_vals [P] in [wl[0], wl[-1]].
        idx = torch.searchsorted(wl, x_vals, right=True) - 1
        idx = idx.clamp(0, wl.shape[0] - 2)
        x0 = wl[idx]
        x1 = wl[idx + 1]
        alpha = ((x_vals - x0) / (x1 - x0)).clamp(0.0, 1.0)
        y0 = tr_2d[:, idx]
        y1 = tr_2d[:, idx + 1]
        return y0 + (y1 - y0) * alpha[None, :]

    def _interp_mean_at(x_vals: torch.Tensor) -> torch.Tensor:
        idx = torch.searchsorted(wl, x_vals, right=True) - 1
        idx = idx.clamp(0, wl.shape[0] - 2)
        x0 = wl[idx]
        x1 = wl[idx + 1]
        alpha = ((x_vals - x0) / (x1 - x0)).clamp(0.0, 1.0)
        return mean_tr[idx] + (mean_tr[idx + 1] - mean_tr[idx]) * alpha

    new_wl = torch.empty((num_slices,), dtype=torch.float64)
    bin_flux = torch.empty((tr_2d.shape[0], num_slices), dtype=torch.float64)
    bin_avg_tr = torch.empty((tr_2d.shape[0], num_slices), dtype=torch.float64)

    for k in range(num_slices):
        lo = edges[k]
        hi = edges[k + 1]
        interior = wl[(wl > lo) & (wl < hi)]
        knots = torch.cat([lo.reshape(1), interior, hi.reshape(1)])
        dx = knots[1:] - knots[:-1]  # [P-1]

        y = _interp_at(knots)  # [S, P]
        seg_flux = 0.5 * (y[:, :-1] + y[:, 1:]) * dx[None, :]  # [S, P-1]
        flux_k = seg_flux.sum(dim=-1)  # [S]
        bin_flux[:, k] = flux_k
        bin_avg_tr[:, k] = flux_k / (hi - lo)

        ym = _interp_mean_at(knots)  # [P]
        x0 = knots[:-1]
        x1 = knots[1:]
        m0 = (0.5 * (ym[:-1] + ym[1:]) * dx).sum()
        m1 = ((dx / 6.0) * (ym[:-1] * (2.0 * x0 + x1) + ym[1:] * (x0 + 2.0 * x1))).sum()
        if m0.item() > 0.0:
            new_wl[k] = m1 / m0
        else:
            new_wl[k] = 0.5 * (lo + hi)

    total_flux = bin_flux.sum(dim=-1, keepdim=True)
    if not (total_flux > 0.0).all():
        raise ValueError("Every star/query must have strictly positive integrated filter throughput")
    weights = bin_flux / total_flux
    return new_wl, bin_avg_tr.reshape(*lead_shape, num_slices), weights.reshape(*lead_shape, num_slices)


class SpectralFilter:
    """User-supplied polychromatic filter throughput curve ``(wavelengths_nm, throughput)``.

    Supports shared instrument filters shaped ``[N]`` or per-star ``SED * Filter`` curves shaped
    ``[B, Q, N]``. By default (``max_wavelengths=None``), zero-throughput padding bins (zero across
    all stars) are dropped without resampling the active slices, and normalized trapezoidal
    integration weights ``w_m = (T_m * d_lambda_m) / sum_j (T_j * d_lambda_j)`` are computed.
    """

    def __init__(
        self,
        wavelengths_nm: Any,
        throughput: Any,
        *,
        pixel_scale_mas: float | None = None,
        max_wavelengths: int | None = None,
        diameter_m: float = SUBARU_DIAMETER_M,
        pixel_integration: bool = False,
        name: str | None = None,
    ) -> None:
        if _contains_bool(wavelengths_nm):
            raise ValueError("wavelengths_nm must contain finite positive numeric values, not booleans")
        if _contains_bool(throughput):
            raise ValueError("throughput must contain finite nonnegative numeric values, not booleans")

        diam_m = _validate_positive_float(diameter_m, "diameter_m")
        px_scale = None if pixel_scale_mas is None else _validate_positive_float(pixel_scale_mas, "pixel_scale_mas")
        max_wl = None if max_wavelengths is None else _validate_positive_int(max_wavelengths, "max_wavelengths")
        px_integ = _validate_bool(pixel_integration, "pixel_integration")

        wl_raw = wavelengths_nm if torch.is_tensor(wavelengths_nm) else torch.as_tensor(wavelengths_nm)
        tr_raw = throughput if torch.is_tensor(throughput) else torch.as_tensor(throughput)

        if wl_raw.ndim != 1 or wl_raw.shape[0] < 1:
            raise ValueError(f"wavelengths_nm must be a non-empty 1D array [N], got shape {tuple(wl_raw.shape)}")
        if tr_raw.ndim not in (1, 3):
            raise ValueError(
                f"throughput must have shape [N] or [B, Q, N], got shape {tuple(tr_raw.shape)}"
            )
        if tr_raw.shape[-1] != wl_raw.shape[0]:
            raise ValueError(
                f"throughput last dimension ({tr_raw.shape[-1]}) must match wavelengths_nm ({wl_raw.shape[0]})"
            )
        if tr_raw.ndim == 3 and (tr_raw.shape[0] < 1 or tr_raw.shape[1] < 1):
            raise ValueError(f"Per-star throughput [B, Q, N] must have B >= 1 and Q >= 1, got {tuple(tr_raw.shape)}")

        target_device = tr_raw.device if torch.is_tensor(throughput) else wl_raw.device
        wants_f64 = wl_raw.dtype == torch.float64 or tr_raw.dtype == torch.float64
        target_dtype = torch.float64 if (wants_f64 and target_device.type != "mps") else torch.float32

        wl_cpu = wl_raw.detach().to(device="cpu", dtype=torch.float64)
        tr_cpu = tr_raw.detach().to(device="cpu", dtype=torch.float64)

        if not torch.isfinite(wl_cpu).all() or (wl_cpu <= 0.0).any():
            raise ValueError("wavelengths_nm must be finite and strictly positive")
        if wl_cpu.shape[0] > 1 and not (wl_cpu[1:] > wl_cpu[:-1]).all():
            raise ValueError("wavelengths_nm must be strictly increasing without duplicates")
        if not torch.isfinite(tr_cpu).all() or (tr_cpu < 0.0).any():
            raise ValueError("throughput must be finite and nonnegative")

        active = (tr_cpu > 0.0) if tr_cpu.ndim == 1 else (tr_cpu > 0.0).any(dim=(0, 1))
        if not active.any():
            raise ValueError("throughput must have strictly positive integrated weight")

        wl_active_cpu = wl_cpu[active]
        tr_active_cpu = tr_cpu[..., active]
        m_active = wl_active_cpu.shape[0]

        if max_wl is not None and max_wl < m_active:
            # Verify every star has strictly positive integrated weight before resampling.
            pre_widths = _trapezoidal_widths(wl_active_cpu)
            pre_totals = (tr_active_cpu * pre_widths).sum(dim=-1)
            if not (pre_totals > 0.0).all():
                raise ValueError("Every star/query must have strictly positive integrated filter throughput")
            wl_out_cpu, tr_out_cpu, weights_cpu = _resample_flux_preserving(
                wl_active_cpu,
                tr_active_cpu,
                max_wl,
            )
            wl_tensor = wl_out_cpu.to(device=target_device, dtype=target_dtype)
            tr_tensor = tr_out_cpu.to(device=target_device, dtype=target_dtype)
            weights_tensor = weights_cpu.to(device=target_device, dtype=target_dtype)
            mean_weights_f64 = weights_cpu if weights_cpu.ndim == 1 else weights_cpu.mean(dim=(0, 1))
            lambda_eff = float(wl_out_cpu[0].item()) if wl_out_cpu.shape[0] == 1 else float(
                (mean_weights_f64 * wl_out_cpu).sum().item()
            )
        else:
            widths_cpu = _trapezoidal_widths(wl_active_cpu)
            raw_cpu = tr_active_cpu * widths_cpu
            totals_cpu = raw_cpu.sum(dim=-1, keepdim=True)
            if not (totals_cpu > 0.0).all():
                raise ValueError("Every star/query must have strictly positive integrated filter throughput")
            weights_cpu = raw_cpu / totals_cpu
            mean_weights_f64 = weights_cpu if weights_cpu.ndim == 1 else weights_cpu.mean(dim=(0, 1))
            lambda_eff = float(wl_active_cpu[0].item()) if m_active == 1 else float(
                (mean_weights_f64 * wl_active_cpu).sum().item()
            )
            wl_tensor = wl_active_cpu.to(device=target_device, dtype=target_dtype)
            if torch.is_tensor(throughput) and throughput.requires_grad:
                active_dev = active.to(device=target_device)
                tr_tensor = throughput.to(dtype=target_dtype)[..., active_dev]
                widths_dev = widths_cpu.to(device=target_device, dtype=target_dtype)
                raw_dev = tr_tensor * widths_dev
                weights_tensor = raw_dev / raw_dev.sum(dim=-1, keepdim=True)
            else:
                tr_tensor = tr_active_cpu.to(device=target_device, dtype=target_dtype)
                weights_tensor = weights_cpu.to(device=target_device, dtype=target_dtype)

        self._wavelengths_nm = wl_tensor
        self._throughput = tr_tensor
        self._weights = weights_tensor
        self._wavelengths_nm_f64 = wl_tensor.detach().to(device="cpu", dtype=torch.float64)
        self._effective_wavelength_nm = lambda_eff
        self._pixel_scale_mas = px_scale
        self._diameter_m = diam_m
        self._pixel_integration = px_integ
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
        obj._name = name
        return obj

    @classmethod
    def monochromatic(
        cls,
        wavelength_nm: float | torch.Tensor,
        *,
        pixel_scale_mas: float | None = None,
        diameter_m: float = SUBARU_DIAMETER_M,
        pixel_integration: bool = False,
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
        pixel_integration: bool = False,
        name: str | None = None,
    ) -> SpectralFilter:
        """Construct a ``SpectralFilter`` from ``(wavelengths_nm, throughput)`` arrays."""
        return cls(
            wavelengths_nm,
            throughput,
            pixel_scale_mas=pixel_scale_mas,
            max_wavelengths=max_wavelengths,
            diameter_m=diameter_m,
            pixel_integration=pixel_integration,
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
        pixel_integration: bool = False,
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
    def name(self) -> str | None:
        return self._name

    @property
    def num_wavelengths(self) -> int:
        return int(self._wavelengths_nm.shape[0])

    @property
    def is_per_query(self) -> bool:
        return self._weights.ndim == 3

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

    def zoom_factors(
        self,
        *,
        pupil_diameter_px: int = 256,
        fft_size: int = 512,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Compute dimensionless per-wavelength zoom ``gamma_m = resolved_mas / native_mas(lambda_m)``."""
        pup_px = _validate_positive_int(pupil_diameter_px, "pupil_diameter_px")
        n_fft = _validate_positive_int(fft_size, "fft_size")
        out_device = self._wavelengths_nm.device if device is None else torch.device(device)
        out_dtype = self._wavelengths_nm.dtype if dtype is None else dtype
        if out_device.type == "mps" and out_dtype == torch.float64:
            out_dtype = torch.float32

        if self.num_wavelengths == 1 and self._pixel_scale_mas is None:
            return torch.ones((1,), device=out_device, dtype=out_dtype)

        resolved_mas = self.resolve_pixel_scale_mas(pupil_diameter_px=pup_px, fft_size=n_fft)
        scale_coeff = (float(pup_px) / float(n_fft)) * (1e-9 / self._diameter_m) * _RAD_TO_MAS
        native_mas = self._wavelengths_nm_f64 * scale_coeff
        gamma = resolved_mas / native_mas
        return gamma.to(device=out_device, dtype=out_dtype)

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
            wavelengths_nm=self._wavelengths_nm.to(device=target_device, dtype=target_dtype),
            throughput=self._throughput.to(device=target_device, dtype=target_dtype),
            weights=self._weights.to(device=target_device, dtype=target_dtype),
            wavelengths_nm_f64=self._wavelengths_nm_f64,
            effective_wavelength_nm=self._effective_wavelength_nm,
            pixel_scale_mas=self._pixel_scale_mas,
            diameter_m=self._diameter_m,
            pixel_integration=self._pixel_integration,
            name=self._name,
        )

    def __repr__(self) -> str:
        return (
            f"SpectralFilter(name={self._name!r}, num_wavelengths={self.num_wavelengths}, "
            f"effective_wavelength_nm={self._effective_wavelength_nm:.2f}, "
            f"pixel_scale_mas={self._pixel_scale_mas!r}, pixel_integration={self._pixel_integration!r}, "
            f"per_query={self.is_per_query})"
        )


def canonical_j_filter(
    num_wavelengths: int = 11,
    *,
    pixel_scale_mas: float | None = None,
    diameter_m: float = SUBARU_DIAMETER_M,
    pixel_integration: bool = False,
) -> SpectralFilter:
    """Canonical broadband J-band top-hat filter (1170..1330 nm)."""
    return SpectralFilter.top_hat(
        1170.0,
        1330.0,
        num_wavelengths=num_wavelengths,
        pixel_scale_mas=pixel_scale_mas,
        diameter_m=diameter_m,
        pixel_integration=pixel_integration,
        name="J",
    )


def canonical_h_filter(
    num_wavelengths: int = 11,
    *,
    pixel_scale_mas: float | None = None,
    diameter_m: float = SUBARU_DIAMETER_M,
    pixel_integration: bool = False,
) -> SpectralFilter:
    """Canonical broadband H-band top-hat filter (1490..1780 nm)."""
    return SpectralFilter.top_hat(
        1490.0,
        1780.0,
        num_wavelengths=num_wavelengths,
        pixel_scale_mas=pixel_scale_mas,
        diameter_m=diameter_m,
        pixel_integration=pixel_integration,
        name="H",
    )


def canonical_ks_filter(
    num_wavelengths: int = 11,
    *,
    pixel_scale_mas: float | None = None,
    diameter_m: float = SUBARU_DIAMETER_M,
    pixel_integration: bool = False,
) -> SpectralFilter:
    """Canonical broadband Ks-band top-hat filter (1990..2310 nm)."""
    return SpectralFilter.top_hat(
        1990.0,
        2310.0,
        num_wavelengths=num_wavelengths,
        pixel_scale_mas=pixel_scale_mas,
        diameter_m=diameter_m,
        pixel_integration=pixel_integration,
        name="Ks",
    )


def coherent_pupil_lag_otf(
    phase_ref: torch.Tensor,
    pupil: torch.Tensor,
    wavelength_nm: float | torch.Tensor,
    *,
    ref_nm: float = 1250.0,
    n_fft: int | None = None,
    frame_chunk: int = 4,
    validate_pupil: bool = True,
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
            wl_cpu = wavelength_nm.detach().to(device="cpu", dtype=torch.float64)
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
        pupil_fp = pupil.to(device=phase_ref.device, dtype=real_dtype)
        pupil_energy = pupil_fp.square().sum()
        norm_denom = float(t_frames) * pupil_energy

        otfs: list[torch.Tensor] = []
        for lam in wl_list:
            scale = ref_val / lam
            power_sum = phase_ref.new_zeros((*batch_shape, n_pad, n_pad), dtype=real_dtype)
            for chunk in phase_ref.split(chunk_size, dim=-3):
                angle = chunk.to(real_dtype) * scale
                field = pupil_fp * torch.complex(angle.cos(), angle.sin())
                focal_x = torch.fft.fft(field, n=n_pad, dim=-1)
                focal = torch.fft.fft(focal_x, n=n_pad, dim=-2)
                power = focal.real.square() + focal.imag.square()
                power_sum = power_sum + power.sum(dim=-3)
            power_mean = power_sum / norm_denom
            r_full = torch.fft.fftshift(torch.fft.ifft2(power_mean), dim=(-2, -1))
            otfs.append(r_full[..., row_slice, col_slice])

    if is_multi_wl:
        return torch.stack(otfs, dim=-3)
    return otfs[0]


def fit_exposure_mean_tilt(
    phase_ref: torch.Tensor,
    pupil: torch.Tensor,
    *,
    validate_pupil: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit and remove the exposure-mean linear tip-tilt plane over illuminated pixels ``pupil > 0``.

    Fits ``g_bar_y * y + g_bar_x * x`` (in ``rad/px`` at ``ref_nm`` on centered pixel coordinates
    ``y = arange(H_p) - H_p / 2``, ``x = arange(W_p) - W_p / 2``) via exact demeaned 2x2
    least-squares projection of the exposure-mean phase across frames ``T``, returning
    ``(g_bar_y, g_bar_x, tilde_phi)`` where ``tilde_phi`` is masked to ``0`` outside ``pupil > 0``.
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

    h_p, w_p = int(pupil.shape[0]), int(pupil.shape[1])
    with _optical_autocast_disabled(phase_ref.device):
        real_dtype = (
            torch.float64
            if (phase_ref.dtype == torch.float64 and phase_ref.device.type != "mps")
            else torch.float32
        )
        mask_cpu = (pupil.detach().to(device="cpu") > 0)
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

        w_y = w_y_cpu.to(device=phase_ref.device, dtype=real_dtype)
        w_x = w_x_cpu.to(device=phase_ref.device, dtype=real_dtype)
        y_1d = y_1d_cpu.to(device=phase_ref.device, dtype=real_dtype)
        x_1d = x_1d_cpu.to(device=phase_ref.device, dtype=real_dtype)
        mask_dev = mask_cpu.to(device=phase_ref.device)

        phase_fp = phase_ref.to(dtype=real_dtype)
        phi_mean = phase_fp.mean(dim=-3)
        g_bar_y = (phi_mean * w_y).sum(dim=(-2, -1))
        g_bar_x = (phi_mean * w_x).sum(dim=(-2, -1))

        plane = g_bar_y[..., None, None, None] * y_1d[:, None] + g_bar_x[..., None, None, None] * x_1d[None, :]
        tilde_phi = torch.where(mask_dev, phase_fp - plane, torch.zeros_like(phase_fp))
        return g_bar_y, g_bar_x, tilde_phi


def _chebyshev_nodes_and_interp_matrix(
    s_query_f64: torch.Tensor,
    num_nodes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute first-kind Chebyshev nodes on ``[s_min, s_max]`` and exact ``[M, P]`` barycentric weights."""
    s_min = float(s_query_f64.min().item())
    s_max = float(s_query_f64.max().item())
    s_mid = 0.5 * (s_min + s_max)
    s_half = 0.5 * (s_max - s_min)

    p_idx = torch.arange(num_nodes, dtype=torch.float64)
    theta = math.pi * (2.0 * p_idx + 1.0) / (2.0 * float(num_nodes))
    u_nodes = -torch.cos(theta)  # strictly increasing in (-1, 1)
    w_bary = ((-1.0) ** (float(num_nodes - 1) - p_idx)) * torch.sin(theta)
    s_nodes = s_mid + s_half * u_nodes

    u_query = (s_query_f64 - s_mid) / s_half
    diff = u_query[:, None] - u_nodes[None, :]  # [M, P]
    interp = torch.zeros((s_query_f64.shape[0], num_nodes), dtype=torch.float64)
    for m in range(s_query_f64.shape[0]):
        j_near = int(torch.argmin(diff[m].abs()).item())
        if abs(float(diff[m, j_near].item())) <= 1e-14:
            interp[m, j_near] = 1.0
        else:
            terms = w_bary / diff[m]
            interp[m] = terms / terms.sum()
    return s_nodes, interp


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
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Synthesize multi-wavelength coherent OTF via De-Tilted Adaptive Chebyshev interpolation.

    Factorizes the exposure-mean pupil tip-tilt plane ``g_bar . r`` out of ``phase_ref`` so
    ``R_coh[ell; s_m] = exp(+i * s_m * (g_bar_y * ell_y + g_bar_x * ell_x)) * R_coh_tilde[ell; s_m]``
    with ``s_m = ref_nm / lambda_m``, evaluates ``R_coh_tilde`` at
    ``P = min(M, max(3, ceil(3 + 6 * delta_s * max(sigma_tilde, 0.5))))`` Chebyshev nodes using
    pruned 1D-2D FFTs (exact ``M``-slice evaluation when ``M <= 3``, ``P >= M``, or ``delta_s <= 1e-12``),
    interpolates via ``float64``-precomputed barycentric weights, and either restores exact linear tilt
    phase (``return_tilt=False``) or returns ``(R_coh_tilde, g_bar_y, g_bar_x)`` (``return_tilt=True``)
    so the caller can fold tilt separably into ``build_dtft_matrices``.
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
            wl_f64 = wavelengths_nm.detach().to(device="cpu", dtype=torch.float64)
            if not torch.isfinite(wl_f64).all() or (wl_f64 <= 0.0).any():
                raise ValueError("wavelengths_nm must be finite and positive")
        else:
            raise ValueError(
                f"wavelengths_nm must be a positive scalar or non-empty 1D tensor, got shape {tuple(wavelengths_nm.shape)}"
            )
    else:
        wl_f64 = torch.tensor([_validate_positive_float(wavelengths_nm, "wavelengths_nm")], dtype=torch.float64)

    m_wl = int(wl_f64.shape[0])
    t_frames = int(phase_ref.shape[-3])
    batch_shape = phase_ref.shape[:-3]

    with _optical_autocast_disabled(phase_ref.device):
        real_dtype = (
            torch.float64
            if (phase_ref.dtype == torch.float64 and phase_ref.device.type != "mps")
            else torch.float32
        )
        s_m_f64 = ref_val / wl_f64
        delta_s = float((s_m_f64.max() - s_m_f64.min()).item())

        if m_wl <= 3 or delta_s <= 1e-12:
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
        with torch.no_grad():
            mask_f = (pupil > 0).to(device=phase_ref.device, dtype=real_dtype)
            n_illum = mask_f.sum().clamp_min(1.0)
            mean_t = (tilde_phi * mask_f).sum(dim=(-2, -1), keepdim=True) / n_illum
            centered = (tilde_phi - mean_t) * mask_f
            var_exp = centered.square().sum(dim=(-3, -2, -1)) / (float(t_frames) * n_illum)
            sigma_tilde = float(var_exp.max().sqrt().item())

        p_nodes = min(m_wl, max(3, int(math.ceil(3.0 + 6.0 * delta_s * max(sigma_tilde, 0.5)))))
        if p_nodes >= m_wl:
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
        interp_mat = interp_f64.to(device=phase_ref.device, dtype=real_dtype)
        with _ieee_fp32_matmul_context():
            re_interp = torch.matmul(interp_mat, r_nodes.real.reshape(*batch_shape, p_nodes, l_y * l_x))
            im_interp = torch.matmul(interp_mat, r_nodes.imag.reshape(*batch_shape, p_nodes, l_y * l_x))
        r_tilde = torch.complex(
            re_interp.reshape(*batch_shape, m_wl, l_y, l_x),
            im_interp.reshape(*batch_shape, m_wl, l_y, l_x),
        )

        if ret_tilt:
            out_tilde = r_tilde if is_multi_wl else r_tilde[..., 0, :, :]
            return out_tilde, g_bar_y, g_bar_x

        trig_dtype = torch.float64 if phase_ref.device.type != "mps" else real_dtype
        s_dev = s_m_f64.to(device=phase_ref.device, dtype=trig_dtype)
        ell_y = torch.arange(l_y, device=phase_ref.device, dtype=trig_dtype) - float(h_p - 1)
        ell_x = torch.arange(l_x, device=phase_ref.device, dtype=trig_dtype) - float(w_p - 1)
        ang_y = s_dev[:, None] * g_bar_y.to(trig_dtype)[..., None, None] * ell_y[None, :]
        ang_x = s_dev[:, None] * g_bar_x.to(trig_dtype)[..., None, None] * ell_x[None, :]
        tilt_y = torch.complex(ang_y.cos().to(real_dtype), ang_y.sin().to(real_dtype))
        tilt_x = torch.complex(ang_x.cos().to(real_dtype), ang_x.sin().to(real_dtype))
        r_out = r_tilde * tilt_y[..., :, None] * tilt_x[..., None, :]
        return r_out if is_multi_wl else r_out[..., 0, :, :]


def build_polar_psd_templates(
    n_fft: int,
    num_rings: int = 6,
    *,
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct ``5 * R`` DFT-even Polar-Fourier PSD templates and a mean-normalized ``|kappa|^(-11/3)`` baseline.

    Parameters
    ----------
    n_fft:
        Square FFT grid size ``N`` (``N >= 2``).
    num_rings:
        Number of log-spaced Gaussian radial rings across ``0 < |kappa| <= N / 2`` (default ``6``).
    device:
        Target torch device.
    dtype:
        Target floating-point dtype (``float32`` or ``float64``; ``float32`` on MPS).

    Returns
    -------
    templates:
        ``[5 * num_rings, n_fft, n_fft]`` even-symmetric templates (``DC == 0``).
    baseline:
        ``[n_fft, n_fft]`` nonnegative mean-normalized ``|kappa|^(-11/3)`` baseline (``DC == 0``,
        ``baseline.mean() == 1.0``).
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

    # Build in float64 on CPU for exact trigonometric symmetry and MPS compatibility.
    freqs = torch.fft.fftfreq(n, dtype=torch.float64) * float(n)
    ky, kx = torch.meshgrid(freqs, freqs, indexing="ij")
    kr = torch.hypot(ky, kx)
    active = (kr > 0.0) & (kr <= 0.5 * float(n))
    phi = torch.atan2(ky, kx)

    harmonics = torch.stack(
        [
            torch.ones_like(phi),
            torch.cos(2.0 * phi),
            torch.sin(2.0 * phi),
            torch.cos(4.0 * phi),
            torch.sin(4.0 * phi),
        ],
        dim=0,
    )  # [5, N, N]

    max_log_k = math.log(max(0.5 * float(n), 1.0))
    if rings == 1:
        centers = torch.tensor([0.5 * max_log_k], dtype=torch.float64)
        sigma = max(0.5 * max_log_k, 0.5)
    else:
        centers = torch.linspace(0.0, max_log_k, rings, dtype=torch.float64)
        sigma = max(max_log_k / float(rings - 1), 0.25)

    log_k = torch.where(active, torch.log(kr.clamp_min(1.0)), torch.zeros_like(kr))
    mask_f = active.to(torch.float64)

    template_list: list[torch.Tensor] = []
    for r in range(rings):
        radial = torch.exp(-0.5 * ((log_k - centers[r]) / sigma).square()) * mask_f
        template_list.append(radial[None, :, :] * harmonics)
    templates = torch.cat(template_list, dim=0)  # [5 * R, N, N]

    baseline = torch.zeros_like(kr)
    baseline[active] = kr[active].pow(-11.0 / 3.0)

    # Exact DFT reflection symmetrization: idx = (-arange(N)) % N guarantees ifft2(Phi).imag == 0.
    idx = (-torch.arange(n, dtype=torch.long)) % n
    templates = 0.5 * (templates + templates[:, idx[:, None], idx[None, :]])
    baseline = 0.5 * (baseline + baseline[idx[:, None], idx[None, :]])

    templates[:, 0, 0] = 0.0
    baseline[0, 0] = 0.0
    baseline = baseline / baseline.mean()

    return (
        templates.to(device=target_device, dtype=dtype),
        baseline.to(device=target_device, dtype=dtype),
    )


def polar_psd_from_logits(
    logits: torch.Tensor,
    templates: torch.Tensor,
    baseline: torch.Tensor,
    *,
    softplus_bias: float = -3.0,
) -> torch.Tensor:
    """Map Polar-Fourier logits ``[..., K]`` onto nonnegative DFT-even PSD ``Phi[..., N, N]``."""
    if logits.ndim < 1:
        raise ValueError("logits must have at least 1 dimension [..., K]")
    if templates.ndim != 3 or baseline.ndim != 2 or templates.shape[-2:] != baseline.shape:
        raise ValueError("templates [K, N, N] and baseline [N, N] shapes must agree")
    if logits.shape[-1] != templates.shape[0]:
        raise ValueError(
            f"logits last dimension ({logits.shape[-1]}) must match templates ({templates.shape[0]})"
        )
    if _contains_bool(softplus_bias) or not math.isfinite(float(softplus_bias)):
        raise ValueError(f"softplus_bias must be finite, got {softplus_bias!r}")

    batch_shape = logits.shape[:-1]
    k_modes, n_y, n_x = templates.shape
    with _optical_autocast_disabled(logits.device):
        real_dtype = (
            torch.float64
            if (logits.dtype == torch.float64 and logits.device.type != "mps")
            else torch.float32
        )
        logits_fp = logits.to(dtype=real_dtype).reshape(-1, k_modes)
        templates_fp = templates.to(device=logits.device, dtype=real_dtype).reshape(k_modes, n_y * n_x)
        baseline_fp = baseline.to(device=logits.device, dtype=real_dtype)
        with _ieee_fp32_matmul_context():
            field = (logits_fp @ templates_fp).reshape(*batch_shape, n_y, n_x)
        return baseline_fp * F.softplus(field + float(softplus_bias))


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
        radial_templates.to(device=target_device, dtype=dtype),
        harmonics.to(device=target_device, dtype=dtype),
    )


def compact_hann_psd_from_logits(
    ring_logits: torch.Tensor,
    radial_templates: torch.Tensor,
    angular_harmonics: torch.Tensor,
    *,
    softplus_bias: float = -3.0,
) -> torch.Tensor:
    """Map compact log-Hann ring logits ``[..., 5 * R]`` or ``[..., R, 5]`` onto nonnegative DFT-even PSD ``Phi[..., N, N]``.

    Uses per-ring amplitude ``amp_r = softplus(a_{r,0} + softplus_bias) / R`` (keeping total step-0
    integrated variance invariant to ``R`` so ``R_uncert > 0.90`` at zero logits) and strictly
    nonnegative angular modulation ``softplus(sum_{m=1}^4 a_{r,m} H_m) / ln(2)`` (identically ``1.0``
    when angular logits are zero).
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

    if ring_logits.ndim >= 1 and ring_logits.shape[-1] == 5 * r_rings:
        batch_shape = ring_logits.shape[:-1]
        logits_r5 = ring_logits.reshape(-1, r_rings, 5)
    elif ring_logits.ndim >= 2 and ring_logits.shape[-2] == r_rings and ring_logits.shape[-1] == 5:
        batch_shape = ring_logits.shape[:-2]
        logits_r5 = ring_logits.reshape(-1, r_rings, 5)
    else:
        raise ValueError(
            f"Expected ring_logits with shape [..., {5 * r_rings}] or [..., {r_rings}, 5], "
            f"got {tuple(ring_logits.shape)}"
        )

    with _optical_autocast_disabled(ring_logits.device):
        real_dtype = (
            torch.float64
            if (ring_logits.dtype == torch.float64 and ring_logits.device.type != "mps")
            else torch.float32
        )
        logits_fp = logits_r5.to(dtype=real_dtype)
        radial_flat = radial_templates.to(device=ring_logits.device, dtype=real_dtype).reshape(r_rings, n_y * n_x)
        harm_flat = angular_harmonics.to(device=ring_logits.device, dtype=real_dtype).reshape(4, n_y * n_x)

        s_total = int(logits_fp.shape[0])
        psd_flat = logits_fp.new_zeros((s_total, n_y * n_x))
        inv_r = 1.0 / float(r_rings)
        inv_ln2 = 1.0 / math.log(2.0)

        with _ieee_fp32_matmul_context():
            for r in range(r_rings):
                amp_r = (F.softplus(logits_fp[:, r, 0] + bias_val) * inv_r)[:, None]  # [S, 1]
                ang_field_r = logits_fp[:, r, 1:] @ harm_flat  # [S, N*N]
                ang_mod_r = F.softplus(ang_field_r) * inv_ln2
                psd_flat = psd_flat + (amp_r * radial_flat[r : r + 1, :]) * ang_mod_r
        return psd_flat.reshape(*batch_shape, n_y, n_x)


def uncertainty_structure_function_from_logits(
    logits: torch.Tensor,
    pupil_shape: tuple[int, int],
    radial_templates: torch.Tensor,
    angular_harmonics: torch.Tensor,
    *,
    softplus_bias: float = -3.0,
) -> torch.Tensor:
    """Combine 3-parameter Cholesky tip-tilt jitter and ``5 * R`` compact log-Hann PSD logits into ``D_sigma2``."""
    if radial_templates.ndim != 3 or radial_templates.shape[0] < 1:
        raise ValueError(
            f"Expected radial_templates with shape [R >= 1, N, N], got {tuple(radial_templates.shape)}"
        )
    expected_dim = 3 + 5 * int(radial_templates.shape[0])
    if logits.ndim < 1 or logits.shape[-1] != expected_dim:
        raise ValueError(
            f"Expected logits with shape [..., {expected_dim}] (3 Cholesky + 5*{radial_templates.shape[0]} Hann), "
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
                wl_cpu = wavelength_nm.detach().to(device="cpu", dtype=torch.float64)
                if not torch.isfinite(wl_cpu).all() or (wl_cpu <= 0.0).any():
                    raise ValueError("wavelength_nm must be finite and positive")
                s_sq = (ref_val / wl_cpu).square().to(device=d_sigma2.device, dtype=real_dtype)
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
    shift_px: float = 0.0,
    pixel_integration: bool = False,
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build cosine and sine Matrix DTFT projection matrices ``(C, S)`` of shape ``[stamp, lag_len]``.

    Evaluates ``angle = (2*pi * gamma / ref_fft_size) * ((m - shift_px) * ell)`` in float64 before
    optionally multiplying by the analytical square-pixel box MTF ``torch.sinc((gamma / ref_fft_size) * ell)``
    (when ``pixel_integration=True``) and casting to ``dtype``.
    """
    l_len = _validate_positive_int(lag_len, "lag_len")
    if l_len % 2 == 0:
        raise ValueError(f"lag_len must be odd (2*H_p - 1), got {l_len}")
    s_len = _validate_positive_int(stamp, "stamp")
    n_ref = _validate_positive_int(ref_fft_size, "ref_fft_size")
    gamma_val = _validate_positive_float(gamma, "gamma")
    shift_val = _validate_finite_float(shift_px, "shift_px")
    px_integ = _validate_bool(pixel_integration, "pixel_integration")
    target_device = torch.device("cpu") if device is None else torch.device(device)
    if target_device.type == "mps" and dtype == torch.float64:
        raise ValueError("MPS devices do not support float64 tensors")
    if dtype not in (torch.float32, torch.float64):
        raise ValueError(f"Expected float32 or float64 dtype, got {dtype}")

    compute_device = torch.device("cpu") if target_device.type == "mps" else target_device
    m = torch.arange(s_len, device=compute_device, dtype=torch.float64) - float(s_len // 2)
    ell = torch.arange(l_len, device=compute_device, dtype=torch.float64) - float(l_len // 2)
    angle = (2.0 * math.pi * gamma_val / float(n_ref)) * ((m[:, None] - shift_val) * ell[None, :])
    cos_mat = torch.cos(angle)
    sin_mat = torch.sin(angle)
    if px_integ:
        sinc_mtf = torch.sinc((gamma_val / float(n_ref)) * ell)[None, :]
        cos_mat = cos_mat * sinc_mtf
        sin_mat = sin_mat * sinc_mtf
    return (
        cos_mat.to(device=target_device, dtype=dtype),
        sin_mat.to(device=target_device, dtype=dtype),
    )


def separable_matrix_dtft(
    otf: torch.Tensor,
    stamp: int | tuple[int, int],
    ref_fft_size: int,
    gamma: float = 1.0,
    *,
    shift_y_px: float = 0.0,
    shift_x_px: float = 0.0,
    pixel_integration: bool = False,
    cos_y: torch.Tensor | None = None,
    sin_y: torch.Tensor | None = None,
    cos_x: torch.Tensor | None = None,
    sin_x: torch.Tensor | None = None,
) -> torch.Tensor:
    """Project pupil-lag OTF ``R_total = A + i B`` onto focal stamp via IEEE FP32 separable Matrix DTFT.

    Computes:
    ``(gamma^2 / ref_fft_size^2) * ((C_y @ A + S_y @ B) @ C_x^T + (C_y @ B - S_y @ A) @ S_x^T)``
    followed by ``.clamp_min(0.0)``, disabling AMP autocast and CUDA TF32 matmuls.
    """
    if otf.ndim < 2:
        raise ValueError(f"Expected otf with shape [..., 2*H_p - 1, 2*W_p - 1], got {tuple(otf.shape)}")
    l_y, l_x = int(otf.shape[-2]), int(otf.shape[-1])
    if l_y % 2 == 0 or l_x % 2 == 0:
        raise ValueError(f"OTF lag dimensions must be odd (2*H_p - 1, 2*W_p - 1), got {(l_y, l_x)}")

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
    shift_y_val = _validate_finite_float(shift_y_px, "shift_y_px")
    shift_x_val = _validate_finite_float(shift_x_px, "shift_x_px")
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
            c_y = cos_y.to(device=otf.device, dtype=real_dtype)
            s_y = sin_y.to(device=otf.device, dtype=real_dtype)
            if c_y.shape != (stamp_y, l_y) or s_y.shape != (stamp_y, l_y):
                raise ValueError(
                    f"cos_y/sin_y must have shape {(stamp_y, l_y)}, got {tuple(c_y.shape)} and {tuple(s_y.shape)}"
                )

        if cos_x is None or sin_x is None:
            if cos_y is None and l_x == l_y and stamp_x == stamp_y and shift_x_val == shift_y_val:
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
            c_x = cos_x.to(device=otf.device, dtype=real_dtype)
            s_x = sin_x.to(device=otf.device, dtype=real_dtype)
            if c_x.shape != (stamp_x, l_x) or s_x.shape != (stamp_x, l_x):
                raise ValueError(
                    f"cos_x/sin_x must have shape {(stamp_x, l_x)}, got {tuple(c_x.shape)} and {tuple(s_x.shape)}"
                )

        jacobian = (gamma_val * gamma_val) / float(n_ref * n_ref)
        with _ieee_fp32_matmul_context():
            c_xt = c_x.transpose(-2, -1)
            s_xt = s_x.transpose(-2, -1)
            if b_mat is None:
                raw = torch.matmul(torch.matmul(c_y, a_mat), c_xt) - torch.matmul(
                    torch.matmul(s_y, a_mat), s_xt
                )
            else:
                re_y = torch.matmul(c_y, a_mat) + torch.matmul(s_y, b_mat)
                im_y = torch.matmul(c_y, b_mat) - torch.matmul(s_y, a_mat)
                raw = torch.matmul(re_y, c_xt) + torch.matmul(im_y, s_xt)
        return (jacobian * raw).clamp_min(0.0)


def integrated_polychromatic_on_axis_psf(
    phase_j: torch.Tensor,
    pupil: torch.Tensor,
    spectral_filter: SpectralFilter,
    cfg: Any,
    *,
    use_chebyshev: bool = False,
) -> torch.Tensor:
    """Propagate ``[B, T, H_p, W_p]`` J-band phase across ``spectral_filter`` (``D_sigma2 = 0``).

    Returns ``[B, stamp, stamp]`` for shared ``[N]`` filters and ``[B, Q, stamp, stamp]`` for
    per-star ``[B, Q, N]`` filters on the resolved detector pixel grid.
    """
    if not isinstance(spectral_filter, SpectralFilter):
        raise TypeError(f"Expected a SpectralFilter instance, got {type(spectral_filter).__name__}")
    _validate_pupil(pupil)
    if phase_j.ndim != 4 or phase_j.shape[-2:] != pupil.shape or phase_j.shape[0] < 1 or phase_j.shape[1] < 1:
        raise ValueError("Expected a nonempty [B, T, H_p, W_p] phase window on the calibrated pupil grid")
    use_cheb = _validate_bool(use_chebyshev, "use_chebyshev")

    b_size, _, h_p, w_p = phase_j.shape
    ref_fft_size = _validate_positive_int(cfg.fft_size, "cfg.fft_size")
    stamp = _validate_positive_int(cfg.stamp, "cfg.stamp")
    ref_nm = _validate_positive_float(cfg.ref_nm, "cfg.ref_nm")
    frame_chunk = _validate_positive_int(cfg.frame_chunk, "cfg.frame_chunk")
    if ref_fft_size < max(h_p, w_p):
        raise ValueError("FFT grid must contain the full pupil")

    if spectral_filter.is_per_query and spectral_filter.weights.shape[0] != b_size:
        raise ValueError(
            f"Per-star filter batch size ({spectral_filter.weights.shape[0]}) must match phase_j batch size ({b_size})"
        )

    n_fft_otf = max(ref_fft_size, 2 * h_p, 2 * w_p) if ref_fft_size < max(2 * h_p - 1, 2 * w_p - 1) else ref_fft_size
    pupil_px = max(h_p, w_p)

    with _optical_autocast_disabled(phase_j.device):
        real_dtype = (
            torch.float64
            if (phase_j.dtype == torch.float64 and phase_j.device.type != "mps")
            else torch.float32
        )
        sf = spectral_filter.to(device=phase_j.device, dtype=real_dtype)
        gammas = sf.zoom_factors(
            pupil_diameter_px=pupil_px,
            fft_size=ref_fft_size,
            device="cpu",
            dtype=torch.float64,
        )
        wl_cpu = sf._wavelengths_nm_f64
        px_integ = sf.pixel_integration

        if sf.is_per_query:
            q_size = sf.weights.shape[1]
            out = phase_j.new_zeros((b_size, q_size, stamp, stamp), dtype=real_dtype)
        else:
            out = phase_j.new_zeros((b_size, stamp, stamp), dtype=real_dtype)

        if use_cheb and sf.num_wavelengths > 3:
            r_all = de_tilted_chebyshev_coherent_otf(
                phase_j,
                pupil,
                wl_cpu,
                ref_nm=ref_nm,
                n_fft=n_fft_otf,
                frame_chunk=frame_chunk,
                validate_pupil=False,
                return_tilt=False,
            )
            assert torch.is_tensor(r_all)
            for m in range(sf.num_wavelengths):
                gamma_m = float(gammas[m].item())
                psf_m = separable_matrix_dtft(
                    r_all[:, m],
                    stamp,
                    ref_fft_size,
                    gamma=gamma_m,
                    pixel_integration=px_integ,
                )
                if sf.is_per_query:
                    out = out + sf.weights[:, :, m, None, None] * psf_m[:, None, :, :]
                else:
                    out = out + sf.weights[m] * psf_m
            return out

        for m in range(sf.num_wavelengths):
            lam_m = float(wl_cpu[m].item())
            gamma_m = float(gammas[m].item())
            r_coh = coherent_pupil_lag_otf(
                phase_j,
                pupil,
                lam_m,
                ref_nm=ref_nm,
                n_fft=n_fft_otf,
                frame_chunk=frame_chunk,
                validate_pupil=False,
            )
            psf_m = separable_matrix_dtft(
                r_coh,
                stamp,
                ref_fft_size,
                gamma=gamma_m,
                pixel_integration=px_integ,
            )
            if sf.is_per_query:
                out = out + sf.weights[:, :, m, None, None] * psf_m[:, None, :, :]
            else:
                out = out + sf.weights[m] * psf_m
        return out


__all__ = [
    "SpectralFilter",
    "analytical_pixel_scale_mas",
    "build_compact_hann_psd_templates",
    "build_dtft_matrices",
    "build_polar_psd_templates",
    "canonical_h_filter",
    "canonical_j_filter",
    "canonical_ks_filter",
    "cholesky_tip_tilt_structure_function",
    "coherent_pupil_lag_otf",
    "compact_hann_psd_from_logits",
    "de_tilted_chebyshev_coherent_otf",
    "fit_exposure_mean_tilt",
    "integrated_polychromatic_on_axis_psf",
    "polar_psd_from_logits",
    "psd_to_structure_function",
    "separable_matrix_dtft",
    "uncertainty_pupil_lag_otf",
    "uncertainty_structure_function_from_logits",
]
