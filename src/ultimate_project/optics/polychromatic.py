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
        name: str | None = None,
    ) -> None:
        if _contains_bool(wavelengths_nm):
            raise ValueError("wavelengths_nm must contain finite positive numeric values, not booleans")
        if _contains_bool(throughput):
            raise ValueError("throughput must contain finite nonnegative numeric values, not booleans")

        diam_m = _validate_positive_float(diameter_m, "diameter_m")
        px_scale = None if pixel_scale_mas is None else _validate_positive_float(pixel_scale_mas, "pixel_scale_mas")
        max_wl = None if max_wavelengths is None else _validate_positive_int(max_wavelengths, "max_wavelengths")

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
        obj._name = name
        return obj

    @classmethod
    def monochromatic(
        cls,
        wavelength_nm: float | torch.Tensor,
        *,
        pixel_scale_mas: float | None = None,
        diameter_m: float = SUBARU_DIAMETER_M,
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
        name: str | None = None,
    ) -> SpectralFilter:
        """Construct a ``SpectralFilter`` from ``(wavelengths_nm, throughput)`` arrays."""
        return cls(
            wavelengths_nm,
            throughput,
            pixel_scale_mas=pixel_scale_mas,
            max_wavelengths=max_wavelengths,
            diameter_m=diameter_m,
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
            name=self._name,
        )

    def __repr__(self) -> str:
        return (
            f"SpectralFilter(name={self._name!r}, num_wavelengths={self.num_wavelengths}, "
            f"effective_wavelength_nm={self._effective_wavelength_nm:.2f}, "
            f"pixel_scale_mas={self._pixel_scale_mas!r}, per_query={self.is_per_query})"
        )


def canonical_j_filter(
    num_wavelengths: int = 11,
    *,
    pixel_scale_mas: float | None = None,
    diameter_m: float = SUBARU_DIAMETER_M,
) -> SpectralFilter:
    """Canonical broadband J-band top-hat filter (1170..1330 nm)."""
    return SpectralFilter.top_hat(
        1170.0,
        1330.0,
        num_wavelengths=num_wavelengths,
        pixel_scale_mas=pixel_scale_mas,
        diameter_m=diameter_m,
        name="J",
    )


def canonical_h_filter(
    num_wavelengths: int = 11,
    *,
    pixel_scale_mas: float | None = None,
    diameter_m: float = SUBARU_DIAMETER_M,
) -> SpectralFilter:
    """Canonical broadband H-band top-hat filter (1490..1780 nm)."""
    return SpectralFilter.top_hat(
        1490.0,
        1780.0,
        num_wavelengths=num_wavelengths,
        pixel_scale_mas=pixel_scale_mas,
        diameter_m=diameter_m,
        name="H",
    )


def canonical_ks_filter(
    num_wavelengths: int = 11,
    *,
    pixel_scale_mas: float | None = None,
    diameter_m: float = SUBARU_DIAMETER_M,
) -> SpectralFilter:
    """Canonical broadband Ks-band top-hat filter (1990..2310 nm)."""
    return SpectralFilter.top_hat(
        1990.0,
        2310.0,
        num_wavelengths=num_wavelengths,
        pixel_scale_mas=pixel_scale_mas,
        diameter_m=diameter_m,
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
                focal = torch.fft.fft2(field, s=(n_pad, n_pad))
                power = focal.real.square() + focal.imag.square()
                power_sum = power_sum + power.sum(dim=-3)
            power_mean = power_sum / norm_denom
            r_full = torch.fft.fftshift(torch.fft.ifft2(power_mean), dim=(-2, -1))
            otfs.append(r_full[..., row_slice, col_slice])

    if is_multi_wl:
        return torch.stack(otfs, dim=-3)
    return otfs[0]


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
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build cosine and sine Matrix DTFT projection matrices ``(C, S)`` of shape ``[stamp, lag_len]``.

    Evaluates ``C[m, ell] = cos(2*pi * gamma * (m * ell) / ref_fft_size)`` and
    ``S[m, ell] = sin(2*pi * gamma * (m * ell) / ref_fft_size)`` in float64 before casting to
    ``dtype``, preserving full IEEE FP32 precision in outer PSF wings.
    """
    l_len = _validate_positive_int(lag_len, "lag_len")
    if l_len % 2 == 0:
        raise ValueError(f"lag_len must be odd (2*H_p - 1), got {l_len}")
    s_len = _validate_positive_int(stamp, "stamp")
    n_ref = _validate_positive_int(ref_fft_size, "ref_fft_size")
    gamma_val = _validate_positive_float(gamma, "gamma")
    target_device = torch.device("cpu") if device is None else torch.device(device)
    if target_device.type == "mps" and dtype == torch.float64:
        raise ValueError("MPS devices do not support float64 tensors")
    if dtype not in (torch.float32, torch.float64):
        raise ValueError(f"Expected float32 or float64 dtype, got {dtype}")

    compute_device = torch.device("cpu") if target_device.type == "mps" else target_device
    m = torch.arange(s_len, device=compute_device, dtype=torch.float64) - float(s_len // 2)
    ell = torch.arange(l_len, device=compute_device, dtype=torch.float64) - float(l_len // 2)
    angle = (2.0 * math.pi * gamma_val / float(n_ref)) * (m[:, None] * ell[None, :])
    cos_mat = torch.cos(angle).to(device=target_device, dtype=dtype)
    sin_mat = torch.sin(angle).to(device=target_device, dtype=dtype)
    return cos_mat, sin_mat


def separable_matrix_dtft(
    otf: torch.Tensor,
    stamp: int | tuple[int, int],
    ref_fft_size: int,
    gamma: float = 1.0,
    *,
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
            if l_x == l_y and stamp_x == stamp_y and cos_x is None and sin_x is None:
                c_x, s_x = c_y, s_y
            else:
                c_x, s_x = build_dtft_matrices(
                    l_x,
                    stamp_x,
                    n_ref,
                    gamma=gamma_val,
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

        if sf.is_per_query:
            q_size = sf.weights.shape[1]
            out = phase_j.new_zeros((b_size, q_size, stamp, stamp), dtype=real_dtype)
        else:
            out = phase_j.new_zeros((b_size, stamp, stamp), dtype=real_dtype)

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
            psf_m = separable_matrix_dtft(r_coh, stamp, ref_fft_size, gamma=gamma_m)
            if sf.is_per_query:
                out = out + sf.weights[:, :, m, None, None] * psf_m[:, None, :, :]
            else:
                out = out + sf.weights[m] * psf_m
        return out


__all__ = [
    "SpectralFilter",
    "analytical_pixel_scale_mas",
    "build_dtft_matrices",
    "build_polar_psd_templates",
    "canonical_h_filter",
    "canonical_j_filter",
    "canonical_ks_filter",
    "coherent_pupil_lag_otf",
    "integrated_polychromatic_on_axis_psf",
    "polar_psd_from_logits",
    "psd_to_structure_function",
    "separable_matrix_dtft",
    "uncertainty_pupil_lag_otf",
]
