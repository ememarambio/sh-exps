"""Shack-Hartmann WFS thresholded WCoG centroiding and modal MAP linear reconstructors."""

from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F


def _safe_lstsq(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Solve least squares with CPU fallback for accelerators lacking linalg.lstsq."""
    try:
        return torch.linalg.lstsq(a, b).solution
    except NotImplementedError:
        return torch.linalg.lstsq(a.cpu(), b.cpu()).solution.to(a.device)


def _safe_solve(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Solve linear system with CPU fallback for accelerators lacking linalg.solve."""
    try:
        return torch.linalg.solve(a, b)
    except NotImplementedError:
        return torch.linalg.solve(a.cpu(), b.cpu()).to(a.device)


def _safe_inv(a: torch.Tensor) -> torch.Tensor:
    """Invert batched matrices with CPU fallback for accelerators lacking linalg.inv."""
    try:
        return torch.linalg.inv(a)
    except NotImplementedError:
        return torch.linalg.inv(a.cpu()).to(a.device)


def compute_subap_mask(pupil: torch.Tensor, n_subaps: int) -> torch.Tensor:
    """Derive a ``[n_subaps, n_subaps]`` boolean active-subaperture mask from a pupil map."""
    if n_subaps <= 0:
        raise ValueError(f"n_subaps must be positive, got {n_subaps}")

    p = pupil.to(dtype=torch.float32)
    if p.ndim == 2:
        p = p.unsqueeze(0).unsqueeze(0)
    elif p.ndim == 3:
        p = p.unsqueeze(0)
    elif p.ndim != 4:
        raise ValueError(f"Expected 2D, 3D, or 4D pupil tensor, got shape {tuple(pupil.shape)}")

    downsampled = F.interpolate(
        p, size=(n_subaps, n_subaps), mode="bilinear", align_corners=False
    )
    return downsampled.squeeze(0).squeeze(0) > 0.5


def extract_subapertures(n_subaps: int, full_frames: torch.Tensor) -> torch.Tensor:
    """Reshape tiled SHWFS frame(s) into ``[B, N_sa, H, W]`` or ``[N_sa, H, W]`` when ``B == 1``.

    Args:
        n_subaps: Number of subapertures along each grid axis.
        full_frames: Tensor of shape ``[FH, FW]``, ``[B, FH, FW]``, or ``[B, 1, FH, FW]``.

    Returns:
        Subaperture stack of shape ``[N_sa, H, W]`` for a single frame (``B == 1`` or 2D input)
        or ``[B, N_sa, H, W]`` for ``B > 1``.
    """
    if n_subaps <= 0:
        raise ValueError(f"n_subaps must be positive, got {n_subaps}")

    if full_frames.ndim == 2:
        frames_3d = full_frames.unsqueeze(0)
    elif full_frames.ndim == 3:
        frames_3d = full_frames
    elif full_frames.ndim == 4:
        if full_frames.shape[1] != 1:
            raise ValueError(
                f"Expected single-channel 4D frames [B, 1, H, W], got shape {tuple(full_frames.shape)}"
            )
        frames_3d = full_frames.squeeze(1)
    else:
        raise ValueError(
            f"Expected 2D, 3D, or 4D full_frames tensor, got shape {tuple(full_frames.shape)}"
        )

    batch_size, frame_h, frame_w = frames_3d.shape
    if frame_h % n_subaps != 0 or frame_w % n_subaps != 0:
        raise ValueError(
            f"Frame spatial dimensions ({frame_h}, {frame_w}) must be divisible by n_subaps={n_subaps}"
        )

    subap_h = frame_h // n_subaps
    subap_w = frame_w // n_subaps
    subaps = (
        frames_3d.view(batch_size, n_subaps, subap_h, n_subaps, subap_w)
        .permute(0, 1, 3, 2, 4)
        .reshape(batch_size, n_subaps * n_subaps, subap_h, subap_w)
    )
    if batch_size == 1:
        return subaps.squeeze(0)
    return subaps


def calculate_average_frame(
    loader: Any,
    use_signal_frame: bool = False,
    max_samples: int | None = None,
) -> torch.Tensor:
    """Compute the elementwise mean frame across a calibration loader.

    Supports both 2-tuple ``(frame, phase)`` and 3-tuple ``(frame, signal_frame, phase)``
    batches. When ``use_signal_frame=True``, ``batch[1]`` (``signal_frame``) is averaged.
    """
    total_sum: torch.Tensor | None = None
    total_samples = 0

    for batch in loader:
        if use_signal_frame:
            if len(batch) < 3:
                raise ValueError(
                    "use_signal_frame=True requires 3-tuple batches (frame, signal_frame, phase)."
                )
            batch_frames = batch[1]
        else:
            batch_frames = batch[0]

        batch_size = int(batch_frames.size(0))
        if max_samples is not None:
            remaining = max_samples - total_samples
            if remaining <= 0:
                break
            if batch_size > remaining:
                batch_frames = batch_frames[:remaining]
                batch_size = remaining

        sum_batch = batch_frames.detach().float().sum(dim=0)
        if total_sum is None:
            total_sum = sum_batch.clone()
        else:
            total_sum = total_sum + sum_batch.to(total_sum.device)

        total_samples += batch_size
        if max_samples is not None and total_samples >= max_samples:
            break

    if total_samples == 0 or total_sum is None:
        raise ValueError("The loader did not return any samples.")

    return total_sum / float(total_samples)


class SHWFSWeightedCentroid(nn.Module):
    """Thresholded weighted center-of-gravity (TWCoG) Shack-Hartmann slope estimator."""

    def __init__(
        self,
        ref_templates: torch.Tensor,
        sigma_ron: float = 1.6,
        subap_mask: torch.Tensor | None = None,
        device: torch.device | str | None = None,
        threshold_sigma: float = 3.0,
        threshold_fraction: float = 0.05,
    ):
        """Initialize the TWCoG slope estimator from per-subaperture reference spots.

        Args:
            ref_templates: Reference spot templates of shape ``[N_sa, H, W]``.
            sigma_ron: RMS readout noise in electrons (or frame units). Defaults to ``1.6``.
            subap_mask: Optional boolean mask of active subapertures (``[N_sa]`` or ``[n, n]``).
            device: Target device for buffers; defaults to ``ref_templates.device``.
            threshold_sigma: Readout noise multiplier for ``T_k``.
            threshold_fraction: Local peak fraction added to ``T_k``.
        """
        super().__init__()

        if ref_templates.ndim != 3:
            raise ValueError(
                f"Expected ref_templates of shape [N_sa, H, W], got {tuple(ref_templates.shape)}"
            )

        target_device = (
            torch.device(device) if device is not None else ref_templates.device
        )
        ref_templates = ref_templates.to(device=target_device, dtype=torch.float32)

        self.N_sa, self.H, self.W = ref_templates.shape
        self.sigma_ron = float(sigma_ron)
        self.sigma_r2 = self.sigma_ron ** 2
        self.threshold_sigma = float(threshold_sigma)
        self.threshold_fraction = float(threshold_fraction)

        self.n_side = math.isqrt(self.N_sa)
        if self.n_side * self.n_side != self.N_sa:
            raise ValueError(
                "ref_templates.shape[0] must be a perfect square "
                "if full_frames is a regular tiled SHWFS image."
            )

        if subap_mask is not None:
            mask_tensor = torch.as_tensor(
                subap_mask, device=target_device, dtype=torch.bool
            ).reshape(-1)
            if mask_tensor.numel() != self.N_sa:
                raise ValueError(
                    f"subap_mask has {mask_tensor.numel()} elements, expected {self.N_sa}"
                )
        else:
            mask_tensor = ref_templates.sum(dim=(1, 2)) > 0
        self.register_buffer("subap_mask", mask_tensor)

        # Normalize each reference template to unit flux once and compute spatial gradients.
        ref_flux = ref_templates.sum(dim=(1, 2), keepdim=True).clamp_min(1e-12)
        ref_norm = ref_templates / ref_flux
        dy, dx = torch.gradient(ref_norm, dim=(1, 2))

        self.register_buffer("I_ref", ref_norm.flatten(1))  # [N_sa, Npix]
        self.register_buffer(
            "Q", torch.stack([-dx.flatten(1), -dy.flatten(1)], dim=-1)
        )  # [N_sa, Npix, 2]

        # Border mask for per-subaperture local background estimation.
        border_mask = torch.ones((self.H, self.W), dtype=torch.bool, device=target_device)
        if self.H > 2 and self.W > 2:
            border_mask[1:-1, 1:-1] = False
        self.register_buffer("border_mask_flat", border_mask.flatten())  # [Npix]

        # Local pixel coordinate grid inside each subaperture.
        x = torch.arange(self.W, device=target_device, dtype=torch.float32)
        y = torch.arange(self.H, device=target_device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
        self.register_buffer("grid_x", grid_x.flatten())  # [Npix]
        self.register_buffer("grid_y", grid_y.flatten())  # [Npix]

        self.register_buffer(
            "subap_center",
            torch.tensor(
                [(self.W - 1) / 2.0, (self.H - 1) / 2.0],
                device=target_device,
                dtype=torch.float32,
            ).view(1, 1, 2),
        )

        x0 = torch.arange(self.n_side, device=target_device) * self.W
        y0 = torch.arange(self.n_side, device=target_device) * self.H
        gy, gx = torch.meshgrid(y0, x0, indexing="ij")
        self.register_buffer(
            "subap_origins",
            torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1).to(torch.float32),
        )  # [N_sa, 2] in (x, y)

        self.register_buffer(
            "gamma_s", torch.ones(1, self.N_sa, 2, device=target_device, dtype=torch.float32)
        )

    @property
    def device(self) -> torch.device:
        """Current device of the module buffers."""
        return self.I_ref.device

    def _normalize_frames(self, full_frames: torch.Tensor) -> torch.Tensor:
        """Validate and convert ``[B, H, W]`` or ``[B, 1, H, W]`` frames to ``[B, H, W]``."""
        if full_frames.ndim == 4:
            if full_frames.shape[1] != 1:
                raise ValueError(
                    f"Expected single-channel 4D frames [B, 1, H, W], got {tuple(full_frames.shape)}"
                )
            full_frames = full_frames.squeeze(1)
        elif full_frames.ndim != 3:
            raise ValueError(
                f"Expected full_frames of shape [B, H, W] or [B, 1, H, W], got {tuple(full_frames.shape)}"
            )
        return full_frames.to(device=self.device, dtype=torch.float32)

    def extract_subapertures(self, full_frames: torch.Tensor) -> torch.Tensor:
        """Reshape tiled SHWFS images into ``[B, N_sa, H, W]`` subaperture images."""
        frames = self._normalize_frames(full_frames)
        batch_size, frame_h, frame_w = frames.shape
        expected_h = self.n_side * self.H
        expected_w = self.n_side * self.W

        if frame_h != expected_h or frame_w != expected_w:
            raise ValueError(
                f"Expected full_frames spatial shape [{expected_h}, {expected_w}], "
                f"got [{frame_h}, {frame_w}]"
            )

        return (
            frames.view(batch_size, self.n_side, self.H, self.n_side, self.W)
            .permute(0, 1, 3, 2, 4)
            .reshape(batch_size, self.N_sa, self.H, self.W)
        )

    def plot_first_frame_centroids(
        self,
        full_frames: torch.Tensor,
        figsize: tuple[int, int] = (8, 8),
        absolute: bool = False,
        title: str = "SHWFS subapertures with background-aware WCoG centroids",
    ):
        """Overlay calculated WCoG centroids over the first frame of a batch."""
        frames = self._normalize_frames(full_frames)
        frame0 = frames[:1]
        subaps = self.extract_subapertures(frame0)[0]

        tiled = (
            subaps.view(self.n_side, self.n_side, self.H, self.W)
            .permute(0, 2, 1, 3)
            .reshape(self.n_side * self.H, self.n_side * self.W)
        )

        centroids = self.forward(frame0, return_shift=False, absolute=absolute)[0]
        if not absolute:
            centroids = centroids + self.subap_origins

        tiled_np = tiled.detach().cpu().numpy()
        centroids_np = centroids.detach().cpu().numpy()

        fig, ax = plt.subplots(figsize=figsize)
        ax.imshow(tiled_np, cmap="gray", origin="upper")

        for k in range(1, self.n_side):
            ax.axhline(k * self.H - 0.5, color="cyan", lw=0.1, alpha=0.7)
            ax.axvline(k * self.W - 0.5, color="cyan", lw=0.1, alpha=0.7)

        valid_mask_np = self.subap_mask.cpu().numpy()
        ax.plot(
            centroids_np[valid_mask_np, 0],
            centroids_np[valid_mask_np, 1],
            linestyle="none",
            marker="o",
            markerfacecolor="none",
            markeredgecolor="red",
            markersize=4,
        )

        ax.set_title(title)
        ax.set_xlabel("x [pixels]")
        ax.set_ylabel("y [pixels]")
        ax.set_aspect("equal")
        plt.tight_layout()

        return fig, ax

    def forward(
        self,
        full_frames: torch.Tensor,
        return_shift: bool = False,
        absolute: bool = False,
    ) -> torch.Tensor:
        """Compute background-subtracted thresholded WCoG centroids or shifts.

        Args:
            full_frames: Detector frames of shape ``[B, H, W]`` or ``[B, 1, H, W]``.
            return_shift: If True, return ``[B, N_valid, 2]`` displacements ``(dx, dy)``
                for active subapertures only.
            absolute: If True and ``return_shift=False``, return full-frame pixel coordinates.

        Returns:
            ``[B, N_valid, 2]`` shifts when ``return_shift=True``, else ``[B, N_sa, 2]`` centroids.
        """
        i_meas = self.extract_subapertures(full_frames).flatten(2)  # [B, N_sa, Npix]

        # 1. Per-subaperture border-pixel mean background subtraction
        bg = i_meas[:, :, self.border_mask_flat].mean(dim=-1, keepdim=True)
        i_sub = i_meas - bg

        # 2. Thresholding: T_k = 3 * sigma_ron + 0.05 * max(I_sub)
        thresh_noise = self.threshold_sigma * self.sigma_ron
        thresh_peak = self.threshold_fraction * i_sub.max(dim=-1, keepdim=True)[0]
        thresh = torch.clamp(thresh_noise + thresh_peak, min=0.0)
        i_thresh = torch.clamp(i_sub - thresh, min=0.0)

        # 3. Spatial weighting by unit-flux reference template
        i_weighted = i_thresh * self.I_ref.unsqueeze(0)
        total_weight = i_weighted.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        # 4. Center of gravity
        cx = (i_weighted * self.grid_x.view(1, 1, -1)).sum(dim=-1, keepdim=True) / total_weight
        cy = (i_weighted * self.grid_y.view(1, 1, -1)).sum(dim=-1, keepdim=True) / total_weight
        centroids = torch.cat([cx, cy], dim=-1)

        shift = (centroids - self.subap_center) / self.gamma_s
        shift = shift * self.subap_mask.view(1, -1, 1)
        if return_shift:
            return shift[:, self.subap_mask, :]

        centroids = self.subap_center + shift
        if absolute:
            centroids = centroids + self.subap_origins.unsqueeze(0)
        return centroids


class SHWFSModalMAPLiveReconstructor(nn.Module):
    """Modal MAP linear wavefront reconstructor with TWCoG or CRLB noise covariances."""

    def __init__(
        self,
        loader: Any | None,
        kl_modes: torch.Tensor | None,
        variances: torch.Tensor | None,
        wfs: SHWFSWeightedCentroid | None,
        mask: torch.Tensor | None,
        signal: bool = False,
        CRLB: bool = False,
        num_modes: int = 1000,
        max_calib_samples: int = 20000,
        cache_path: str | Path | None = None,
        device: torch.device | str | None = None,
    ):
        """Initialize or reload a calibrated MAP wavefront reconstructor.

        Args:
            loader: Calibration data loader yielding ``(frame, phase)`` or
                ``(frame, signal_frame, phase)`` batches. May be ``None`` when
                ``cache_path`` points to an existing calibration cache file.
            kl_modes: ``[M, H, W]`` spatial KL modes in micrometers per unit coefficient.
            variances: ``[M]`` prior modal variances in ``um^2``.
            wfs: Initialized ``SHWFSWeightedCentroid`` slope estimator.
            mask: ``[H, W]`` pupil support mask.
            signal: Whether to calibrate/evaluate on ``signal_frame`` (index 1 of 3-tuples).
            CRLB: If True, use Fisher CRLB slope covariance; else use analytical TWCoG covariance.
            num_modes: Number of KL modes to reconstruct (default ``1000``).
            max_calib_samples: Maximum calibration samples for WLS interaction matrix ``D``.
            cache_path: Optional ``.pt`` file path to load/save calibration artifacts.
            device: Target device; inferred from inputs or defaults to CPU when loading from cache.
        """
        super().__init__()

        if num_modes <= 0:
            raise ValueError(f"num_modes must be positive, got {num_modes}")
        if max_calib_samples <= 0:
            raise ValueError(f"max_calib_samples must be positive, got {max_calib_samples}")

        self.signal = bool(signal)
        self.CRLB = bool(CRLB)
        self.num_modes = int(num_modes)
        self.max_calib_samples = int(max_calib_samples)
        self.loader = loader
        self.cache_path = Path(cache_path) if cache_path is not None else None

        if device is not None:
            target_device = torch.device(device)
        elif kl_modes is not None:
            target_device = kl_modes.device
        elif wfs is not None:
            target_device = wfs.device
        elif mask is not None:
            target_device = mask.device
        else:
            target_device = torch.device("cpu")

        if self.cache_path is not None and self.cache_path.exists():
            self._init_from_cache(self.cache_path, wfs=wfs, target_device=target_device)
            return

        if loader is None:
            raise ValueError("loader must be provided when no calibration cache exists.")
        if kl_modes is None or variances is None or wfs is None or mask is None:
            raise ValueError(
                "kl_modes, variances, wfs, and mask must be provided when calibrating without a cache."
            )
        if kl_modes.shape[0] < self.num_modes or variances.shape[0] < self.num_modes:
            raise ValueError(
                f"Requested num_modes={self.num_modes}, but got kl_modes={kl_modes.shape[0]} "
                f"and variances={variances.shape[0]}."
            )

        wfs = wfs.to(target_device)
        self.wfs = wfs
        self.register_buffer(
            "kl_modes", kl_modes[: self.num_modes].to(device=target_device, dtype=torch.float32)
        )
        self.register_buffer(
            "variances", variances[: self.num_modes].to(device=target_device, dtype=torch.float32)
        )
        self.register_buffer("mask_padded", mask.to(device=target_device))

        d_matrix = self._compute_interaction_matrix()
        self.register_buffer("D", d_matrix)
        self.register_buffer("inv_Ca", torch.diag(1.0 / (self.variances + 1e-12)))

        if self.cache_path is not None:
            self.save_cache(self.cache_path)

    @property
    def device(self) -> torch.device:
        """Current device of the reconstructor buffers."""
        return self.kl_modes.device

    def _init_from_cache(
        self,
        cache_path: Path,
        wfs: SHWFSWeightedCentroid | None,
        target_device: torch.device,
    ) -> None:
        """Load cached calibration buffers onto ``target_device`` and validate metadata."""
        payload = torch.load(cache_path, map_location=target_device, weights_only=True)
        required_keys = {"I_ref", "subap_mask", "D", "variances", "kl_modes", "mask_padded", "metadata"}
        missing = required_keys - set(payload.keys())
        if missing:
            raise ValueError(f"Calibration cache {cache_path} is missing keys: {sorted(missing)}")

        meta = payload["metadata"]
        required_meta = {"n_subaps", "num_modes", "crlb", "signal", "sigma_ron"}
        missing_meta = required_meta - set(meta.keys())
        if missing_meta:
            raise ValueError(
                f"Calibration cache {cache_path} metadata missing keys: {sorted(missing_meta)}"
            )

        if int(meta["num_modes"]) != self.num_modes:
            raise ValueError(
                f"Cache metadata num_modes={meta['num_modes']} does not match num_modes={self.num_modes}"
            )
        if bool(meta["crlb"]) != self.CRLB:
            raise ValueError(
                f"Cache metadata crlb={meta['crlb']} does not match CRLB={self.CRLB}"
            )
        if bool(meta["signal"]) != self.signal:
            raise ValueError(
                f"Cache metadata signal={meta['signal']} does not match signal={self.signal}"
            )

        n_subaps = int(meta["n_subaps"])
        sigma_ron = float(meta["sigma_ron"])

        if wfs is not None:
            if wfs.n_side != n_subaps:
                raise ValueError(
                    f"Cache metadata n_subaps={n_subaps} does not match wfs.n_side={wfs.n_side}"
                )
            if not math.isclose(wfs.sigma_ron, sigma_ron, rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError(
                    f"Cache metadata sigma_ron={sigma_ron} does not match wfs.sigma_ron={wfs.sigma_ron}"
                )
            wfs = wfs.to(target_device)
            i_ref_cached = payload["I_ref"].to(device=target_device, dtype=torch.float32)
            subap_mask_cached = payload["subap_mask"].to(device=target_device, dtype=torch.bool)
            wfs.I_ref.copy_(i_ref_cached)
            wfs.subap_mask.copy_(subap_mask_cached)
            ref_3d = i_ref_cached.reshape(wfs.N_sa, wfs.H, wfs.W)
            dy, dx = torch.gradient(ref_3d, dim=(1, 2))
            wfs.Q.copy_(torch.stack([-dx.flatten(1), -dy.flatten(1)], dim=-1))
            self.wfs = wfs
        else:
            n_sa = n_subaps * n_subaps
            i_ref_cached = payload["I_ref"].to(device=target_device, dtype=torch.float32)
            subap_mask_cached = payload["subap_mask"].to(device=target_device, dtype=torch.bool)
            if "subap_h" in meta and "subap_w" in meta:
                subap_h = int(meta["subap_h"])
                subap_w = int(meta["subap_w"])
            else:
                side = math.isqrt(i_ref_cached.shape[1])
                if side * side != i_ref_cached.shape[1]:
                    raise ValueError(
                        "Cannot infer non-square subaperture dimensions without subap_h/subap_w metadata."
                    )
                subap_h = subap_w = side

            wfs = SHWFSWeightedCentroid(
                ref_templates=i_ref_cached.reshape(n_sa, subap_h, subap_w),
                sigma_ron=sigma_ron,
                subap_mask=subap_mask_cached,
                device=target_device,
                threshold_sigma=float(meta.get("threshold_sigma", 3.0)),
                threshold_fraction=float(meta.get("threshold_fraction", 0.05)),
            )
            wfs.I_ref.copy_(i_ref_cached)
            ref_3d = i_ref_cached.reshape(wfs.N_sa, wfs.H, wfs.W)
            dy, dx = torch.gradient(ref_3d, dim=(1, 2))
            wfs.Q.copy_(torch.stack([-dx.flatten(1), -dy.flatten(1)], dim=-1))
            self.wfs = wfs

        kl_cached = payload["kl_modes"].to(device=target_device, dtype=torch.float32)
        var_cached = payload["variances"].to(device=target_device, dtype=torch.float32)
        mask_cached = payload["mask_padded"].to(device=target_device)
        d_cached = payload["D"].to(device=target_device, dtype=torch.float32)

        self.register_buffer("kl_modes", kl_cached[: self.num_modes])
        self.register_buffer("variances", var_cached[: self.num_modes])
        self.register_buffer("mask_padded", mask_cached)
        self.register_buffer("D", d_cached)
        self.register_buffer("inv_Ca", torch.diag(1.0 / (self.variances + 1e-12)))

    def save_cache(self, cache_path: str | Path) -> Path:
        """Atomically save calibrated buffers and metadata to ``cache_path``."""
        path = Path(cache_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "I_ref": self.wfs.I_ref.detach().cpu(),
            "subap_mask": self.wfs.subap_mask.detach().cpu(),
            "D": self.D.detach().cpu(),
            "variances": self.variances.detach().cpu(),
            "kl_modes": self.kl_modes.detach().cpu(),
            "mask_padded": self.mask_padded.detach().cpu(),
            "metadata": {
                "n_subaps": int(self.wfs.n_side),
                "num_modes": int(self.num_modes),
                "crlb": bool(self.CRLB),
                "signal": bool(self.signal),
                "sigma_ron": float(self.wfs.sigma_ron),
                "subap_h": int(self.wfs.H),
                "subap_w": int(self.wfs.W),
                "threshold_sigma": float(self.wfs.threshold_sigma),
                "threshold_fraction": float(self.wfs.threshold_fraction),
                "grid_size": [int(self.mask_padded.shape[0]), int(self.mask_padded.shape[1])],
            },
        }
        fd, tmp_name = tempfile.mkstemp(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            torch.save(payload, tmp_path)
            os.replace(tmp_path, path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink()
            raise
        return path

    def _compute_interaction_matrix(self) -> torch.Tensor:
        """Calibrate ``[2 * N_valid, num_modes]`` interaction matrix ``D`` via chunked WLS."""
        a_basis = self.kl_modes[: self.num_modes].reshape(self.num_modes, -1).T
        max_samples = self.max_calib_samples
        n_valid = int(self.wfs.subap_mask.sum().item())
        if n_valid == 0:
            raise ValueError("Cannot calibrate interaction matrix with zero active subapertures.")

        gathered_outputs = torch.zeros(
            (self.num_modes, max_samples), device=self.device, dtype=torch.float32
        )
        gathered_slopes = torch.zeros(
            (max_samples, n_valid, 2), device=self.device, dtype=torch.float32
        )
        gathered_vars = torch.zeros(
            (max_samples, n_valid, 2), device=self.device, dtype=torch.float32
        )
        total_samples = 0

        with torch.no_grad():
            for batch in self.loader:
                if len(batch) == 2:
                    if self.signal:
                        raise ValueError(
                            "signal=True requires 3-tuple batches (frame, signal_frame, phase)."
                        )
                    frame, gt = batch
                    signal_frame = None
                elif len(batch) == 3:
                    frame, signal_frame, gt = batch
                else:
                    raise ValueError(
                        f"Expected 2-tuple or 3-tuple batch from loader, got length {len(batch)}"
                    )

                batch_size = int(frame.shape[0])
                selected = signal_frame if self.signal else frame
                frame_wfs = self.wfs._normalize_frames(selected)

                b_target = gt.to(device=self.device, dtype=torch.float32).reshape(batch_size, -1).T
                solution = _safe_lstsq(a_basis, b_target)
                slopes = self.wfs(frame_wfs, return_shift=True)

                if self.CRLB:
                    cov_active = self.compute_centroid_noise_covariance_CRLB(frame_wfs)
                else:
                    cov_active = self.compute_centroid_noise_covariance(frame_wfs)

                batch_vars = torch.stack(
                    [cov_active[:, :, 0, 0], cov_active[:, :, 1, 1]], dim=-1
                )

                remaining = max_samples - total_samples
                take = min(batch_size, remaining)
                end_idx = total_samples + take
                gathered_outputs[:, total_samples:end_idx] = solution[:, :take]
                gathered_slopes[total_samples:end_idx] = slopes[:take]
                gathered_vars[total_samples:end_idx] = batch_vars[:take]
                total_samples = end_idx

                if total_samples >= max_samples:
                    break

        if total_samples == 0:
            raise ValueError("Calibration loader yielded 0 samples.")

        a_coefs = gathered_outputs[:, :total_samples]
        s_reordered = gathered_slopes[:total_samples].permute(0, 2, 1).reshape(total_samples, -1)
        vars_reordered = gathered_vars[:total_samples].permute(0, 2, 1).reshape(total_samples, -1)

        weights_t = (1.0 / (vars_reordered + 1e-12)).t()  # [2 * N_valid, N_samples]
        slopes_t = s_reordered.t()  # [2 * N_valid, N_samples]

        n_slopes = 2 * n_valid
        slope_chunk_size = 32
        d_chunks: list[torch.Tensor] = []
        eye_reg = (
            torch.eye(self.num_modes, device=self.device, dtype=torch.float32).unsqueeze(0) * 1e-6
        )

        for start_idx in range(0, n_slopes, slope_chunk_size):
            end_idx = min(start_idx + slope_chunk_size, n_slopes)
            w_t_chunk = weights_t[start_idx:end_idx]
            s_t_chunk = slopes_t[start_idx:end_idx]

            a_weighted_chunk = a_coefs.unsqueeze(0) * w_t_chunk.unsqueeze(1)
            m_denom_chunk = torch.matmul(a_weighted_chunk, a_coefs.t()) + eye_reg
            m_num_chunk = torch.matmul(a_weighted_chunk, s_t_chunk.unsqueeze(-1))

            d_chunk = _safe_solve(m_denom_chunk, m_num_chunk).squeeze(-1)
            d_chunks.append(d_chunk)

        return torch.cat(d_chunks, dim=0)

    def compute_centroid_noise_covariance_CRLB(self, full_frames: torch.Tensor) -> torch.Tensor:
        """Compute Fisher CRLB centroiding noise covariance ``[B, N_valid, 2, 2]``."""
        i_meas_all = self.wfs.extract_subapertures(full_frames).flatten(2)
        i_meas = i_meas_all[:, self.wfs.subap_mask, :]  # [B, N_valid, Npix]

        n_photons = i_meas.sum(dim=-1, keepdim=True).clamp_min(1.0)
        i_ref_active = self.wfs.I_ref[self.wfs.subap_mask]  # [N_valid, Npix]
        q_active = self.wfs.Q[self.wfs.subap_mask]  # [N_valid, Npix, 2]

        n_inv = 1.0 / (n_photons * i_ref_active.unsqueeze(0) + self.wfs.sigma_r2)
        fisher = torch.einsum("sni,bsn,snj->bsij", q_active, n_inv, q_active)
        return _safe_inv(fisher) / (n_photons.unsqueeze(-1) ** 2)

    def compute_centroid_noise_covariance(self, full_frames: torch.Tensor) -> torch.Tensor:
        """Compute analytical delta-method TWCoG centroiding noise covariance ``[B, N_valid, 2, 2]``."""
        i_meas_all = self.wfs.extract_subapertures(full_frames).flatten(2)
        batch_size = i_meas_all.shape[0]
        i_meas = i_meas_all[:, self.wfs.subap_mask, :]  # [B, N_valid, Npix]

        n_photons = i_meas.sum(dim=-1, keepdim=True).clamp_min(1.0)
        w = self.wfs.I_ref[self.wfs.subap_mask]
        x = self.wfs.grid_x
        y = self.wfs.grid_y

        sigma2 = n_photons * w.unsqueeze(0) + self.wfs.sigma_r2
        w2_sigma2 = (w.unsqueeze(0) ** 2) * sigma2

        cov_n_xx = (w2_sigma2 * (x ** 2).view(1, 1, -1)).sum(dim=-1)
        cov_n_yy = (w2_sigma2 * (y ** 2).view(1, 1, -1)).sum(dim=-1)
        cov_n_xy = (w2_sigma2 * (x * y).view(1, 1, -1)).sum(dim=-1)

        bg = i_meas_all[:, :, self.wfs.border_mask_flat].mean(dim=-1, keepdim=True)
        i_sub = i_meas - bg[:, self.wfs.subap_mask, :]

        thresh = torch.clamp(
            self.wfs.threshold_sigma * self.wfs.sigma_ron
            + self.wfs.threshold_fraction * i_sub.max(dim=-1, keepdim=True)[0],
            min=0.0,
        )
        i_thresh = torch.clamp(i_sub - thresh, min=0.0)

        denom = (w.unsqueeze(0) * i_thresh).sum(dim=-1)
        denom2 = denom.clamp_min(1e-12) ** 2

        gamma_s_active = self.wfs.gamma_s[0, self.wfs.subap_mask, :]
        gamma_sx = gamma_s_active[:, 0].unsqueeze(0)
        gamma_sy = gamma_s_active[:, 1].unsqueeze(0)

        cov_active = torch.zeros(
            (batch_size, gamma_s_active.shape[0], 2, 2),
            device=self.device,
            dtype=torch.float32,
        )
        cov_active[:, :, 0, 0] = cov_n_xx / (denom2 * (gamma_sx ** 2))
        cov_active[:, :, 1, 1] = cov_n_yy / (denom2 * (gamma_sy ** 2))
        cov_active[:, :, 0, 1] = cov_n_xy / (denom2 * (gamma_sx * gamma_sy))
        cov_active[:, :, 1, 0] = cov_active[:, :, 0, 1]
        return cov_active

    def reconstruct_coefficients(
        self, full_frames: torch.Tensor, slopes: torch.Tensor
    ) -> torch.Tensor:
        """Solve ``(D^T C_eta^-1 D + C_a^-1) a = D^T C_eta^-1 s`` for a batch."""
        if self.CRLB:
            cov_active = self.compute_centroid_noise_covariance_CRLB(full_frames)
        else:
            cov_active = self.compute_centroid_noise_covariance(full_frames)

        var_x = cov_active[:, :, 0, 0]
        var_y = cov_active[:, :, 1, 1]
        c_eta_diag = torch.cat([var_x, var_y], dim=1)
        inv_c_eta_diag = 1.0 / (c_eta_diag + 1e-12)

        d_weighted = inv_c_eta_diag.unsqueeze(-1) * self.D.unsqueeze(0)
        lhs_batch = torch.matmul(self.D.t().unsqueeze(0), d_weighted) + self.inv_Ca.unsqueeze(0)
        rhs_batch = torch.matmul(
            self.D.t().unsqueeze(0), (inv_c_eta_diag * slopes).unsqueeze(-1)
        )
        return _safe_solve(lhs_batch, rhs_batch).squeeze(-1)

    def reconstruct_phase_opd(self, a_coefs: torch.Tensor) -> torch.Tensor:
        """Project modal coefficients ``[B, num_modes]`` to pupil-masked OPD ``[B, 1, H, W]`` [um]."""
        kl = self.kl_modes[: self.num_modes]
        phase_opd = torch.tensordot(a_coefs.to(kl.dtype), kl, dims=([1], [0])).unsqueeze(1)
        pupil_mask = (self.mask_padded > 0).view(1, 1, *self.mask_padded.shape)
        return torch.where(pupil_mask, phase_opd, torch.zeros_like(phase_opd))

    def forward(self, full_frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct modal coefficients ``[B, M]`` and OPD maps ``[B, 1, H, W]`` [um]."""
        frames = self.wfs._normalize_frames(full_frames)
        slopes = self.wfs(frames, return_shift=True)
        batch_size = slopes.shape[0]
        slopes_flat = slopes.permute(0, 2, 1).reshape(batch_size, -1)

        a_coefs = self.reconstruct_coefficients(frames, slopes_flat)
        phase_rec_opd = self.reconstruct_phase_opd(a_coefs)
        return a_coefs, phase_rec_opd


def build_map_reconstructor(
    variant: str,
    pupil: torch.Tensor | None = None,
    n_subaps: int = 32,
    kl_modes: torch.Tensor | None = None,
    variances: torch.Tensor | None = None,
    loader: Any | None = None,
    *,
    sigma_ron: float = 1.6,
    signal: bool = False,
    num_modes: int = 1000,
    max_calib_samples: int = 20000,
    cache_path: str | Path | None = None,
    device: torch.device | str | None = None,
    threshold_sigma: float = 3.0,
    threshold_fraction: float = 0.05,
) -> SHWFSModalMAPLiveReconstructor:
    """Build or reload a ``map_twcog`` or ``map_crlb`` MAP wavefront reconstructor."""
    if variant not in {"map_twcog", "map_crlb"}:
        raise ValueError(
            f"Unsupported MAP reconstructor variant {variant!r}; expected 'map_twcog' or 'map_crlb'."
        )
    crlb = variant == "map_crlb"
    cache_file = Path(cache_path) if cache_path is not None else None

    if cache_file is not None and cache_file.exists():
        reconstructor = SHWFSModalMAPLiveReconstructor(
            loader=None,
            kl_modes=kl_modes,
            variances=variances,
            wfs=None,
            mask=pupil,
            signal=signal,
            CRLB=crlb,
            num_modes=num_modes,
            max_calib_samples=max_calib_samples,
            cache_path=cache_file,
            device=device,
        )
        if reconstructor.wfs.n_side != n_subaps:
            raise ValueError(
                f"Cached MAP n_subaps={reconstructor.wfs.n_side} does not match requested n_subaps={n_subaps}"
            )
        if not math.isclose(reconstructor.wfs.sigma_ron, float(sigma_ron), rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(
                f"Cached MAP sigma_ron={reconstructor.wfs.sigma_ron} does not match requested sigma_ron={sigma_ron}"
            )
        return reconstructor

    if loader is None or pupil is None or kl_modes is None or variances is None:
        raise ValueError(
            "loader, pupil, kl_modes, and variances are required to calibrate a MAP reconstructor without an existing cache."
        )

    target_device = torch.device(device) if device is not None else kl_modes.device
    pupil_dev = pupil.to(target_device)
    subap_mask = compute_subap_mask(pupil_dev, n_subaps)
    template_frame = calculate_average_frame(
        loader, use_signal_frame=signal, max_samples=max_calib_samples
    )
    templates = extract_subapertures(n_subaps, template_frame).to(target_device)
    wfs = SHWFSWeightedCentroid(
        ref_templates=templates,
        sigma_ron=sigma_ron,
        subap_mask=subap_mask.reshape(-1),
        device=target_device,
        threshold_sigma=threshold_sigma,
        threshold_fraction=threshold_fraction,
    )
    return SHWFSModalMAPLiveReconstructor(
        loader=loader,
        kl_modes=kl_modes,
        variances=variances,
        wfs=wfs,
        mask=pupil_dev,
        signal=signal,
        CRLB=crlb,
        num_modes=num_modes,
        max_calib_samples=max_calib_samples,
        cache_path=cache_file,
        device=target_device,
    )
