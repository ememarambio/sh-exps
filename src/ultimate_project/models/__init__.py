"""Wavefront reconstructor architectures and unified four-model factory."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from ultimate_project.models.densevit import (
    AttentionExtractor,
    FourierPosEmbed,
    ViT5Block,
    ViT5decoder,
    ViT5encoder,
    denseViT5,
)
from ultimate_project.models.linear import (
    SHWFSModalMAPLiveReconstructor,
    SHWFSWeightedCentroid,
    build_map_reconstructor,
    calculate_average_frame,
    compute_subap_mask,
    extract_subapertures,
)
from ultimate_project.models.psfr import (
    ExposureConfig,
    ExposureMemory,
    PSFReconstructionTransformer,
    TelemetryAdapter,
)
from ultimate_project.models.psfr_pretrain import TubeMaskPretrainer
from ultimate_project.models.unet import DensePhaseUNet

MODEL_CHOICES = ("vit", "unet", "map_twcog", "map_crlb")


def build_model(
    model_name: str,
    *,
    n_subaps: int = 32,
    pupil: torch.Tensor | Any | None = None,
    in_chans: int = 1,
    out_chans: int = 1,
    embed_dim: int = 144,
    encoder_depth: int = 12,
    decoder_depth: int = 3,
    num_heads: int = 6,
    num_registers: int = 4,
    mlp_ratio: float = 4.0,
    drop: float = 0.0,
    attn_drop: float = 0.0,
    layerscale_init: float = 1e-4,
    rope_base: float = 1e-4,
    reg_rope_base: float = 1e-3,
    subap_mask: torch.Tensor | None = None,
    base_ch: int = 18,
    kl_modes: torch.Tensor | None = None,
    variances: torch.Tensor | None = None,
    loader: Any | None = None,
    wfs: SHWFSWeightedCentroid | None = None,
    sigma_ron: float = 1.6,
    signal: bool = False,
    num_modes: int = 1000,
    max_calib_samples: int = 20000,
    cache_path: str | Path | None = None,
    device: torch.device | str | None = None,
    threshold_sigma: float = 3.0,
    threshold_fraction: float = 0.05,
) -> nn.Module:
    """Construct one of the four supported wavefront reconstructor models.

    Supported identifiers: ``vit``, ``unet``, ``map_twcog``, ``map_crlb``.
    """
    if model_name not in MODEL_CHOICES:
        raise ValueError(
            f"Unsupported model {model_name!r}; expected one of {MODEL_CHOICES}."
        )

    if model_name == "vit":
        if pupil is None:
            raise ValueError("pupil must be provided when building 'vit'.")
        encoder = ViT5encoder(
            img_size=8 * n_subaps,
            nSubaps=n_subaps,
            in_chans=in_chans,
            embed_dim=embed_dim,
            depth=encoder_depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            drop=drop,
            attn_drop=attn_drop,
            num_registers=num_registers,
            layerscale_init=layerscale_init,
            rope_base=rope_base,
            reg_rope_base=reg_rope_base,
        )
        model = denseViT5(
            encoder=encoder,
            pupil_map=pupil,
            embed_dim=embed_dim,
            num_heads=num_heads,
            decoder_depth=decoder_depth,
            subap_mask=subap_mask,
        )
        return model.to(device) if device is not None else model

    if model_name == "unet":
        model = DensePhaseUNet(
            in_chans=in_chans,
            out_chans=out_chans,
            base_ch=base_ch,
            nSubaps=n_subaps,
        )
        return model.to(device) if device is not None else model

    if wfs is not None and (cache_path is None or not Path(cache_path).exists()):
        if pupil is None or kl_modes is None or variances is None or loader is None:
            raise ValueError(
                "pupil, kl_modes, variances, and loader are required to calibrate a MAP model."
            )
        return SHWFSModalMAPLiveReconstructor(
            loader=loader,
            kl_modes=kl_modes,
            variances=variances,
            wfs=wfs,
            mask=pupil,
            signal=signal,
            CRLB=(model_name == "map_crlb"),
            num_modes=num_modes,
            max_calib_samples=max_calib_samples,
            cache_path=cache_path,
            device=device,
        )

    return build_map_reconstructor(
        variant=model_name,
        pupil=pupil,
        n_subaps=n_subaps,
        kl_modes=kl_modes,
        variances=variances,
        loader=loader,
        sigma_ron=sigma_ron,
        signal=signal,
        num_modes=num_modes,
        max_calib_samples=max_calib_samples,
        cache_path=cache_path,
        device=device,
        threshold_sigma=threshold_sigma,
        threshold_fraction=threshold_fraction,
    )


__all__ = [
    "MODEL_CHOICES",
    "AttentionExtractor",
    "DensePhaseUNet",
    "ExposureConfig",
    "ExposureMemory",
    "FourierPosEmbed",
    "PSFReconstructionTransformer",
    "SHWFSModalMAPLiveReconstructor",
    "SHWFSWeightedCentroid",
    "TelemetryAdapter",
    "TubeMaskPretrainer",
    "ViT5Block",
    "ViT5decoder",
    "ViT5encoder",
    "build_map_reconstructor",
    "build_model",
    "calculate_average_frame",
    "compute_subap_mask",
    "denseViT5",
    "extract_subapertures",
]
