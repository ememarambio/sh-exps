"""Wavefront reconstructor architectures and neural model factory."""

from __future__ import annotations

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
from ultimate_project.models.psfr import (
    ExposureConfig,
    ExposureMemory,
    FieldPSFDecoder,
    PSFReconstructionTransformer,
    TelemetryAdapter,
    UnifiedPSFCrossAttention,
    UnifiedPSFQueryBlock,
    UnifiedVeranFieldPSFDecoder,
    VeranFieldPSFDecoder,
)
from ultimate_project.models.psfr_pretrain import TubeMaskPretrainer
from ultimate_project.models.unet import DensePhaseUNet

MODEL_CHOICES = ("vit", "unet")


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
    base_ch: int = 18,
    device: torch.device | str | None = None,
) -> nn.Module:
    """Construct one of the supported neural wavefront reconstructors (``vit`` or ``unet``)."""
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
        )
        return model.to(device) if device is not None else model

    model = DensePhaseUNet(
        in_chans=in_chans,
        out_chans=out_chans,
        base_ch=base_ch,
        nSubaps=n_subaps,
    )
    return model.to(device) if device is not None else model


__all__ = [
    "MODEL_CHOICES",
    "AttentionExtractor",
    "DensePhaseUNet",
    "ExposureConfig",
    "ExposureMemory",
    "FieldPSFDecoder",
    "FourierPosEmbed",
    "PSFReconstructionTransformer",
    "TelemetryAdapter",
    "TubeMaskPretrainer",
    "UnifiedPSFCrossAttention",
    "UnifiedPSFQueryBlock",
    "UnifiedVeranFieldPSFDecoder",
    "VeranFieldPSFDecoder",
    "ViT5Block",
    "ViT5decoder",
    "ViT5encoder",
    "build_model",
    "denseViT5",
]
