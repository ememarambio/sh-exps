"""Unit tests for ViT attention extraction, Q2S plotting, and encoder-to-decoder rollout."""

from __future__ import annotations

import matplotlib.pyplot as plt
import torch

from ultimate_project.models.densevit import AttentionExtractor, ViT5encoder, denseViT5
from ultimate_project.visualization.attention import (
    compute_attention_rollout,
    plot_q2s_attention,
)


def _make_circular_pupil(size: int = 320, inner_r: float = 0.3, outer_r: float = 0.9) -> torch.Tensor:
    coords = torch.linspace(-1.0, 1.0, size)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    rr = torch.sqrt(xx * xx + yy * yy)
    return ((rr >= inner_r) & (rr <= outer_r)).float()


def test_q2s_plotting_and_rollout_mini_vit() -> None:
    torch.manual_seed(0)
    pupil = _make_circular_pupil(320)
    n_subaps = 8
    encoder = ViT5encoder(
        img_size=8 * n_subaps,
        nSubaps=n_subaps,
        in_chans=1,
        embed_dim=16,
        depth=2,
        num_heads=2,
        mlp_ratio=2.0,
        num_registers=4,
    )
    model = denseViT5(
        encoder=encoder,
        pupil_map=pupil,
        embed_dim=16,
        num_heads=2,
        decoder_depth=2,
    )
    model.eval()

    x = torch.randn(1, 1, 64, 64)
    with torch.no_grad():
        with AttentionExtractor(model) as ext:
            _ = model(x)

    enc_attns = [a for a in ext.saved_attentions if "encoder" in a["name"]]
    dec_attns = [a for a in ext.saved_attentions if "decoder" in a["name"]]
    assert len(enc_attns) == 2
    assert len(dec_attns) == 2

    rollout = compute_attention_rollout(ext, nSubaps=n_subaps)
    assert rollout is not None
    assert rollout.shape == (320 * 320, n_subaps * n_subaps)
    assert torch.isfinite(rollout).all()
    assert (rollout >= 0.0).all()
    torch.testing.assert_close(
        rollout.sum(dim=-1),
        torch.ones(320 * 320, dtype=rollout.dtype),
        atol=1e-5,
        rtol=1e-5,
    )

    out = plot_q2s_attention(ext, query_pixel_idx=100, out_hw=(320, 320), nSubaps=n_subaps, show=False)
    assert out is not None
    fig, axes = out
    assert len(axes) == 2
    assert len(fig.axes) == 4  # 2 head plots + 2 colorbars
    plt.close(fig)

    # Empty extractor returns None cleanly
    empty_ext = AttentionExtractor(model)
    assert plot_q2s_attention(empty_ext, query_pixel_idx=0, out_hw=(320, 320), nSubaps=n_subaps, show=False) is None
    assert compute_attention_rollout(empty_ext, nSubaps=n_subaps) is None


def test_attention_extractor_default_depths_12_and_3() -> None:
    torch.manual_seed(1)
    pupil = _make_circular_pupil(320)
    n_subaps = 8
    encoder = ViT5encoder(
        img_size=8 * n_subaps,
        nSubaps=n_subaps,
        in_chans=1,
        embed_dim=24,
        depth=12,
        num_heads=6,
        mlp_ratio=2.0,
        num_registers=4,
    )
    model = denseViT5(
        encoder=encoder,
        pupil_map=pupil,
        embed_dim=24,
        num_heads=6,
        decoder_depth=3,
    )
    model.eval()

    x = torch.randn(1, 1, 64, 64)
    with torch.no_grad():
        with AttentionExtractor(model) as ext:
            _ = model(x)

    enc_attns = [a for a in ext.saved_attentions if "encoder" in a["name"]]
    dec_attns = [a for a in ext.saved_attentions if "decoder" in a["name"]]
    assert len(enc_attns) == 12
    assert len(dec_attns) == 3

    rollout = compute_attention_rollout(ext, nSubaps=n_subaps)
    assert rollout is not None
    assert rollout.shape == (320 * 320, n_subaps * n_subaps)
    torch.testing.assert_close(
        rollout.sum(dim=-1),
        torch.ones(320 * 320, dtype=rollout.dtype),
        atol=1e-5,
        rtol=1e-5,
    )
