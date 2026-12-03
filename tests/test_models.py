"""Unit, physics, and SPIE 2026 checkpoint tests for neural (ViT, U-Net) reconstructors."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

import ultimate_project.models as models_pkg
import ultimate_project.models.unet as unet_module
from ultimate_project.data.loaders import build_test_loader
from ultimate_project.data.stats import DatasetStats
from ultimate_project.evaluation.metrics import (
    calculate_marechal_strehl,
    calculate_piston_removed_mse,
)
from ultimate_project.models import (
    MODEL_CHOICES,
    AttentionExtractor,
    DensePhaseUNet,
    FourierPosEmbed,
    ViT5Block,
    ViT5decoder,
    ViT5encoder,
    build_model,
    denseViT5,
)
from ultimate_project.models.densevit import RotaryEmbedding, ViT5Attention


REPO_ROOT = Path(__file__).resolve().parent.parent
PUPIL_PATH = REPO_ROOT / "pupil.npy"
VIT_CKPT_PATH = REPO_ROOT / "32x32_shwfs" / "vit" / "epoch-0011.pt"
UNET_CKPT_PATH = REPO_ROOT / "32x32_shwfs" / "unet" / "epoch-0011.pt"
SHARD_6999_PATH = REPO_ROOT / "32x32_shwfs" / "shards" / "data-6999.tar"
STATS_32_PATH = REPO_ROOT / "32x32_shwfs" / "wds_stats.txt"


def _make_circular_pupil(size: int = 320, inner_r: float = 0.3, outer_r: float = 0.9) -> torch.Tensor:
    coords = torch.linspace(-1.0, 1.0, size)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    rr = torch.sqrt(xx * xx + yy * yy)
    return ((rr >= inner_r) & (rr <= outer_r)).float()


# ---------------------------------------------------------------------------
# Deep-Learning Reconstructors (denseViT5 & DensePhaseUNet)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_subap", [8, 16, 20, 32])
def test_vit_forward_shape_and_outside_pupil_zero(n_subap: int) -> None:
    torch.manual_seed(0)
    pupil = _make_circular_pupil(320)
    img_size = 8 * n_subap
    encoder = ViT5encoder(
        img_size=img_size,
        nSubaps=n_subap,
        in_chans=1,
        embed_dim=16,
        depth=1,
        num_heads=2,
        mlp_ratio=2.0,
        num_registers=4,
    )
    model = denseViT5(
        encoder=encoder,
        pupil_map=pupil,
        embed_dim=16,
        num_heads=2,
    )
    assert model.decoder.depth == 3

    x = torch.randn(2, 1, img_size, img_size)
    with torch.no_grad():
        out = model(x)

    assert out.shape == (2, 1, 320, 320)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()

    outside = pupil <= 0.0
    assert outside.any()
    assert torch.all(out[:, 0, outside] == 0.0)


def test_vit_default_paper_config_and_rope_equivalence() -> None:
    pupil = _make_circular_pupil(32)
    encoder = ViT5encoder(
        img_size=64,
        nSubaps=8,
        in_chans=1,
        embed_dim=144,
        depth=12,
        num_heads=6,
        num_registers=4,
    )
    model = denseViT5(
        encoder=encoder,
        pupil_map=pupil,
        embed_dim=144,
        num_heads=6,
    )
    assert model.encoder.embed_dim == 144
    assert model.encoder.depth == 12
    assert model.encoder.num_heads == 6
    assert model.encoder.num_registers == 4
    assert model.decoder.depth == 3

    # Verify algebraic equivalence between base=1e-4 / 1e-3 and Paper Eq. (4)
    half = (144 // 6) // 2  # 12
    patch_rope = RotaryEmbedding(half, base=1e-4)
    reg_rope = RotaryEmbedding(half, base=1e-3)
    d = torch.arange(0, half // 2, dtype=torch.float32)
    torch.testing.assert_close(patch_rope.inv_freq, (10.0**4) ** (-2.0 * d / half))
    torch.testing.assert_close(reg_rope.inv_freq, (10.0**3) ** (-2.0 * d / half))


def test_vit_attention_extractor_captures_and_restores() -> None:
    torch.manual_seed(1)
    pupil = _make_circular_pupil(16)
    encoder = ViT5encoder(
        img_size=64,
        nSubaps=8,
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
        decoder_depth=3,
    )
    model.eval()

    attn_modules = {
        name: mod for name, mod in model.named_modules() if isinstance(mod, ViT5Attention)
    }
    original_forwards = {name: mod.forward for name, mod in attn_modules.items()}

    x = torch.randn(2, 1, 64, 64)
    with torch.no_grad():
        with AttentionExtractor(model) as ext:
            out_extracted = model(x)

        for name, mod in attn_modules.items():
            assert mod.forward == original_forwards[name]

        out_after = model(x)

    torch.testing.assert_close(out_extracted, out_after)

    enc_attns = [item for item in ext.saved_attentions if "encoder" in item["name"]]
    dec_attns = [item for item in ext.saved_attentions if "decoder" in item["name"]]
    assert len(enc_attns) == 2
    assert len(dec_attns) == 3

    for item in enc_attns:
        assert item["weights"].shape == (2, 2, 64 + 4, 64 + 4)
        assert item["weights"].device.type == "cpu"
    for item in dec_attns:
        assert item["weights"].shape == (2, 2, 16 * 16, 64)
        assert item["weights"].device.type == "cpu"

    # Subsequent forward outside context must not record into saved_attentions
    assert len(ext.saved_attentions) == 5


def test_vit_state_dict_keys_and_strict_roundtrip() -> None:
    pupil = _make_circular_pupil(32)
    encoder = ViT5encoder(
        img_size=64,
        nSubaps=8,
        in_chans=1,
        embed_dim=16,
        depth=1,
        num_heads=2,
        mlp_ratio=2.0,
        num_registers=4,
    )
    model = denseViT5(encoder=encoder, pupil_map=pupil, embed_dim=16, num_heads=2)
    sd = model.state_dict()

    expected_persistent = {
        "memory_coords_base",
        "decoder.query_embed.pupil_map",
        "decoder.query_embed.query_coords",
        "decoder.query_embed.valid_base",
    }
    assert expected_persistent.issubset(sd.keys())

    # Non-persistent buffers must not appear in state_dict
    non_persistent_fragments = (
        "inv_freq",
        "freq_bands_x",
        "freq_bands_y",
        "coords_feat",
        "patch_coords",
    )
    for key in sd:
        assert not any(
            key.endswith(frag) for frag in non_persistent_fragments
        ), f"Unexpected buffer in state_dict: {key}"
    assert "decoder.query_embed.pos_embed.coords" not in sd
    assert "encoder.pos_embed.coords" not in sd

    model_clone = denseViT5(
        encoder=ViT5encoder(
            img_size=64,
            nSubaps=8,
            in_chans=1,
            embed_dim=16,
            depth=1,
            num_heads=2,
            mlp_ratio=2.0,
            num_registers=4,
        ),
        pupil_map=pupil,
        embed_dim=16,
        num_heads=2,
    )
    incompatible = model_clone.load_state_dict(sd, strict=True)
    assert incompatible.missing_keys == []
    assert incompatible.unexpected_keys == []


@pytest.mark.parametrize("n_subap", [8, 16, 20, 32])
def test_unet_forward_shape_and_outside_pupil_zero(n_subap: int) -> None:
    torch.manual_seed(0)
    pupil = _make_circular_pupil(320)
    # Place sub-threshold nonzero values outside the main annulus to test > 0.1 threshold
    pupil_with_low = pupil.clone()
    pupil_with_low[0:5, 0:5] = 0.05

    model = DensePhaseUNet(nSubaps=n_subap)
    assert model.base_ch == 18

    img_size = 8 * n_subap
    x = torch.randn(2, 1, img_size, img_size)
    with torch.no_grad():
        out = model(x, pupil_with_low)

    assert out.shape == (2, 1, 320, 320)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()

    outside = pupil_with_low <= 0.1
    assert outside.any()
    assert torch.all(out[:, 0, outside] == 0.0)


def test_unet_invalid_nsubaps_and_cleanup() -> None:
    assert not hasattr(unet_module, "build_param_matched_unet")
    with pytest.raises(ValueError, match="nSubaps"):
        DensePhaseUNet(nSubaps=12)

    model = DensePhaseUNet(base_ch=18, nSubaps=32)
    clone = DensePhaseUNet(base_ch=18, nSubaps=32)
    incompatible = clone.load_state_dict(model.state_dict(), strict=True)
    assert incompatible.missing_keys == []
    assert incompatible.unexpected_keys == []


@pytest.mark.parametrize("n_grid", [8, 16, 20, 32, 256, 320])
def test_fourier_pos_embed_non_aliased_full_aperture_and_nyquist(n_grid: int) -> None:
    pos = FourierPosEmbed((n_grid, n_grid), 32)
    assert pos.freq_bands_x[0].item() == pytest.approx(0.5)
    assert pos.freq_bands_y[0].item() == pytest.approx(0.5)
    assert pos.freq_bands_x[-1].item() <= 0.25 * n_grid
    assert pos.freq_bands_y[-1].item() <= 0.25 * n_grid

    # Every feature column must carry strictly positive spatial variance (no dead channels).
    assert pos.coords_feat.var(dim=0, unbiased=False).min().item() > 0.1

    # Full-aperture period-2.0 disambiguation across distinct cell centers without O(N^4) memory.
    if n_grid <= 32:
        assert torch.pdist(pos.coords_feat).min().item() > 1e-4
    x_row = pos.coords_feat[:n_grid]
    y_col = pos.coords_feat[::n_grid]
    assert torch.pdist(x_row).min().item() > 1e-4
    assert torch.pdist(y_col).min().item() > 1e-4

    opposite = torch.tensor([[-0.5, 0.0], [0.5, 0.0]], dtype=torch.float32)
    opp_feat = pos._coords_to_features(opposite)
    assert torch.linalg.vector_norm(opp_feat[0] - opp_feat[1]).item() > 1e-4

    # Power-of-2 grids hit exact cell-center Nyquist f = 0.25 * N_grid with sin-only checkerboard.
    if (n_grid & (n_grid - 1)) == 0:
        assert pos.freq_bands_x[-1].item() == pytest.approx(0.25 * n_grid)
        assert pos.raw_dim == 4 * len(pos.freq_bands_x) - 2
        nyq_x_col = pos.raw_dim // 2 - 1
        expected_checkerboard = (-1.0) ** torch.arange(n_grid, dtype=torch.float32)
        torch.testing.assert_close(x_row[:, nyq_x_col], expected_checkerboard, atol=1e-6, rtol=0.0)
    else:
        assert pos.raw_dim == 4 * len(pos.freq_bands_x)


@pytest.mark.skipif(
    not (UNET_CKPT_PATH.exists() and PUPIL_PATH.exists()),
    reason="SPIE 2026 UNet checkpoint or pupil.npy not present",
)
def test_unet_loads_spie2026_checkpoint_strict() -> None:
    pupil = torch.from_numpy(np.load(PUPIL_PATH)).float()
    model = DensePhaseUNet(base_ch=18, nSubaps=32)
    ckpt = torch.load(UNET_CKPT_PATH, map_location="cpu", weights_only=False)
    incompatible = model.load_state_dict(ckpt["model"], strict=True)
    assert incompatible.missing_keys == []
    assert incompatible.unexpected_keys == []

    model.eval()
    x = torch.zeros(1, 1, 256, 256)
    with torch.no_grad():
        out = model(x, pupil)
    assert out.shape == (1, 1, 320, 320)
    assert torch.isfinite(out).all()
    assert torch.all(out[0, 0, pupil <= 0.1] == 0.0)


@pytest.mark.skipif(
    not (
        UNET_CKPT_PATH.exists()
        and PUPIL_PATH.exists()
        and SHARD_6999_PATH.exists()
        and STATS_32_PATH.exists()
    ),
    reason="Local 32x32 SPIE 2026 shard, stats, pupil, or U-Net checkpoint not present",
)
def test_spie2026_checkpoints_real_shard_rmse_sanity() -> None:
    """Trained SPIE 2026 U-Net checkpoint physically reduces OPD wavefront error on real test frames."""
    pupil = torch.from_numpy(np.load(PUPIL_PATH)).float()
    stats = DatasetStats.from_file(STATS_32_PATH)
    loader = build_test_loader(
        shards=SHARD_6999_PATH,
        stats=stats,
        batch_size=2,
        num_workers=0,
        partial=True,
    )
    assert loader is not None
    frames, gt_phase = next(iter(loader))
    assert frames.shape == (2, 1, 256, 256)
    assert gt_phase.shape == (2, 1, 320, 320)

    open_loop_mse = calculate_piston_removed_mse(torch.zeros_like(gt_phase), gt_phase, pupil)
    open_loop_rmse = open_loop_mse.sqrt()
    open_loop_strehl = calculate_marechal_strehl(open_loop_mse)
    assert torch.all(open_loop_rmse > 0.05)

    unet = build_model("unet", n_subaps=32, base_ch=18)
    unet_ckpt = torch.load(UNET_CKPT_PATH, map_location="cpu", weights_only=False)
    unet.load_state_dict(unet_ckpt["model"], strict=True)
    unet.eval()

    with torch.no_grad():
        unet_pred = unet(frames, pupil.unsqueeze(0).expand(2, -1, -1))

    recon_mse = calculate_piston_removed_mse(unet_pred, gt_phase, pupil)
    recon_rmse = recon_mse.sqrt()
    strehl = calculate_marechal_strehl(recon_mse)
    assert torch.all(recon_rmse < 0.35 * open_loop_rmse)
    assert torch.all(strehl > open_loop_strehl)
    assert torch.all((strehl > 0.05) & (strehl <= 1.0))


# ---------------------------------------------------------------------------
# Neural Model Registry & Factory
# ---------------------------------------------------------------------------


def test_registry_exports_and_build_model() -> None:
    assert not (REPO_ROOT / "src" / "ultimate_project" / "models" / "shvit.py").exists()
    assert not (REPO_ROOT / "src" / "ultimate_project" / "models" / "linear.py").exists()
    assert MODEL_CHOICES == ("vit", "unet")

    for name in (
        "denseViT5",
        "ViT5encoder",
        "ViT5decoder",
        "ViT5Block",
        "FourierPosEmbed",
        "AttentionExtractor",
        "DensePhaseUNet",
        "PSFReconstructionTransformer",
        "TubeMaskPretrainer",
        "build_model",
    ):
        assert hasattr(models_pkg, name)

    for removed_name in (
        "SHWFSWeightedCentroid",
        "SHWFSModalMAPLiveReconstructor",
        "build_map_reconstructor",
        "calculate_average_frame",
        "compute_subap_mask",
        "extract_subapertures",
    ):
        assert not hasattr(models_pkg, removed_name)

    pupil = _make_circular_pupil(320)
    n_subaps = 8
    x = torch.randn(2, 1, 8 * n_subaps, 8 * n_subaps)

    vit = build_model(
        "vit",
        n_subaps=n_subaps,
        pupil=pupil,
        embed_dim=16,
        encoder_depth=1,
        decoder_depth=3,
        num_heads=2,
        mlp_ratio=2.0,
    )
    assert isinstance(vit, denseViT5)
    vit_out = vit(x)
    assert vit_out.shape == (2, 1, 320, 320)
    assert torch.all(vit_out[:, 0, pupil <= 0.0] == 0.0)

    unet = build_model("unet", n_subaps=n_subaps, base_ch=18)
    assert isinstance(unet, DensePhaseUNet)
    unet_out = unet(x, pupil)
    assert unet_out.shape == (2, 1, 320, 320)
    assert torch.all(unet_out[:, 0, pupil <= 0.1] == 0.0)

    for bad_name in ("map_twcog", "map_crlb", "shvit", "unknown", ""):
        with pytest.raises(ValueError, match="Unsupported model"):
            build_model(bad_name)

    with pytest.raises(TypeError, match="subap_mask"):
        build_model("vit", n_subaps=n_subaps, pupil=pupil, subap_mask=torch.ones(8, 8, dtype=torch.bool))  # type: ignore[call-arg]

    with pytest.raises(TypeError, match="subap_mask"):
        denseViT5(
            encoder=ViT5encoder(img_size=64, nSubaps=8, in_chans=1, embed_dim=16, depth=1, num_heads=2),
            pupil_map=pupil,
            embed_dim=16,
            num_heads=2,
            subap_mask=torch.ones(8, 8, dtype=torch.bool),  # type: ignore[call-arg]
        )

