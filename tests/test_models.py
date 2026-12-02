"""Unit, physics, and SPIE 2026 checkpoint tests for DL (ViT, U-Net) and MAP reconstructors."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import ultimate_project.models as models_pkg
import ultimate_project.models.linear as linear_module
import ultimate_project.models.unet as unet_module
from ultimate_project.data.loaders import build_test_loader
from ultimate_project.data.stats import DatasetStats
from ultimate_project.evaluation.metrics import (
    calculate_marechal_strehl,
    calculate_piston_removed_mse,
    pupil_masked_mse,
)
from ultimate_project.models import (
    MODEL_CHOICES,
    AttentionExtractor,
    DensePhaseUNet,
    FourierPosEmbed,
    SHWFSModalMAPLiveReconstructor,
    SHWFSWeightedCentroid,
    ViT5Block,
    ViT5decoder,
    ViT5encoder,
    build_model,
    calculate_average_frame,
    compute_subap_mask,
    denseViT5,
    extract_subapertures,
)
from ultimate_project.models.densevit import RotaryEmbedding, ViT5Attention
from ultimate_project.models.linear import build_map_reconstructor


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


def _make_gaussian_spots(
    batch_size: int,
    n_subaps: int,
    subap_size: int,
    shifts: torch.Tensor | None = None,
    flux: float = 1000.0,
    bg: float = 2.0,
) -> torch.Tensor:
    """Synthesize tiled SHWFS frames [B, 1, n_subaps*subap_size, n_subaps*subap_size]."""
    n_sa = n_subaps * n_subaps
    coords = torch.arange(subap_size, dtype=torch.float32)
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")
    center = (subap_size - 1) / 2.0

    if shifts is None:
        shifts = torch.zeros((batch_size, n_sa, 2), dtype=torch.float32)

    dx = shifts[:, :, 0].view(batch_size, n_sa, 1, 1)
    dy = shifts[:, :, 1].view(batch_size, n_sa, 1, 1)

    sigma = 1.1
    spot = torch.exp(
        -((gx.view(1, 1, subap_size, subap_size) - (center + dx)) ** 2
          + (gy.view(1, 1, subap_size, subap_size) - (center + dy)) ** 2)
        / (2.0 * sigma**2)
    )
    spot = spot / spot.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12) * flux + bg
    tiled = (
        spot.view(batch_size, n_subaps, n_subaps, subap_size, subap_size)
        .permute(0, 1, 3, 2, 4)
        .reshape(batch_size, 1, n_subaps * subap_size, n_subaps * subap_size)
    )
    return tiled


def _make_smooth_pupil_basis(pupil: torch.Tensor, num_modes: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Create smooth piston-free orthonormal polynomial modes on active pupil pixels."""
    h, w = pupil.shape
    active = pupil > 0
    coords = torch.linspace(-1.0, 1.0, h, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    xa = xx[active]
    ya = yy[active]

    polys = [
        xa,
        ya,
        xa**2 - ya**2,
        2.0 * xa * ya,
        xa**2 + ya**2,
        xa * (xa**2 + ya**2),
        ya * (xa**2 + ya**2),
        xa**3 - 3.0 * xa * (ya**2),
        3.0 * (xa**2) * ya - ya**3,
        (xa**2 + ya**2) ** 2,
    ]
    if num_modes > len(polys):
        torch.manual_seed(42)
        for _ in range(num_modes - len(polys)):
            polys.append(torch.randn_like(xa))

    raw = torch.stack([p - p.mean() for p in polys[:num_modes]], dim=1)
    q, _ = torch.linalg.qr(raw, mode="reduced")
    # Re-project piston and re-orthonormalize so every mode has zero pupil mean.
    q = q - q.mean(dim=0, keepdim=True)
    q, _ = torch.linalg.qr(q, mode="reduced")

    modes = torch.zeros((num_modes, h, w), dtype=torch.float32)
    for k in range(num_modes):
        modes[k, active] = q[:, k]
    variances = torch.linspace(1.0, 0.2, num_modes, dtype=torch.float32)
    return modes, variances


def _make_physical_map_dataset(
    pupil: torch.Tensor,
    kl_modes: torch.Tensor,
    n_subaps: int = 8,
    subap_size: int = 8,
    n_batches: int = 2,
    batch_size: int = 4,
    three_tuple: bool = True,
    seed: int = 7,
    noise_std: float = 0.25,
    coef_scale: float = 15.0,
) -> list[tuple[torch.Tensor, ...]]:
    """Synthesize (frame, [signal_frame,] phase) batches whose spot shifts follow phase slopes."""
    gen = torch.Generator().manual_seed(seed)
    num_modes, grid_h, grid_w = kl_modes.shape
    assert grid_h % n_subaps == 0 and grid_w % n_subaps == 0
    patch_h = grid_h // n_subaps
    patch_w = grid_w // n_subaps

    batches: list[tuple[torch.Tensor, ...]] = []
    for _ in range(n_batches):
        coefs = coef_scale * torch.randn((batch_size, num_modes), generator=gen, dtype=torch.float32)
        phase_2d = torch.tensordot(coefs, kl_modes, dims=([1], [0]))  # [B, H, W]
        phase = phase_2d.unsqueeze(1)

        gy, gx = torch.gradient(phase_2d, dim=(1, 2))
        sx = F.avg_pool2d(gx.unsqueeze(1), kernel_size=(patch_h, patch_w), stride=(patch_h, patch_w))
        sy = F.avg_pool2d(gy.unsqueeze(1), kernel_size=(patch_h, patch_w), stride=(patch_h, patch_w))
        # Scale local wavefront slopes into sub-pixel spot displacements within [-0.6, 0.6] px.
        slope_gain = 18.0 * (grid_w / 320.0)
        shifts = torch.stack(
            [
                (slope_gain * sx).reshape(batch_size, -1),
                (slope_gain * sy).reshape(batch_size, -1),
            ],
            dim=-1,
        ).clamp(-0.75, 0.75)

        signal_frames = _make_gaussian_spots(
            batch_size, n_subaps, subap_size, shifts=shifts, flux=5000.0, bg=0.0
        )
        noise = torch.randn(signal_frames.shape, generator=gen, dtype=torch.float32) * noise_std
        noisy_frames = (signal_frames + 2.0 + noise).clamp_min(0.0)
        if three_tuple:
            batches.append((noisy_frames, signal_frames, phase))
        else:
            batches.append((noisy_frames, phase))
    return batches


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
        triplet=False,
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
# TWCoG Slope Estimation, Noise Covariances, MAP Linear, & Registry
# ---------------------------------------------------------------------------


def test_map_linear_cleanup_and_no_cuda_hardcoding() -> None:
    assert not hasattr(linear_module, "distance_matrix")
    assert not hasattr(SHWFSModalMAPLiveReconstructor, "reconstruct_phase")
    assert not (REPO_ROOT / "src" / "ultimate_project" / "models" / "shvit.py").exists()
    source = inspect.getsource(linear_module)
    assert '"cuda"' not in source and "'cuda'" not in source


def test_map_wcog_centroid_shapes_axes_and_4d_3d_equivalence() -> None:
    n_subaps = 8
    subap_size = 8
    pupil = _make_circular_pupil(320)
    subap_mask_2d = compute_subap_mask(pupil, n_subaps)
    n_valid = int(subap_mask_2d.sum().item())
    assert 0 < n_valid < n_subaps * n_subaps

    ref_frame = _make_gaussian_spots(1, n_subaps, subap_size, flux=5000.0, bg=0.0)
    ref_templates = extract_subapertures(n_subaps, ref_frame)
    assert ref_templates.shape == (n_subaps * n_subaps, subap_size, subap_size)

    wfs = SHWFSWeightedCentroid(ref_templates, subap_mask=subap_mask_2d)
    assert wfs.sigma_ron == pytest.approx(1.6)
    assert torch.all(wfs.gamma_s == 1.0)
    assert list(dict(wfs.named_buffers()).keys()).count("I_ref") == 1
    torch.testing.assert_close(wfs.I_ref.sum(dim=-1), torch.ones(n_subaps * n_subaps))

    # Sample 0: pure +x shift; Sample 1: pure -y shift; Sample 2: combined (+0.35, -0.25) shift
    shifts = torch.zeros((3, n_subaps * n_subaps, 2), dtype=torch.float32)
    shifts[0, :, 0] = 0.40
    shifts[1, :, 1] = -0.40
    shifts[2, :, 0] = 0.35
    shifts[2, :, 1] = -0.25

    frames_4d = _make_gaussian_spots(3, n_subaps, subap_size, shifts=shifts, flux=5000.0, bg=5.0)
    frames_3d = frames_4d.squeeze(1)

    out_4d = wfs(frames_4d, return_shift=True)
    out_3d = wfs(frames_3d, return_shift=True)
    assert out_4d.shape == (3, n_valid, 2)
    assert out_3d.shape == (3, n_valid, 2)
    torch.testing.assert_close(out_4d, out_3d)
    assert torch.isfinite(out_4d).all()

    # Verify exact coordinate sign and no x/y transposition (template-weighted Gaussian CoG ~ 0.5 * shift).
    assert torch.all(out_4d[0, :, 0] > 0.15)
    assert torch.all(out_4d[0, :, 1].abs() < 1e-5)
    assert torch.all(out_4d[1, :, 0].abs() < 1e-5)
    assert torch.all(out_4d[1, :, 1] < -0.15)
    assert torch.all(out_4d[2, :, 0] > 0.12)
    assert torch.all(out_4d[2, :, 1] < -0.08)
    assert torch.all(out_4d[2, :, 0].abs() > out_4d[2, :, 1].abs())

    centroids = wfs(frames_4d, return_shift=False)
    assert centroids.shape == (3, n_subaps * n_subaps, 2)


def test_map_noise_covariance_spd_and_flux_scaling() -> None:
    """Analytical TWCoG (Eq. 8) and Fisher CRLB (Eq. 10) covariances are SPD and scale as 1/N_ph."""
    n_subaps = 8
    num_modes = 4
    pupil = _make_circular_pupil(128)
    kl_modes, variances = _make_smooth_pupil_basis(pupil, num_modes=num_modes)
    loader = _make_physical_map_dataset(
        pupil, kl_modes, n_subaps=n_subaps, subap_size=8, n_batches=1, batch_size=4
    )

    model = build_map_reconstructor(
        variant="map_twcog",
        pupil=pupil,
        n_subaps=n_subaps,
        kl_modes=kl_modes,
        variances=variances,
        loader=loader,
        num_modes=num_modes,
        max_calib_samples=4,
        device="cpu",
    )

    frames_low = _make_gaussian_spots(2, n_subaps, 8, flux=2.0e4, bg=0.0)
    frames_high = _make_gaussian_spots(2, n_subaps, 8, flux=8.0e4, bg=0.0)

    cov_twcog_low = model.compute_centroid_noise_covariance(frames_low)
    cov_twcog_high = model.compute_centroid_noise_covariance(frames_high)
    cov_crlb_low = model.compute_centroid_noise_covariance_CRLB(frames_low)
    cov_crlb_high = model.compute_centroid_noise_covariance_CRLB(frames_high)

    for cov in (cov_twcog_low, cov_twcog_high, cov_crlb_low, cov_crlb_high):
        assert torch.allclose(cov[:, :, 0, 1], cov[:, :, 1, 0], atol=1e-8)
        assert torch.all(cov[:, :, 0, 0] > 0.0)
        assert torch.all(cov[:, :, 1, 1] > 0.0)
        det = cov[:, :, 0, 0] * cov[:, :, 1, 1] - cov[:, :, 0, 1] ** 2
        assert torch.all(det > 0.0)

    # Quadrupling photon flux in the photon-noise regime quarters centroid variance (~0.25x).
    ratio_twcog = cov_twcog_high[:, :, 0, 0] / cov_twcog_low[:, :, 0, 0]
    ratio_crlb = cov_crlb_high[:, :, 0, 0] / cov_crlb_low[:, :, 0, 0]
    torch.testing.assert_close(ratio_twcog, torch.full_like(ratio_twcog, 0.25), atol=0.02, rtol=0.05)
    torch.testing.assert_close(ratio_crlb, torch.full_like(ratio_crlb, 0.25), atol=0.01, rtol=0.02)

    # Fisher CRLB is a lower bound on unbiased spot localization variance.
    assert torch.all(cov_crlb_low[:, :, 0, 0] < cov_twcog_low[:, :, 0, 0])


def test_map_calculate_average_frame_2tuple_and_3tuple() -> None:
    f1 = torch.full((2, 1, 16, 16), 4.0)
    f2 = torch.full((3, 1, 16, 16), 9.0)
    s1 = torch.full((2, 1, 16, 16), 10.0)
    s2 = torch.full((3, 1, 16, 16), 20.0)
    p1 = torch.zeros((2, 1, 32, 32))
    p2 = torch.zeros((3, 1, 32, 32))

    avg_2 = calculate_average_frame([(f1, p1), (f2, p2)])
    assert avg_2.shape == (1, 16, 16)
    torch.testing.assert_close(avg_2, torch.full((1, 16, 16), 7.0))

    avg_3_full = calculate_average_frame([(f1, s1, p1), (f2, s2, p2)], use_signal_frame=False)
    avg_3_sig = calculate_average_frame([(f1, s1, p1), (f2, s2, p2)], use_signal_frame=True)
    torch.testing.assert_close(avg_3_full, torch.full((1, 16, 16), 7.0))
    torch.testing.assert_close(avg_3_sig, torch.full((1, 16, 16), 16.0))

    with pytest.raises(ValueError, match="3-tuple"):
        calculate_average_frame([(f1, p1)], use_signal_frame=True)


@pytest.mark.parametrize(
    ("variant", "signal"),
    [
        ("map_twcog", False),
        ("map_crlb", False),
        ("map_crlb", True),
    ],
)
def test_map_reconstructor_forward_shapes_masking_and_variance_reduction(
    variant: str, signal: bool
) -> None:
    n_subaps = 8
    num_modes = 6
    pupil = _make_circular_pupil(320)
    kl_modes, variances = _make_smooth_pupil_basis(pupil, num_modes=num_modes)
    # Set generous prior variances so MAP reconstruction is data-driven on synthetic test modes.
    prior_vars = variances * 1000.0

    calib_loader = _make_physical_map_dataset(
        pupil,
        kl_modes,
        n_subaps=n_subaps,
        subap_size=8,
        n_batches=4,
        batch_size=8,
        three_tuple=True,
        seed=11,
    )
    heldout_loader = _make_physical_map_dataset(
        pupil,
        kl_modes,
        n_subaps=n_subaps,
        subap_size=8,
        n_batches=1,
        batch_size=6,
        three_tuple=True,
        seed=99,
    )

    model = build_map_reconstructor(
        variant=variant,
        pupil=pupil,
        n_subaps=n_subaps,
        kl_modes=kl_modes,
        variances=prior_vars,
        loader=calib_loader,
        signal=signal,
        num_modes=num_modes,
        max_calib_samples=32,
        device="cpu",
    )
    model.eval()

    heldout_frames = heldout_loader[0][1] if signal else heldout_loader[0][0]
    heldout_gt = heldout_loader[0][2]
    with torch.no_grad():
        coeffs, phase = model(heldout_frames)

    assert coeffs.shape == (6, num_modes)
    assert phase.shape == (6, 1, 320, 320)
    assert coeffs.dtype == torch.float32
    assert phase.dtype == torch.float32
    assert torch.isfinite(coeffs).all()
    assert torch.isfinite(phase).all()

    outside = pupil <= 0.0
    assert outside.any()
    assert torch.all(phase[:, 0, outside] == 0.0)

    # Physics check: calibrated MAP reconstructor substantially reduces held-out wavefront variance.
    uncorrected_mse = float(pupil_masked_mse(torch.zeros_like(heldout_gt), heldout_gt, pupil).item())
    residual_mse = float(pupil_masked_mse(phase, heldout_gt, pupil).item())
    assert residual_mse < 0.25 * uncorrected_mse


def test_map_two_tuple_loader_calibration() -> None:
    n_subaps = 8
    num_modes = 6
    pupil = _make_circular_pupil(64)
    kl_modes, variances = _make_smooth_pupil_basis(pupil, num_modes=num_modes)
    loader = _make_physical_map_dataset(
        pupil, kl_modes, n_subaps=n_subaps, subap_size=8, n_batches=2, batch_size=3, three_tuple=False
    )

    model = build_map_reconstructor(
        variant="map_twcog",
        pupil=pupil,
        n_subaps=n_subaps,
        kl_modes=kl_modes,
        variances=variances,
        loader=loader,
        signal=False,
        num_modes=num_modes,
        max_calib_samples=16,
        device="cpu",
    )
    coeffs, phase = model(loader[0][0])
    assert coeffs.shape == (3, num_modes)
    assert phase.shape == (3, 1, 64, 64)
    assert torch.all(phase[:, 0, pupil <= 0.0] == 0.0)


def test_map_calibration_cache_roundtrip_and_validation(tmp_path: Path) -> None:
    n_subaps = 8
    num_modes = 8
    pupil = _make_circular_pupil(320)
    kl_modes, variances = _make_smooth_pupil_basis(pupil, num_modes=num_modes)
    loader = _make_physical_map_dataset(
        pupil, kl_modes, n_subaps=n_subaps, subap_size=8, n_batches=2, batch_size=4, three_tuple=True
    )
    cache_path = tmp_path / "map_crlb_cache.pt"

    first = build_map_reconstructor(
        variant="map_crlb",
        pupil=pupil,
        n_subaps=n_subaps,
        kl_modes=kl_modes,
        variances=variances,
        loader=loader,
        signal=True,
        num_modes=num_modes,
        max_calib_samples=8,
        cache_path=cache_path,
        device="cpu",
    )
    assert cache_path.exists()

    reloaded = SHWFSModalMAPLiveReconstructor(
        loader=None,
        kl_modes=None,
        variances=None,
        wfs=None,
        mask=None,
        signal=True,
        CRLB=True,
        num_modes=num_modes,
        cache_path=cache_path,
        device="cpu",
    )
    reloaded_via_builder = build_map_reconstructor(
        variant="map_crlb",
        n_subaps=n_subaps,
        loader=None,
        signal=True,
        num_modes=num_modes,
        cache_path=cache_path,
        device="cpu",
    )

    test_batch = loader[0][1]
    with torch.no_grad():
        c1, p1 = first(test_batch)
        c2, p2 = reloaded(test_batch)
        c3, p3 = reloaded_via_builder(test_batch)

    torch.testing.assert_close(c1, c2)
    torch.testing.assert_close(p1, p2)
    torch.testing.assert_close(c1, c3)
    torch.testing.assert_close(p1, p3)

    with pytest.raises(ValueError, match="crlb"):
        SHWFSModalMAPLiveReconstructor(
            loader=None,
            kl_modes=None,
            variances=None,
            wfs=None,
            mask=None,
            signal=True,
            CRLB=False,
            num_modes=num_modes,
            cache_path=cache_path,
        )

    with pytest.raises(ValueError, match="num_modes"):
        build_map_reconstructor(
            variant="map_crlb",
            n_subaps=n_subaps,
            signal=True,
            num_modes=num_modes + 1,
            cache_path=cache_path,
        )


def test_registry_exports_and_build_model() -> None:
    assert MODEL_CHOICES == ("vit", "unet", "map_twcog", "map_crlb")
    for name in (
        "denseViT5",
        "ViT5encoder",
        "ViT5decoder",
        "ViT5Block",
        "FourierPosEmbed",
        "AttentionExtractor",
        "DensePhaseUNet",
        "SHWFSWeightedCentroid",
        "SHWFSModalMAPLiveReconstructor",
        "extract_subapertures",
        "calculate_average_frame",
        "build_model",
    ):
        assert hasattr(models_pkg, name)

    assert denseViT5 is not None
    assert ViT5encoder is not None
    assert ViT5decoder is not None
    assert ViT5Block is not None
    assert FourierPosEmbed is not None
    assert AttentionExtractor is not None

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
    assert vit(x).shape == (2, 1, 320, 320)

    unet = build_model("unet", n_subaps=n_subaps, base_ch=18)
    assert isinstance(unet, DensePhaseUNet)
    assert unet(x, pupil).shape == (2, 1, 320, 320)

    kl_modes, variances = _make_smooth_pupil_basis(pupil, num_modes=6)
    loader = _make_physical_map_dataset(
        pupil, kl_modes, n_subaps=n_subaps, subap_size=8, n_batches=1, batch_size=4, three_tuple=True
    )

    for map_name in ("map_twcog", "map_crlb"):
        map_model = build_model(
            map_name,
            n_subaps=n_subaps,
            pupil=pupil,
            kl_modes=kl_modes,
            variances=variances,
            loader=loader,
            num_modes=6,
            max_calib_samples=4,
            device="cpu",
        )
        assert isinstance(map_model, SHWFSModalMAPLiveReconstructor)
        _, phase = map_model(loader[0][0])
        assert phase.shape == (4, 1, 320, 320)
        assert torch.all(phase[:, 0, pupil <= 0.0] == 0.0)

    for bad_name in ("shvit", "unknown", ""):
        with pytest.raises(ValueError, match="Unsupported model"):
            build_model(bad_name)
