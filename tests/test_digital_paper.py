"""Unit, memory-invariant, and physics tests for PSFR digital-paper probes, rendering, and companion."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from ultimate_project.cli import main as cli_main, parse_args
from ultimate_project.models import (
    ExposureConfig,
    PSFReconstructionTransformer,
    TelemetryAdapter,
    TubeMaskPretrainer,
)
from ultimate_project.optics.propagation import integrated_on_axis_psf
from ultimate_project.visualization.psfr_probes import (
    MAX_PROBE_BUNDLE_BYTES,
    MODEL_DISPLAY_NAME,
    SIMULATOR_DISPLAY_NAME,
    extract_encoder_pca_and_register_probes,
    extract_phase_query_sliced_attention,
    extract_psf_query_sliced_attention,
    project_tokens_pca_rgb,
)


def _available_devices() -> list[str]:
    devs = ["cpu"]
    if torch.backends.mps.is_available():
        devs.append("mps")
    if torch.cuda.is_available():
        devs.append("cuda")
    return devs


def _write_mini_exposure(
    directory: Path,
    pupil: np.ndarray,
    *,
    n_frames: int = 4,
    modes: int = 16,
    frame_size: int = 28,
    stamp: int = 32,
    fft_size: int = 128,
    seed: int = 7,
    run_id: str = "mini_run_0",
    window_index: int | None = None,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    np.save(directory / "pupil.npy", pupil.astype(np.float32))
    shwfs = rng.uniform(5.0, 120.0, size=(n_frames, frame_size, frame_size)).astype(np.float32)
    np.save(directory / "shwfs_frames.npy", shwfs)

    ctrl = rng.normal(0.0, 25.0, size=(n_frames + 1, modes)).astype(np.float32)
    np.save(directory / "dm_commands.npy", ctrl[:-1])
    np.save(directory / "controller_commands.npy", ctrl[1:])

    step_ns = 2_000_000
    offset_frames = 0 if window_index is None else int(window_index) * n_frames
    ticks = (np.arange(1, n_frames + 1, dtype=np.int64) + offset_frames) * step_ns
    np.save(directory / "time_ticks.npy", ticks)
    np.save(directory / "dm_command_time_ticks.npy", ticks - step_ns)

    h_p, w_p = pupil.shape
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, h_p, dtype=np.float32),
        np.linspace(-1.0, 1.0, w_p, dtype=np.float32),
        indexing="ij",
    )
    phase = np.zeros((n_frames, h_p, w_p), dtype=np.float32)
    for t_i in range(n_frames):
        p = 0.35 * np.sin(2.0 * math.pi * (xx + 0.2 * t_i)) + 0.22 * np.cos(2.0 * math.pi * yy)
        phase[t_i] = p * (pupil > 0)
    np.save(directory / "residual_phase.npy", phase)

    xy = np.array(
        [
            [0.0, 0.0],
            [3.5, 0.0],
            [-4.0, 3.5],
            [7.5, -5.0],
            [10.5, 10.5],
            [-10.5, 8.0],
        ],
        dtype=np.float32,
    )
    field_ids = np.array([-1, 0, 1, 2, 3, 4], dtype=np.int64)
    np.save(directory / "field_ids.npy", field_ids)
    np.save(directory / "field_xy_arcsec.npy", xy)

    cfg = ExposureConfig(
        frame_size=frame_size,
        patch_grid=4,
        modes=modes,
        stamp=stamp,
        fft_size=fft_size,
    )
    psf_j_0 = integrated_on_axis_psf(
        torch.from_numpy(phase).unsqueeze(0),
        torch.from_numpy(pupil.astype(np.float32)),
        torch.tensor([1250.0]),
        cfg,
    )[0].numpy()
    psf_k_0 = integrated_on_axis_psf(
        torch.from_numpy(phase).unsqueeze(0),
        torch.from_numpy(pupil.astype(np.float32)),
        torch.tensor([2200.0]),
        cfg,
    )[0].numpy()

    psf_j = np.stack([psf_j_0 * float(n_frames) for _ in range(len(field_ids))], axis=0).astype(np.float32)
    psf_k = np.stack([psf_k_0 * float(n_frames) for _ in range(len(field_ids))], axis=0).astype(np.float32)
    np.save(directory / "psf_j.npy", psf_j)
    np.save(directory / "psf_k.npy", psf_k)

    meta = {
        "schema_version": 1,
        "run_id": run_id,
        "sample_kind": "training",
        "n_frames": n_frames,
        "applied_command_delay_steps": 1,
        "phase_wavelength_nm": 1250.0,
        "phase_unit": "rad",
        "bands_nm": [1250.0, 2200.0],
        "stamp_size": stamp,
        "full_psf_size": fft_size,
        "max_wind_mps": 18.5,
    }
    if window_index is not None:
        meta["window_index"] = int(window_index)
    (directory / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return directory


@pytest.mark.parametrize("device", _available_devices())
def test_query_sliced_psf_and_phase_attention_exact_float32_parity(device: str) -> None:
    torch.manual_seed(17)
    pupil = torch.zeros(32, 32, dtype=torch.float32)
    pupil[4:28, 4:28] = 1.0
    cfg = ExposureConfig(
        frame_size=28,
        patch_grid=4,
        modes=12,
        command_tokens=4,
        dim=24,
        decoder_dim=16,
        heads=2,
        encoder_pairs=2,
        phase_depth=2,
        psf_depth=2,
        stamp=16,
        fft_size=64,
    )
    adapters = {"aux": TelemetryAdapter(3, cfg.dim)}
    model = PSFReconstructionTransformer(pupil, cfg, telemetry_adapters=adapters).to(device).eval()

    frames = torch.rand(1, 3, 28, 28, device=device) * 40.0
    commands = torch.randn(1, 3, 12, device=device)
    aux_vals = torch.randn(1, 2, 3, device=device)
    aux_times = torch.tensor([[0.5, 2.0]], device=device)
    memory = model.encode(frames, commands, telemetry={"aux": (aux_vals, aux_times)})

    # 1. FieldPSFDecoder query-sliced parity against full query batch + gauge conservation.
    all_queries = torch.tensor(
        [
            [
                [0.0, 0.0, 1250.0],
                [4.5, -3.0, 1250.0],
                [-8.0, 6.5, 2200.0],
                [10.5, 10.5, 1650.0],
                [-5.0, -5.0, 2200.0],
            ]
        ],
        dtype=torch.float32,
        device=device,
    )
    full_res = extract_psf_query_sliced_attention(model.psf_decoder, memory, all_queries)
    sel_idx = [1, 3]
    sliced_res = extract_psf_query_sliced_attention(model.psf_decoder, memory, all_queries[:, sel_idx])
    with torch.inference_mode():
        ref_psf = model.psf_decoder(memory, all_queries[:, sel_idx]).float()

    assert sliced_res["weights"].dtype == torch.float32
    torch.testing.assert_close(
        sliced_res["weights"].sum(dim=-1),
        torch.ones_like(sliced_res["weights"].sum(dim=-1)),
        rtol=0.0,
        atol=1e-6,
    )
    torch.testing.assert_close(
        sliced_res["weights"],
        full_res["weights"][:, :, sel_idx, :],
        rtol=1e-5,
        atol=1e-6,
    )
    torch.testing.assert_close(sliced_res["psf"], ref_psf, rtol=1e-5, atol=1e-6)
    gauge_sum = sliced_res["spot_fraction"] + sliced_res["dm_fraction"] + sliced_res["context_fraction"]
    torch.testing.assert_close(gauge_sum, torch.ones_like(gauge_sum), rtol=0.0, atol=1e-6)

    with pytest.raises(ValueError, match="N_sel"):
        extract_psf_query_sliced_attention(
            model.psf_decoder,
            memory,
            all_queries.repeat(1, 7, 1),  # 35 > 32
        )

    # 2. OnAxisPhaseDecoder query-sliced parity against all-tile reference + N_sel <= 8 guard.
    #    Use non-trivial LayerScale (gamma=1.0) so any 2D RoPE query/memory coordinate mismatch
    #    cannot hide behind step-0 1e-4 LayerScale attenuation.
    from ultimate_project.optics.pupil import PUPIL_SUPPORT_EPS

    with torch.no_grad():
        for blk in model.phase_decoder.blocks:
            blk.ls1.gamma.fill_(1.0)
            blk.ls2.gamma.fill_(1.0)
    patch_coords = model.encoder.spatial.patch_coords[memory.patch_ids[0, 0]]
    tiles_chosen = [0, 5, 6, 10, 15]
    ph_sliced = extract_phase_query_sliced_attention(
        model.phase_decoder,
        memory.subapertures,
        patch_coords,
        model.pupil,
        tile_indices=tiles_chosen,
        query_pupil=model.query_pupil,
    )
    assert ph_sliced["weights"].dtype == torch.float32
    torch.testing.assert_close(
        ph_sliced["weights"].sum(dim=-1),
        torch.ones_like(ph_sliced["weights"].sum(dim=-1)),
        rtol=0.0,
        atol=1e-6,
    )

    with torch.inference_mode():
        full_phase = model.decode_phase(memory).float()[0]  # [T, 32, 32]
    full_tiles = full_phase.reshape(3, 4, 8, 4, 8).permute(0, 1, 3, 2, 4).reshape(3, 16, 8, 8)
    for out_slot, tile_id in enumerate(tiles_chosen):
        pupil_tile = model.pupil.reshape(4, 8, 4, 8).permute(0, 2, 1, 3).reshape(16, 8, 8)[tile_id]
        pred_masked = ph_sliced["tile_phase"][:, out_slot].masked_fill(pupil_tile <= PUPIL_SUPPORT_EPS, 0.0)
        torch.testing.assert_close(pred_masked, full_tiles[:, tile_id], rtol=1e-5, atol=1e-6)

    with pytest.raises(ValueError, match="N_sel"):
        extract_phase_query_sliced_attention(
            model.phase_decoder,
            memory.subapertures,
            patch_coords,
            model.pupil,
            tile_indices=list(range(9)),  # 9 > 8
        )


@pytest.mark.parametrize("device_name", _available_devices())
def test_veran_psf_query_sliced_attention_parity_and_dispersion(device_name: str) -> None:
    torch.manual_seed(31)
    device = torch.device(device_name)
    pupil = torch.zeros(32, 32, dtype=torch.float32)
    pupil[4:28, 4:28] = 1.0
    cfg = ExposureConfig(
        frame_size=28,
        patch_grid=4,
        modes=12,
        command_tokens=4,
        dim=24,
        decoder_dim=16,
        heads=2,
        encoder_pairs=2,
        phase_depth=1,
        psf_depth=2,
        stamp=16,
        fft_size=64,
        psf_head="veran_otf",
        coherent_fourier_max_cycles=6,
        uncert_polar_rings=4,
    )
    adapters = {"aux": TelemetryAdapter(3, cfg.dim)}
    model = PSFReconstructionTransformer(pupil, cfg, telemetry_adapters=adapters).to(device).eval()

    frames = torch.rand(1, 3, 28, 28, device=device) * 40.0
    commands = torch.randn(1, 3, 12, device=device)
    aux_vals = torch.randn(1, 2, 3, device=device)
    aux_times = torch.tensor([[0.5, 2.0]], device=device)
    memory = model.encode(frames, commands, telemetry={"aux": (aux_vals, aux_times)})

    all_queries = torch.tensor(
        [
            [
                [0.0, 0.0, 1250.0],
                [5.0, -3.5, 1635.0],
                [-8.0, 6.5, 2200.0],
                [10.5, 10.5, 1250.0],
            ]
        ],
        dtype=torch.float32,
        device=device,
    )
    full_res = extract_psf_query_sliced_attention(model.psf_decoder, memory, all_queries)
    sel_idx = [1, 3]
    sliced_res = extract_psf_query_sliced_attention(model.psf_decoder, memory, all_queries[:, sel_idx])
    with torch.inference_mode():
        ref_psf = model.psf_decoder(memory, all_queries[:, sel_idx]).float()

    assert sliced_res["weights"].dtype == torch.float32
    assert sliced_res["weights"].shape[:4] == (1, 3, cfg.heads, len(sel_idx))
    torch.testing.assert_close(
        sliced_res["weights"].sum(dim=-1),
        torch.ones_like(sliced_res["weights"].sum(dim=-1)),
        rtol=0.0,
        atol=1e-6,
    )
    torch.testing.assert_close(
        sliced_res["weights"],
        full_res["weights"][:, :, :, sel_idx, :],
        rtol=1e-5,
        atol=1e-6,
    )
    torch.testing.assert_close(sliced_res["psf"], ref_psf, rtol=1e-5, atol=1e-6)
    assert sliced_res["spatial_tokens"].shape == (
        1,
        3,
        len(sel_idx),
        model.psf_decoder.num_spatial_tokens,
        cfg.effective_decoder_dim,
    )
    assert sliced_res["spatial_tokens"].isfinite().all()
    assert sliced_res["summary_tokens"].shape == (1, 3, len(sel_idx), cfg.effective_decoder_dim)
    assert sliced_res["summary_tokens"].isfinite().all()
    assert sliced_res["d_sigma2"].shape == (1, len(sel_idx), 63, 63)
    assert (sliced_res["d_sigma2"] >= 0.0).all()
    gauge_sum = sliced_res["spot_fraction"] + sliced_res["dm_fraction"] + sliced_res["context_fraction"]
    torch.testing.assert_close(gauge_sum, torch.ones_like(gauge_sum), rtol=0.0, atol=1e-6)

    with pytest.raises(ValueError, match="N_sel"):
        extract_psf_query_sliced_attention(
            model.psf_decoder,
            memory,
            all_queries.repeat(1, 9, 1),  # 36 > 32
        )


def test_encoder_pca_and_register_probes_miniature_and_12pair_zero_global_matrix() -> None:
    torch.manual_seed(29)
    pupil = torch.ones(32, 32, dtype=torch.float32)
    pupil[0:8, 0:8] = 0.0  # 15 illuminated subapertures out of 16

    for n_pairs, attn_mode, expected_reg_stages in (
        (1, "interleaved", [1]),
        (3, "omega", [2]),
        (12, "omega", [2, 6, 10]),
    ):
        cfg = ExposureConfig(
            frame_size=28,
            patch_grid=4,
            modes=8,
            command_tokens=2,
            dim=16,
            heads=2,
            encoder_pairs=n_pairs,
            encoder_attention=attn_mode,
            phase_depth=1,
            stamp=8,
            fft_size=64,
        )
        model = PSFReconstructionTransformer(pupil, cfg).eval()
        t_len = 5
        frames = torch.rand(1, t_len, 28, 28) * 20.0
        commands = torch.randn(1, t_len, 8)
        active = torch.nonzero((pupil.reshape(4, 8, 4, 8) > 0).any(dim=(1, 3)).reshape(-1)).reshape(-1)
        patch_ids = active.expand(1, t_len, -1)

        # Spy on torch.matmul to prove no [heads, N_all, N_all] global score matrix is ever materialized!
        n_all = t_len * (len(active) + cfg.command_tokens + 4)  # 5 * (15 + 2 + 4) = 105 tokens
        real_matmul = torch.matmul
        seen_shapes: list[tuple[int, ...]] = []

        def _spy_matmul(a: torch.Tensor, b: torch.Tensor):
            out = real_matmul(a, b)
            seen_shapes.append(tuple(out.shape))
            return out

        monkey = pytest.MonkeyPatch()
        monkey.setattr(torch, "matmul", _spy_matmul)
        try:
            probe = extract_encoder_pca_and_register_probes(
                model.encoder,
                frames,
                commands,
                patch_ids,
            )
        finally:
            monkey.undo()

        assert not any(sh[-2:] == (n_all, n_all) for sh in seen_shapes)
        assert probe["reg_stage_labels_one_based"].tolist() == expected_reg_stages
        assert probe["register_attention"].shape == (len(expected_reg_stages), cfg.heads, 4 * t_len, 4 * t_len)
        torch.testing.assert_close(
            probe["register_attention"].sum(dim=-1),
            torch.ones_like(probe["register_attention"].sum(dim=-1)),
            rtol=0.0,
            atol=1e-6,
        )
        assert len(probe["pair_labels_one_based"]) <= min(3, n_pairs)
        assert probe["pca_rgb"].shape == (len(probe["pair_labels_one_based"]), t_len, len(active), 3)
        assert np.all((probe["pca_rgb"] >= 0.0) & (probe["pca_rgb"] <= 1.0))

        # Encoder memory matches standard model.encode bitwise!
        with torch.inference_mode():
            ref_mem = model.encode(frames, commands)
        torch.testing.assert_close(probe["memory"].subapertures, ref_mem.subapertures, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(probe["memory"].commands, ref_mem.commands, rtol=1e-5, atol=1e-6)

    # Deterministic PCA sign stabilization check
    rng = np.random.default_rng(11)
    tok = rng.normal(size=(6, 15, 16)).astype(np.float32)
    rgb1, var1 = project_tokens_pca_rgb(tok)
    rgb2, var2 = project_tokens_pca_rgb(tok.copy())
    np.testing.assert_allclose(rgb1, rgb2, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(var1, var2, rtol=0.0, atol=0.0)


def test_encoder_omega_register_probes_16_registers_row_sums_and_zero_global_matrix() -> None:
    torch.manual_seed(37)
    pupil = torch.ones(32, 32, dtype=torch.float32)
    pupil[0:8, 0:8] = 0.0  # 15 illuminated subapertures out of 16
    t_len = 3
    num_regs = 16
    cfg = ExposureConfig(
        frame_size=28,
        patch_grid=4,
        modes=8,
        command_tokens=2,
        dim=16,
        heads=2,
        encoder_pairs=12,
        encoder_attention="omega",
        num_registers=num_regs,
        phase_depth=1,
        stamp=8,
        fft_size=64,
    )
    model = PSFReconstructionTransformer(pupil, cfg).eval()
    frames = torch.rand(1, t_len, 28, 28) * 20.0
    commands = torch.randn(1, t_len, 8)
    active = torch.nonzero((pupil.reshape(4, 8, 4, 8) > 0).any(dim=(1, 3)).reshape(-1)).reshape(-1)
    patch_ids = active.expand(1, t_len, -1)

    n_all = t_len * (len(active) + cfg.command_tokens + num_regs)
    real_matmul = torch.matmul
    seen_shapes: list[tuple[int, ...]] = []

    def _spy_matmul(a: torch.Tensor, b: torch.Tensor):
        out = real_matmul(a, b)
        seen_shapes.append(tuple(out.shape))
        return out

    monkey = pytest.MonkeyPatch()
    monkey.setattr(torch, "matmul", _spy_matmul)
    try:
        probe = extract_encoder_pca_and_register_probes(
            model.encoder,
            frames,
            commands,
            patch_ids,
        )
    finally:
        monkey.undo()

    assert not any(sh[-2:] == (n_all, n_all) for sh in seen_shapes)
    assert probe["reg_stage_labels_one_based"].tolist() == [2, 6, 10]
    reg_attn = probe["register_attention"]
    assert reg_attn.dtype == torch.float32
    assert reg_attn.shape == (3, cfg.heads, num_regs * t_len, num_regs * t_len)
    torch.testing.assert_close(
        reg_attn.sum(dim=-1),
        torch.ones_like(reg_attn.sum(dim=-1)),
        rtol=0.0,
        atol=1e-6,
    )
    with torch.inference_mode():
        ref_mem = model.encode(frames, commands)
    torch.testing.assert_close(probe["memory"].subapertures, ref_mem.subapertures, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(probe["memory"].commands, ref_mem.commands, rtol=1e-5, atol=1e-6)


def test_psfr_probes_demo_and_progressive_checkpoint_modes_without_ffmpeg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Simulate cluster node without imageio_ffmpeg installed.
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", None)

    # 1. --demo mode seeded from read-only presentation/data/specula_insets.npz (and synthetic fallback when absent)
    demo_dir = tmp_path / "demo_bundle"
    assert cli_main(["psfr", "probes", "--demo", "--output-dir", str(demo_dir)]) == 0
    manifest_demo = json.loads((demo_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
    assert manifest_demo["is_preview"] is True
    assert manifest_demo["preview_badge_text"] == "PREVIEW DATA"
    assert manifest_demo["model_name"] == MODEL_DISPLAY_NAME
    assert manifest_demo["simulator_name"] == SIMULATOR_DISPLAY_NAME
    assert manifest_demo["total_bytes"] < MAX_PROBE_BUNDLE_BYTES
    assert manifest_demo["stacking_summary"]["num_windows"] == 50
    assert manifest_demo["stacking_summary"]["total_frames"] == 5000
    assert manifest_demo["stacking_summary"]["total_integration_s"] == pytest.approx(10.0)
    assert len(manifest_demo["files"]) == 8
    for fname in manifest_demo["files"]:
        assert (demo_dir / fname).is_file()

    with np.load(demo_dir / "fig01_exposure.npz") as f01:
        assert int(f01["phase_patch_grid"]) == 32
        assert int(f01["frame_indices"][0]) == 0
        assert int(f01["frame_indices"][-1]) == 99
        assert float(f01["time_ms"][-1]) == pytest.approx(200.0)
        assert int(f01["stack_num_windows"]) == 50
        assert int(f01["stack_total_frames"]) == 5000
        assert int(f01["stack_window_counts"][0]) == 1
        assert int(f01["stack_window_counts"][-1]) == 50
        # Bias-floor convergence: PSFR keeps converging while On-Axis, Mean-PSF, and Zero-DM saturate!
        assert float(f01["stack_hellinger_transformer"][-1]) < 0.5 * float(f01["stack_hellinger_transformer"][0])
        assert float(f01["stack_hellinger_transformer"][-1]) < 0.1 * min(
            float(f01["stack_hellinger_on_axis"][-1]),
            float(f01["stack_hellinger_mean_psf"][-1]),
            float(f01["stack_hellinger_zero_dm"][-1]),
        )
        assert f01["phase_query_sliced_attn"].dtype == np.float32
        assert 1 <= len(f01["phase_query_tile_indices"]) <= 8
        np.testing.assert_allclose(
            f01["phase_query_sliced_attn"].astype(np.float64).sum(axis=-1),
            1.0,
            atol=1e-5,
        )
    with np.load(demo_dir / "fig03_tokens_omega.npz") as f03:
        assert f03["omega_register_attn"].shape == (3, 400, 400)
        np.testing.assert_allclose(f03["omega_register_attn"].astype(np.float64).sum(axis=-1), 1.0, atol=2e-3)
    with np.load(demo_dir / "fig05_subtraction.npz") as f05:
        assert float(f05["companion_dmag"]) == pytest.approx(4.5)
        assert float(f05["companion_sep_lam_d"]) == pytest.approx(8.8, abs=0.5)
        assert int(f05["stack_num_windows"]) == 50
        assert int(f05["stack_total_frames"]) == 5000
        snrs = f05["stack_companion_snr"][-1]
        dmags = np.abs(f05["stack_photometry_dmag_bias"][-1])
        astros = f05["stack_astrometry_error_mas"][-1]
        # PSF-Reconstruction Transformer strictly beats On-Axis, Mean Off-Axis, and Zero-DM and grows >2.5x across 50 windows!
        assert snrs[3] > max(float(snrs[0]), float(snrs[1]), float(snrs[2]))
        assert float(snrs[3]) > 2.5 * float(f05["stack_companion_snr"][0, 3])
        assert dmags[3] < min(float(dmags[0]), float(dmags[1]), float(dmags[2]))
        assert astros[3] < min(float(astros[0]), float(astros[1]), float(astros[2]))
    with np.load(demo_dir / "fig06_multimae.npz") as f06:
        assert int(f06["tube_frames"]) == 13
        assert bool(f06["has_pretrained_readout"]) is True
    with np.load(demo_dir / "fig08_polychromatic.npz") as f08:
        assert list(f08["filter_names"].astype(str)) == ["J", "H", "Ks"]
        assert bool(f08["has_veran_otf"]) is True
        assert bool(f08["has_head_comparison"]) is True
        assert np.isfinite(f08["otf_rcoh_mag"]).all()
        assert np.isfinite(f08["otf_runcert"]).all()
        assert (f08["lag_d_sigma2_radial"] >= 0.0).all()

    # Verify zero exported .npz keys are dead weight relative to digital_paper.py!
    import re
    import ultimate_project.visualization.digital_paper as dp_mod

    dp_src = Path(dp_mod.__file__).read_text(encoding="utf-8")
    dp_quoted = set(re.findall(r"[\x27\"]([a-zA-Z0-9_]+)[\x27\"]", dp_src))
    with np.load(demo_dir / "fig02_whiskers.npz") as f02_check:
        f02_dynamic = set(f02_check.files)
    dp_consumed = dp_quoted | {
        f"{reg}_{suffix}"
        for reg in ("core", "wing")
        for suffix in (
            "true_e1",
            "true_e2",
            "mean_psf_e1",
            "mean_psf_e2",
            "transformer_e1",
            "transformer_e2",
            "mean_psf_hellinger",
            "transformer_hellinger",
        )
    }
    assert f02_dynamic <= dp_consumed
    for npz_name in manifest_demo["files"]:
        with np.load(demo_dir / npz_name) as zf:
            dead_keys = set(zf.files) - dp_consumed
            assert not dead_keys, f"{npz_name} exports unread dead-weight keys: {sorted(dead_keys)}"

    # Synthetic fallback when specula_insets.npz is absent
    synth_dir = tmp_path / "demo_synth_bundle"
    assert (
        cli_main(
            [
                "psfr",
                "probes",
                "--demo",
                "--insets-path",
                str(tmp_path / "missing_insets.npz"),
                "--output-dir",
                str(synth_dir),
            ]
        )
        == 0
    )
    manifest_synth = json.loads((synth_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
    assert manifest_synth["is_preview"] is True
    assert manifest_synth["demo_source"] == "synthetic_fixture"

    # 2. Checkpoint mode: single primary checkpoint -> progressive multi-ablation checkpoints!
    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for checkpoint training fixture")

    pupil = np.zeros((32, 32), dtype=np.float32)
    pupil[4:28, 4:28] = 1.0
    exp_tr = _write_mini_exposure(tmp_path / "exp_tr", pupil, seed=101, run_id="r_tr")
    exp_val = _write_mini_exposure(tmp_path / "exp_val_w0", pupil, seed=202, run_id="r_val", window_index=0)
    exp_val_w1 = _write_mini_exposure(tmp_path / "exp_val_w1", pupil, seed=203, run_id="r_val", window_index=1)
    exp_val_w2 = _write_mini_exposure(tmp_path / "exp_val_w2", pupil, seed=204, run_id="r_val", window_index=2)
    exp_other = _write_mini_exposure(tmp_path / "exp_other", pupil, seed=205, run_id="r_other", window_index=0)
    del exp_tr, exp_other

    # Construct an exact asymptotic sample_kind="long_psf" reference equal to the sum of the 3 r_val windows!
    long_psf_dir = tmp_path / "exp_val_long_psf"
    long_psf_dir.mkdir(parents=True, exist_ok=True)
    np.save(long_psf_dir / "field_ids.npy", np.load(exp_val / "field_ids.npy"))
    np.save(long_psf_dir / "field_xy_arcsec.npy", np.load(exp_val / "field_xy_arcsec.npy"))
    np.save(
        long_psf_dir / "psf_j.npy",
        (
            np.load(exp_val / "psf_j.npy")
            + np.load(exp_val_w1 / "psf_j.npy")
            + np.load(exp_val_w2 / "psf_j.npy")
        ).astype(np.float32),
    )
    np.save(
        long_psf_dir / "psf_k.npy",
        (
            np.load(exp_val / "psf_k.npy")
            + np.load(exp_val_w1 / "psf_k.npy")
            + np.load(exp_val_w2 / "psf_k.npy")
        ).astype(np.float32),
    )
    (long_psf_dir / "meta.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "run_id": "r_val",
                "sample_kind": "long_psf",
                "n_frames": 12,
                "bands_nm": [1250.0, 2200.0],
                "stamp_size": 32,
                "full_psf_size": 128,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    tr_pre_csv = tmp_path / "tr_pre.csv"
    tr_pre_csv.write_text("exposure_dir,max_wind_mps\nexp_tr,18.5\n", encoding="utf-8")
    tr_sup_csv = tmp_path / "tr_sup.csv"
    tr_sup_csv.write_text("exposure_dir\nexp_tr\n", encoding="utf-8")
    # Put w2 before w1 + include r_other to verify run_id filtering and chronological window_index sorting!
    val_sup_csv = tmp_path / "val_sup.csv"
    val_sup_csv.write_text(
        "exposure_dir\nexp_val_w0\nexp_val_w2\nexp_other\nexp_val_w1\n",
        encoding="utf-8",
    )

    # Save miniature pretrainer & supervised checkpoints directly via CLI/runners using custom ExposureConfig
    cfg = ExposureConfig(
        frame_size=28,
        patch_grid=4,
        modes=16,
        command_tokens=2,
        dim=16,
        heads=2,
        encoder_pairs=3,
        phase_depth=1,
        psf_depth=1,
        stamp=32,
        fft_size=128,
    )
    base_mod = PSFReconstructionTransformer(pupil, cfg)
    ckpt_primary = tmp_path / "primary.pt"
    base_settings = {
        "objective": "supervised-v1",
        "config": {
            "frame_size": 28,
            "patch_grid": 4,
            "modes": 16,
            "command_tokens": 2,
            "dim": 16,
            "heads": 2,
            "encoder_pairs": 3,
            "phase_depth": 1,
            "frame_chunk": 2,
            "stamp": 32,
            "fft_size": 128,
            "ref_nm": 1250.0,
            "field_radius_arcsec": 10.5,
            "encoder_attention": "interleaved",
            "psf_depth": 1,
            "decoder_dim": None,
            "psf_use_commands": True,
        },
        "cadence_s": 0.002,
        "command_delay_steps": 1,
        "command_mode": "real",
        "telemetry_features": {},
    }
    torch.save(
        {
            "epoch": 2,
            "global_step": 4,
            "best_val_loss": 0.42,
            "schedule": {"mode": "wsd", "lr": 2e-4, "warmup_fraction": 0.25, "cooldown_fraction": 0.25, "total_updates": 4},
            "settings": base_settings,
            "model": base_mod.state_dict(),
            "encoder": base_mod.encoder.state_dict(),
        },
        ckpt_primary,
    )

    # Single-checkpoint export (no optional ablations supplied)
    single_out = tmp_path / "single_ckpt_bundle"
    assert (
        cli_main(
            [
                "psfr",
                "probes",
                "--checkpoint",
                str(ckpt_primary),
                "--exposure-dir",
                str(exp_val),
                "--output-dir",
                str(single_out),
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    m_single = json.loads((single_out / "bundle_manifest.json").read_text(encoding="utf-8"))
    assert m_single["is_preview"] is False
    assert m_single["preview_badge_text"] == ""
    assert m_single["stacking_summary"]["num_windows"] == 1
    assert m_single["stacking_summary"]["total_frames"] == 4
    assert m_single["available_ablations"]["zero_dm_mode"] == "inference_ablation"
    assert m_single["available_ablations"]["pretrainer_checkpoint"] is False
    assert m_single["available_ablations"]["veran_otf_checkpoint"] is False
    # Verify single-window W == 1 graceful bar fallback in Fig 1, Fig 5, and pixel_softmax-only Fig 8 render cleanly!
    import matplotlib.pyplot as plt

    with np.load(single_out / "fig08_polychromatic.npz") as f08_single:
        assert bool(f08_single["has_veran_otf"]) is False
        assert bool(f08_single["has_head_comparison"]) is False
        fig8_s = dp_mod._render_fig08_frame({k: f08_single[k] for k in f08_single.files}, m_single, 1, 2, dpi=100)
        plt.close(fig8_s)

    with np.load(single_out / "fig01_exposure.npz") as f01_single:
        fig1_s = dp_mod._render_fig01_frame({k: f01_single[k] for k in f01_single.files}, m_single, 0, 0, dpi=100)
        plt.close(fig1_s)
    with np.load(single_out / "fig05_subtraction.npz") as f05_single:
        d5_s = {k: f05_single[k] for k in f05_single.files}
        fig5_s0 = dp_mod._render_fig05_frame(d5_s, m_single, 0.0, 0, dpi=100)
        fig5_s1 = dp_mod._render_fig05_frame(d5_s, m_single, 1.0, 0, dpi=100)
        try:
            obs_ax0 = next(ax for ax in fig5_s0.axes if ax.get_title().startswith("Crowded Field"))
            obs_ax1 = next(ax for ax in fig5_s1.axes if ax.get_title().startswith("Crowded Field"))
            img_w0 = np.asarray(obs_ax0.images[0].get_array())[..., :3]
            img_w1 = np.asarray(obs_ax1.images[0].get_array())[..., :3]
            assert not np.allclose(img_w0, img_w1)
            assert any("±5σ Res." in t.get_text() for t in obs_ax1.texts)
        finally:
            plt.close(fig5_s0)
            plt.close(fig5_s1)
    with np.load(single_out / "fig06_multimae.npz") as f06_single:
        assert bool(f06_single["has_pretrained_readout"]) is False
        fig_untrained = dp_mod._render_fig06_frame(
            {k: f06_single[k] for k in f06_single.files},
            m_single,
            0,
            dpi=100,
        )
        try:
            texts_single = [t.get_text() for t in fig_untrained.texts] + [
                t.get_text() for ax in fig_untrained.axes for t in ax.texts
            ]
        finally:
            plt.close(fig_untrained)
        assert any("UNTRAINED READOUT" in txt for txt in texts_single)

    # Multi-ablation export (omega + veran_otf + zero-dm + pretrainer + eval-metrics + mse/consistency histories)
    omega_cfg_dict = dict(base_settings["config"], encoder_attention="omega")
    omega_mod = PSFReconstructionTransformer(pupil, ExposureConfig(**omega_cfg_dict))
    ckpt_omega = tmp_path / "omega.pt"
    torch.save(
        {
            "epoch": 2,
            "global_step": 4,
            "schedule": {"mode": "wsd", "lr": 2e-4, "warmup_fraction": 0.25, "cooldown_fraction": 0.25, "total_updates": 4},
            "settings": dict(base_settings, config=omega_cfg_dict),
            "model": omega_mod.state_dict(),
        },
        ckpt_omega,
    )
    veran_cfg_dict = dict(
        base_settings["config"],
        psf_head="veran_otf",
        coherent_fourier_max_cycles=6,
        uncert_polar_rings=4,
    )
    veran_mod = PSFReconstructionTransformer(pupil, ExposureConfig(**veran_cfg_dict))
    ckpt_veran = tmp_path / "veran_otf.pt"
    torch.save(
        {
            "epoch": 2,
            "global_step": 4,
            "schedule": {"mode": "wsd", "lr": 2e-4, "warmup_fraction": 0.25, "cooldown_fraction": 0.25, "total_updates": 4},
            "settings": dict(base_settings, config=veran_cfg_dict, psf_head="veran_otf"),
            "model": veran_mod.state_dict(),
        },
        ckpt_veran,
    )
    ckpt_zdm = tmp_path / "zdm.pt"
    torch.save(
        {
            "epoch": 2,
            "global_step": 4,
            "schedule": {"mode": "wsd", "lr": 2e-4, "warmup_fraction": 0.25, "cooldown_fraction": 0.25, "total_updates": 4},
            "settings": dict(base_settings, command_mode="zero"),
            "model": base_mod.state_dict(),
        },
        ckpt_zdm,
    )
    pre_mod = TubeMaskPretrainer(PSFReconstructionTransformer(pupil, cfg))
    ckpt_pre = tmp_path / "pretrain.pt"
    torch.save(
        {
            "epoch": 1,
            "global_step": 2,
            "settings": {"config": base_settings["config"], "telemetry_features": {}},
            "pretrainer": pre_mod.state_dict(),
            "encoder": pre_mod.encoder.state_dict(),
        },
        ckpt_pre,
    )
    eval_dir = tmp_path / "eval_out"
    assert (
        cli_main(
            [
                "psfr",
                "eval",
                str(val_sup_csv),
                "--checkpoint",
                str(ckpt_primary),
                "--train-manifest",
                str(tr_sup_csv),
                "--output-dir",
                str(eval_dir),
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    mse_hist = tmp_path / "mse_run.history.jsonl"
    mse_hist.write_text(
        "\n".join(
            json.dumps({"global_step": s, "lr": 2e-4, "train_losses": {"shape": 0.25 - 0.03 * s}})
            for s in range(4)
        )
        + "\n",
        encoding="utf-8",
    )
    cons_hist = tmp_path / "cons_run.history.jsonl"
    cons_hist.write_text(
        "\n".join(
            json.dumps({"global_step": s, "lr": 1e-4, "train_losses": {"shape": 0.14 - 0.02 * s}})
            for s in range(2, 4)
        )
        + "\n",
        encoding="utf-8",
    )

    multi_out = tmp_path / "multi_ckpt_bundle"
    assert (
        cli_main(
            [
                "psfr",
                "probes",
                "--checkpoint",
                str(ckpt_primary),
                "--manifest",
                str(val_sup_csv),
                "--omega-checkpoint",
                str(ckpt_omega),
                "--veran-otf-checkpoint",
                str(ckpt_veran),
                "--zero-dm-checkpoint",
                str(ckpt_zdm),
                "--pretrainer-checkpoint",
                str(ckpt_pre),
                "--mse-run",
                str(mse_hist),
                "--consistency-run",
                str(cons_hist),
                "--eval-metrics",
                str(eval_dir),
                "--long-psf-dir",
                str(long_psf_dir),
                "--output-dir",
                str(multi_out),
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    m_multi = json.loads((multi_out / "bundle_manifest.json").read_text(encoding="utf-8"))
    assert m_multi["stacking_summary"]["num_windows"] == 3
    assert m_multi["stacking_summary"]["total_frames"] == 12
    assert m_multi["stacking_summary"]["long_psf_available"] is True
    assert m_multi["stacking_summary"]["long_psf_n_frames"] == 12
    assert m_multi["stacking_summary"]["long_psf_stack_l1"] < 1e-6
    assert m_multi["available_ablations"] == {
        "omega_checkpoint": True,
        "veran_otf_checkpoint": True,
        "zero_dm_checkpoint": True,
        "zero_dm_mode": "retrained_checkpoint",
        "pretrainer_checkpoint": True,
        "mse_run": True,
        "consistency_run": True,
        "eval_metrics": True,
        "long_psf_dir": True,
    }
    assert m_multi["total_bytes"] < MAX_PROBE_BUNDLE_BYTES
    with np.load(multi_out / "fig08_polychromatic.npz") as f08_multi:
        assert bool(f08_multi["has_veran_otf"]) is True
        assert bool(f08_multi["has_head_comparison"]) is True
        assert np.isfinite(f08_multi["otf_rcoh_mag"]).all()
        assert np.isfinite(f08_multi["otf_runcert"]).all()
        fig8_m = dp_mod._render_fig08_frame({k: f08_multi[k] for k in f08_multi.files}, m_multi, 1, 2, dpi=100)
        plt.close(fig8_m)
    with np.load(multi_out / "fig06_multimae.npz") as f06_multi:
        assert bool(f06_multi["has_pretrained_readout"]) is True
        fig_trained = dp_mod._render_fig06_frame(
            {k: f06_multi[k] for k in f06_multi.files},
            m_multi,
            0,
            dpi=100,
        )
        try:
            texts_multi = [t.get_text() for t in fig_trained.texts] + [
                t.get_text() for ax in fig_trained.axes for t in ax.texts
            ]
        finally:
            plt.close(fig_trained)
        assert not any("UNTRAINED READOUT" in txt for txt in texts_multi)

    # Single-checkpoint bundle (NaN sentinels for omitted ablations): strict allow_nan=False companion JSON +
    # bidirectional probe <-> renderer .npz key parity.
    with pytest.MonkeyPatch.context() as spy_mp:
        exp_s, hard_s, soft_s = _render_with_npz_key_spy(
            single_out, tmp_path / "single_figs", tmp_path / "single_comp", spy_mp
        )
    _assert_bidirectional_npz_key_parity(single_out, exp_s, hard_s, soft_s)
    _assert_strict_companion_json(tmp_path / "single_comp")

    # Wrong-head --veran-otf-checkpoint fails fast (pixel_softmax primary + pixel_softmax "veran" checkpoint,
    # and veran_otf primary + pixel_softmax "veran" checkpoint).
    neg_out = tmp_path / "neg_bundle"
    for primary_ckpt, wrong_veran in ((ckpt_primary, ckpt_omega), (ckpt_veran, ckpt_primary)):
        with pytest.raises(ValueError, match="must use psf_head='veran_otf'"):
            cli_main(
                [
                    "psfr",
                    "probes",
                    "--checkpoint",
                    str(primary_ckpt),
                    "--exposure-dir",
                    str(exp_val),
                    "--veran-otf-checkpoint",
                    str(wrong_veran),
                    "--output-dir",
                    str(neg_out),
                    "--device",
                    "cpu",
                ]
            )

    # Mismatched --long-psf-dir references (sample_kind, run_id, field grid, n_frames) fail fast.
    import shutil

    def _long_psf_variant(tag: str, *, meta_update: dict[str, object] | None = None, shift_xy: bool = False) -> Path:
        variant = tmp_path / f"long_psf_{tag}"
        shutil.copytree(long_psf_dir, variant)
        if meta_update:
            meta_v = json.loads((variant / "meta.json").read_text(encoding="utf-8"))
            meta_v.update(meta_update)
            (variant / "meta.json").write_text(json.dumps(meta_v), encoding="utf-8")
        if shift_xy:
            ids_v = np.load(variant / "field_ids.npy")
            xy_v = np.load(variant / "field_xy_arcsec.npy").copy()
            xy_v[ids_v != -1] = xy_v[ids_v != -1] + 0.25
            np.save(variant / "field_xy_arcsec.npy", xy_v.astype(xy_v.dtype))
        return variant

    for variant_dir, err_pat in (
        (_long_psf_variant("kind", meta_update={"sample_kind": "short_exposure"}), "sample_kind='long_psf'"),
        (_long_psf_variant("run", meta_update={"run_id": "r_other"}), "run_id"),
        (_long_psf_variant("grid", shift_xy=True), "Field grid mismatch"),
        (_long_psf_variant("nframes", meta_update={"n_frames": 0}), "n_frames"),
    ):
        with pytest.raises(ValueError, match=err_pat):
            cli_main(
                [
                    "psfr",
                    "probes",
                    "--checkpoint",
                    str(ckpt_primary),
                    "--exposure-dir",
                    str(exp_val),
                    "--long-psf-dir",
                    str(variant_dir),
                    "--output-dir",
                    str(neg_out),
                    "--device",
                    "cpu",
                ]
            )

    # CLI validation rejects mutually exclusive --demo + --checkpoint
    with pytest.raises(SystemExit):
        parse_args(["psfr", "probes", "--demo", "--checkpoint", str(ckpt_primary)])


def test_spin2_whisker_physics_chromatic_scaling_and_mtf_cutoff() -> None:
    from ultimate_project.models.psfr_pretrain import sample_wind_tubes
    from ultimate_project.optics.pupil import SUBARU_DIAMETER_M
    from ultimate_project.visualization.digital_paper import spin2_whisker_endpoints

    # 1. Spin-2 quadrupole whisker orientation: theta = 0.5 * atan2(e2, e1) in +y-up Cartesian coords
    x = np.zeros(4, dtype=np.float64)
    y = np.zeros(4, dtype=np.float64)
    e1 = np.array([0.20, -0.20, 0.0, 0.0], dtype=np.float64)
    e2 = np.array([0.0, 0.0, 0.20, -0.20], dtype=np.float64)
    x0, x1, y0, y1, mag, theta = spin2_whisker_endpoints(x, y, e1, e2, scale_arcsec_per_e=10.0)

    np.testing.assert_allclose(mag, 0.20, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(theta, [0.0, 0.5 * math.pi, 0.25 * math.pi, -0.25 * math.pi], rtol=0.0, atol=1e-12)
    # e1 > 0, e2 == 0 -> pure horizontal (+x) stick of length 2.0"
    assert (x1[0] - x0[0]) == pytest.approx(2.0, abs=1e-12)
    assert (y1[0] - y0[0]) == pytest.approx(0.0, abs=1e-12)
    # e1 < 0, e2 == 0 -> pure vertical (+y) stick of length 2.0"
    assert (x1[1] - x0[1]) == pytest.approx(0.0, abs=1e-12)
    assert (y1[1] - y0[1]) == pytest.approx(2.0, abs=1e-12)
    # e1 == 0, e2 > 0 -> +45 deg stick (+dx, +dy)
    assert (x1[2] - x0[2]) == pytest.approx(math.sqrt(2.0), abs=1e-12)
    assert (y1[2] - y0[2]) == pytest.approx(math.sqrt(2.0), abs=1e-12)
    # e1 == 0, e2 < 0 -> -45 deg stick (+dx, -dy)
    assert (x1[3] - x0[3]) == pytest.approx(math.sqrt(2.0), abs=1e-12)
    assert (y1[3] - y0[3]) == pytest.approx(-math.sqrt(2.0), abs=1e-12)

    # 2. Exact 0.5 * lambda / D angular pixel scaling (1250 nm -> 2200 nm) and uncropped MTF diffraction cutoff
    rad_to_mas = 180.0 * 3600.0 * 1000.0 / math.pi
    px_j_mas = 0.5 * (1250e-9 / SUBARU_DIAMETER_M) * rad_to_mas
    px_k_mas = 0.5 * (2200e-9 / SUBARU_DIAMETER_M) * rad_to_mas
    assert px_j_mas == pytest.approx(16.27262, rel=1e-4)
    assert px_k_mas == pytest.approx(28.63981, rel=1e-4)
    assert (px_k_mas / px_j_mas) == pytest.approx(2200.0 / 1250.0, rel=1e-12)

    # Uncropped Fraunhofer PSF (stamp == fft_size == 128, pupil 64x64 -> 0.5 lam/D/px) has exact zero MTF for u > D/lam
    from ultimate_project.optics.propagation import calibrated_amplitude

    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, 64), np.linspace(-1.0, 1.0, 64), indexing="ij")
    circ_pupil = ((xx * xx + yy * yy) <= 1.0).astype(np.float32)
    amp = calibrated_amplitude(torch.from_numpy(circ_pupil))
    uncropped_cfg = ExposureConfig(frame_size=28, patch_grid=4, modes=8, stamp=128, fft_size=128)
    zero_phase = torch.zeros(1, 1, 64, 64, dtype=torch.float32)
    airy = integrated_on_axis_psf(zero_phase, amp, torch.tensor([1250.0]), uncropped_cfg)[0].numpy()
    airy_unit = airy / airy.sum()
    mtf_2d = np.abs(np.fft.fftshift(np.fft.fft2(airy_unit)))
    freqs = np.fft.fftshift(np.fft.fftfreq(128, d=0.5))  # u / (D / lambda)
    uu_y, uu_x = np.meshgrid(freqs, freqs, indexing="ij")
    u_rad = np.hypot(uu_x, uu_y)
    assert float(np.max(mtf_2d[u_rad > 1.03])) < 1e-6

    # 3. Wind-tube duration formula clamp(floor(2*d/(cadence_s*v_max)+0.5), 1, T)
    d_sub = SUBARU_DIAMETER_M / 32.0
    active = torch.arange(16, dtype=torch.int64)
    t_masks = sample_wind_tubes(
        active,
        100,
        torch.tensor([19.06, 38.12, 0.0], dtype=torch.float32),
        d_sub,
        0.002,
        0.75,
        8,
    )
    assert t_masks.tube_frames.tolist() == [13, 6, 100]


def test_render_paper_all_seven_figures_mp4_fallback_and_companion_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import re
    import subprocess
    from PIL import Image
    from ultimate_project.visualization.digital_paper import PAPER_FIGURE_STEMS

    bundle_dir = tmp_path / "demo_probes"
    assert cli_main(["psfr", "probes", "--demo", "--output-dir", str(bundle_dir)]) == 0

    figures_dir = tmp_path / "figures"
    companion_dir = tmp_path / "companion_bundle"
    assert (
        cli_main(
            [
                "psfr",
                "render-paper",
                str(bundle_dir),
                "--output-dir",
                str(figures_dir),
                "--companion-dir",
                str(companion_dir),
                "--dpi",
                "300",
                "--fps",
                "20",
                "--video-dpi",
                "100",
                "--max-video-frames",
                "3",
            ]
        )
        == 0
    )

    render_manifest = json.loads((figures_dir / "render_manifest.json").read_text(encoding="utf-8"))
    assert render_manifest["is_preview"] is True
    assert set(render_manifest["figures"]) == set(PAPER_FIGURE_STEMS)

    import os

    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]
    except ImportError:
        imageio_ffmpeg = None
    ffmpeg_exe = (
        imageio_ffmpeg.get_ffmpeg_exe()
        if imageio_ffmpeg is not None and hasattr(imageio_ffmpeg, "get_ffmpeg_exe")
        else None
    )
    if ffmpeg_exe is not None and not Path(ffmpeg_exe).is_file():
        ffmpeg_exe = None

    for stem in PAPER_FIGURE_STEMS:
        pdf_path = figures_dir / f"{stem}.pdf"
        png_path = figures_dir / f"{stem}.png"
        assert pdf_path.is_file() and pdf_path.stat().st_size > 1024
        assert png_path.is_file() and png_path.stat().st_size > 1024

        # Check PDF MediaBox physical width == 7.10 in * 72 pt/in == 511.2 pt and Type 42 TrueType font embedding
        pdf_bytes = pdf_path.read_bytes()
        assert pdf_bytes.startswith(b"%PDF")
        mbox = re.search(rb"/MediaBox\s*\[\s*0(?:\.0+)?\s+0(?:\.0+)?\s+([0-9.]+)\s+([0-9.]+)\s*\]", pdf_bytes)
        assert mbox is not None
        assert float(mbox.group(1)) == pytest.approx(7.10 * 72.0, abs=0.5)
        assert b"/FontFile2" in pdf_bytes or b"/CIDFontType2" in pdf_bytes
        assert b"/Subtype /Type3" not in pdf_bytes

        # Check PNG exact 300 DPI width == 2130 px and even dimensions
        with Image.open(png_path) as im:
            w_png, h_png = im.size
        assert w_png == 2130
        assert w_png % 2 == 0 and h_png % 2 == 0

        vinfo = render_manifest["figures"][stem]["video"]
        if ffmpeg_exe is not None:
            mp4_path = figures_dir / f"{stem}.mp4"
            assert mp4_path.is_file() and mp4_path.stat().st_size > 512
            assert vinfo["format"] == "mp4"
            # Probe MP4 stream via ffmpeg -i to verify h264, yuv420p, 20 fps, and even WxH
            probe_proc = subprocess.run([ffmpeg_exe, "-i", str(mp4_path)], capture_output=True, text=True, check=False)
            info_txt = probe_proc.stderr
            assert "h264" in info_txt
            assert "yuv420p" in info_txt
            assert "20 fps" in info_txt or "20 tbr" in info_txt
            dim_match = re.search(r"(\d{3,4})x(\d{3,4})", info_txt)
            assert dim_match is not None
            assert int(dim_match.group(1)) % 2 == 0
            assert int(dim_match.group(2)) % 2 == 0
        else:
            assert vinfo["format"] in ("webp", "gif")
            assert Path(vinfo["path"]).is_file()
            assert vinfo["width_px"] % 2 == 0 and vinfo["height_px"] % 2 == 0

    # Verify companion_dir JSON + WebP/PNG schema & strict zero-NaN JSON compliance
    def _reject_nan(token: str) -> None:
        raise ValueError(f"Non-standard JSON constant {token!r} found")

    comp_manifest = json.loads(
        (companion_dir / "companion_manifest.json").read_text(encoding="utf-8"),
        parse_constant=_reject_nan,
    )
    assert comp_manifest["model_name"] == MODEL_DISPLAY_NAME
    assert comp_manifest["simulator_name"] == SIMULATOR_DISPLAY_NAME
    assert comp_manifest["is_preview"] is True
    assert comp_manifest["preview_badge_text"] == "PREVIEW DATA"
    for sec_key, sec_file in comp_manifest["sections"].items():
        sec_payload = json.loads((companion_dir / sec_file).read_text(encoding="utf-8"), parse_constant=_reject_nan)
        assert isinstance(sec_payload, dict) and sec_payload, f"Empty companion section {sec_key}"
    f01_comp = json.loads((companion_dir / "fig01.json").read_text(encoding="utf-8"), parse_constant=_reject_nan)
    assert len(f01_comp["phase_q2s"]["tiles"]) == 8
    assert f01_comp["phase_q2s"]["tiles"][0]["row_sum"] == pytest.approx(1.0, abs=1e-4)
    for stem, media in comp_manifest["figure_media"].items():
        assert media["png"].startswith("media/")
        assert media["pdf"].startswith("media/")
        assert media["video"].startswith("media/")
        staged_png = companion_dir / media["png"]
        assert staged_png.is_file()
        assert (companion_dir / media["pdf"]).is_file()
        assert (companion_dir / media["video"]).is_file()
        assert os.stat(staged_png).st_ino == os.stat(figures_dir / f"{stem}.png").st_ino
        assert os.stat(staged_png).st_nlink >= 2

    # Verify graceful Pillow .webp/.gif fallback when imageio_ffmpeg is absent!
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", None)
    fallback_dir = tmp_path / "figures_fallback"
    assert (
        cli_main(
            [
                "psfr",
                "render-paper",
                str(bundle_dir),
                "--output-dir",
                str(fallback_dir),
                "--dpi",
                "100",
                "--video-dpi",
                "80",
                "--max-video-frames",
                "2",
            ]
        )
        == 0
    )
    fb_manifest = json.loads((fallback_dir / "render_manifest.json").read_text(encoding="utf-8"))
    for stem in PAPER_FIGURE_STEMS:
        vinfo = fb_manifest["figures"][stem]["video"]
        assert vinfo["format"] in ("webp", "gif")
        assert Path(vinfo["path"]).is_file()
        assert vinfo["width_px"] % 2 == 0 and vinfo["height_px"] % 2 == 0


def test_render_paper_cluster_dev_without_imageio_ffmpeg(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cluster `pip install -e '.[dev]'` without `imageio_ffmpeg` runs probes + render-paper + companion cleanly."""
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", None)
    from ultimate_project.visualization.digital_paper import PAPER_FIGURE_STEMS

    bundle_dir = tmp_path / "cluster_bundle"
    figs_dir = tmp_path / "cluster_figs"
    comp_dir = tmp_path / "cluster_companion"
    assert cli_main(["psfr", "probes", "--demo", "--output-dir", str(bundle_dir)]) == 0
    assert (
        cli_main(
            [
                "psfr",
                "render-paper",
                str(bundle_dir),
                "--output-dir",
                str(figs_dir),
                "--companion-dir",
                str(comp_dir),
                "--dpi",
                "100",
                "--video-dpi",
                "80",
                "--max-video-frames",
                "2",
            ]
        )
        == 0
    )
    rm = json.loads((figs_dir / "render_manifest.json").read_text(encoding="utf-8"))
    cm = json.loads((comp_dir / "companion_manifest.json").read_text(encoding="utf-8"))
    for stem in PAPER_FIGURE_STEMS:
        assert rm["figures"][stem]["video"]["format"] in ("webp", "gif")
        assert (comp_dir / cm["figure_media"][stem]["video"]).is_file()


def _wcag_contrast_ratio(hex_a: str, hex_b: str) -> float:
    def _rel_lum(h: str) -> float:
        h = h.lstrip("#")
        rgb = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
        lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    la, lb = _rel_lum(hex_a), _rel_lum(hex_b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def test_paper_companion_contract_contrast_and_naming(tmp_path: Path) -> None:
    import re

    repo_root = Path(__file__).resolve().parents[1]
    comp_root = repo_root / "paper_companion"
    if not comp_root.is_dir():
        pytest.skip("local gitignored paper_companion/ directory not present")
    assert (comp_root / "package.json").is_file()
    assert (comp_root / "vite.config.js").is_file()
    assert (comp_root / "index.html").is_file()
    assert (comp_root / "src" / "App.vue").is_file()
    assert (comp_root / "src" / "style.css").is_file()
    assert (comp_root / "src" / "utils" / "colormaps.js").is_file()

    component_files = sorted((comp_root / "src" / "components").glob("Fig0*.vue"))
    assert len(component_files) == 8

    # 1. Strict Model vs Simulator naming across all Vue/HTML/JS sources
    all_src_files = [
        comp_root / "index.html",
        comp_root / "src" / "App.vue",
        comp_root / "src" / "utils" / "colormaps.js",
        *component_files,
    ]
    combined_text = "\n".join(p.read_text(encoding="utf-8") for p in all_src_files)
    assert "PSF-Reconstruction Transformer" in combined_text
    assert "PREVIEW DATA" in combined_text
    assert "UNTRAINED READOUT — pass --pretrainer-checkpoint" in combined_text
    assert "Phase Decoder Q→S (2D-RoPE Local Footprint)" in combined_text
    assert "Bias-Floor Convergence" in combined_text
    assert "Companion Matched-Filter SNR vs Integration T" in combined_text
    assert '<span class="math-keep">(0.5 λ/D)</span>' in (comp_root / "src" / "App.vue").read_text(encoding="utf-8")
    for vue_p in [comp_root / "src" / "App.vue", *component_files]:
        tmpl_m = re.search(r"<template>(.*)</template>", vue_p.read_text(encoding="utf-8"), flags=re.S)
        assert tmpl_m is not None
        vis_txt = re.sub(r"\{\{.*?\}\}", " ", re.sub(r"<[^>]+>", " ", tmpl_m.group(1)), flags=re.S)
        raw_underscores = [tok for tok in vis_txt.split() if "_" in tok]
        assert not raw_underscores, f"{vue_p.name} has visible ASCII underscores: {raw_underscores}"
    for forbidden in ("SPECULA Transformer", "SPECULA model", "SPECULA encoder", "SPECULA reconstructor"):
        assert forbidden.lower() not in combined_text.lower()

    # 2. WCAG >= 4.5:1 text contrast in both Light Editorial & Dark Observatory themes
    css_text = (comp_root / "src" / "style.css").read_text(encoding="utf-8")
    dark_idx = css_text.index('[data-theme="dark"]')
    light_block = css_text[:dark_idx]
    dark_block = css_text[dark_idx:]

    def _extract_vars(block: str) -> dict[str, str]:
        return dict(re.findall(r"--([a-z0-9-]+)\s*:\s*(#[0-9a-fA-F]{6})", block))

    for theme_name, block in (("light", light_block), ("dark", dark_block)):
        tv = _extract_vars(block)
        for fg_key in ("ink", "navy", "muted"):
            for bg_key in ("bg", "panel"):
                ratio = _wcag_contrast_ratio(tv[fg_key], tv[bg_key])
                assert ratio >= 4.5, f"{theme_name} --{fg_key} vs --{bg_key} contrast {ratio:.2f} < 4.5"

    # 3. Verify +y-up coordinate transforms & exported JSON property coverage against Vue components
    colormaps_js = (comp_root / "src" / "utils" / "colormaps.js").read_text(encoding="utf-8")
    assert "h - 1 - r" in colormaps_js  # +y-up Canvas row flip
    assert "0.5 * Math.atan2(e2, e1)" in colormaps_js  # spin-2 whisker angle
    fig02_vue = (comp_root / "src" / "components" / "Fig02WhiskerWeather.vue").read_text(encoding="utf-8")
    assert "fovLim - y" in fig02_vue  # +y-up SVG flip

    bundle_dir = tmp_path / "b"
    figs_dir = tmp_path / "f"
    comp_out = tmp_path / "c"
    assert cli_main(["psfr", "probes", "--demo", "--output-dir", str(bundle_dir)]) == 0
    assert (
        cli_main(
            [
                "psfr",
                "render-paper",
                str(bundle_dir),
                "--output-dir",
                str(figs_dir),
                "--companion-dir",
                str(comp_out),
                "--dpi",
                "100",
                "--video-dpi",
                "80",
                "--max-video-frames",
                "2",
            ]
        )
        == 0
    )

    for idx, comp_vue in enumerate(component_files, start=1):
        vue_src = comp_vue.read_text(encoding="utf-8")
        sec_json = json.loads((comp_out / f"fig0{idx}.json").read_text(encoding="utf-8"))
        # Every top-level `data.<prop>` accessed in template/script must exist in fig0X.json!
        referenced_props = set(re.findall(r"\bdata\.([a-zA-Z_][a-zA-Z0-9_]*)", vue_src))
        missing = referenced_props - set(sec_json.keys())
        assert not missing, f"{comp_vue.name} references missing JSON keys: {sorted(missing)}"

    # Verify every nested optical_geometry.<prop> accessed in App.vue and Fig04QueryRaycast.vue exists!
    comp_man = json.loads((comp_out / "companion_manifest.json").read_text(encoding="utf-8"))
    geom_props = set(re.findall(r"optical_geometry\.([a-zA-Z_][a-zA-Z0-9_]*)", combined_text)) | set(
        re.findall(r"opticalGeometry\.([a-zA-Z_][a-zA-Z0-9_]*)", combined_text)
    )
    missing_geom = geom_props - set(comp_man["optical_geometry"].keys())
    assert not missing_geom, f"Missing optical_geometry keys: {sorted(missing_geom)}"
    assert "drawWaterfallKymograph" in (comp_root / "src" / "components" / "Fig07WsdWaterfall.vue").read_text(encoding="utf-8")

    # 4. Real headless Chromium DOM + runtime JS error check when built dist/ and browser are available!
    dist_dir = comp_root / "dist"
    chrome_candidates = [
        Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
        *sorted(Path.home().glob("Library/Caches/ms-playwright/chromium*/chrome-mac*/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing")),
        *sorted(Path.home().glob("Library/Caches/ms-playwright/chromium_headless_shell*/chrome-headless-shell-mac*/chrome-headless-shell")),
    ]
    chrome_bin = next((p for p in chrome_candidates if p.is_file()), None)
    if dist_dir.is_dir() and (dist_dir / "index.html").is_file() and chrome_bin is not None:
        from functools import partial
        from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
        import shutil
        import subprocess
        import threading

        serve_root = tmp_path / "web_serve"
        shutil.copytree(dist_dir, serve_root)
        bundle_dst = serve_root / "bundle"
        if bundle_dst.exists():
            shutil.rmtree(bundle_dst)
        shutil.copytree(comp_out, bundle_dst)

        class _QuietHandler(SimpleHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                pass

        class _FastHTTPServer(ThreadingHTTPServer):
            request_queue_size = 32

        handler = partial(_QuietHandler, directory=str(serve_root))
        try:
            httpd = _FastHTTPServer(("127.0.0.1", 0), handler)
        except OSError as exc:
            pytest.skip(f"Loopback HTTP server blocked by sandbox permissions: {exc}")
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            proc = subprocess.run(
                [
                    str(chrome_bin),
                    "--headless",
                    "--disable-gpu",
                    "--no-sandbox",
                    "--virtual-time-budget=3500",
                    "--dump-dom",
                    f"http://127.0.0.1:{port}/index.html",
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            pytest.skip(f"Headless Chrome could not launch (sandbox permissions?): {exc}")
        finally:
            httpd.shutdown()
            httpd.server_close()

        if proc.returncode != 0 and "<html" not in proc.stdout.lower():
            # Browser never produced a DOM: launch was blocked (e.g. macOS sandbox container creation denied).
            pytest.skip(f"Headless Chrome launch blocked (exit {proc.returncode}): {proc.stderr[-400:]}")
        assert proc.returncode == 0, proc.stderr
        dom_html = proc.stdout
        assert "TypeError" not in proc.stderr and "ReferenceError" not in proc.stderr
        assert "Companion bundle not yet populated" not in dom_html
        for sec_id in ("fig01", "fig02", "fig03", "fig04", "fig05", "fig06", "fig07", "fig08"):
            assert f'id="{sec_id}"' in dom_html, f"Section #{sec_id} failed to mount in headless browser!"
        assert "PREVIEW DATA" in dom_html
        assert "2D Waterfall" in dom_html
        assert "Phase Decoder Q→S (2D-RoPE Local Footprint)" in dom_html
        assert "Bias-Floor Convergence" in dom_html
        assert "Companion Matched-Filter SNR vs Integration T" in dom_html


def test_extract_psf_query_sliced_attention_veran_otf_zero_redundant_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """extract_psf_query_sliced_attention must synthesize VeranFieldPSFDecoder PSF with 0 extra forward() calls."""
    import torch
    from ultimate_project.models.psfr import ExposureConfig, PSFReconstructionTransformer, VeranFieldPSFDecoder
    from ultimate_project.visualization.psfr_probes import extract_psf_query_sliced_attention

    torch.manual_seed(42)
    pupil = torch.zeros(32, 32, dtype=torch.float32)
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, 32),
        torch.linspace(-1.0, 1.0, 32),
        indexing="ij",
    )
    pupil[(yy.square() + xx.square()) <= 0.85**2] = 1.0

    cfg = ExposureConfig(
        frame_size=28,
        patch_grid=4,
        dim=16,
        decoder_dim=16,
        heads=2,
        encoder_pairs=1,
        phase_depth=1,
        psf_depth=1,
        modes=12,
        stamp=16,
        fft_size=64,
        frame_chunk=2,
        otf_frame_chunk=2,
        psf_head="veran_otf",
        zernike_max_order=4,
        coherent_fourier_max_cycles=4,
        uncert_polar_rings=4,
    )
    model = PSFReconstructionTransformer(pupil, cfg).eval()
    assert isinstance(model.psf_decoder, VeranFieldPSFDecoder)

    frames = torch.randn(1, 4, 28, 28)
    commands = torch.randn(1, 4, 12)
    queries = torch.tensor(
        [[[0.0, 0.0, 1250.0], [3.5, -2.0, 2200.0], [-4.0, 1.5, 1650.0]]],
        dtype=torch.float32,
    )

    with torch.no_grad():
        memory = model.encode(frames, commands)
        psf_ref = model.psf_decoder(memory, queries)

        forward_calls = 0
        orig_forward = model.psf_decoder.forward

        def _spy_forward(*args: object, **kwargs: object) -> object:
            nonlocal forward_calls
            forward_calls += 1
            return orig_forward(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(model.psf_decoder, "forward", _spy_forward)
        probe_out = extract_psf_query_sliced_attention(
            model.psf_decoder,
            memory,
            queries,
        )

    assert forward_calls == 0, f"Expected 0 redundant psf_decoder.forward calls, got {forward_calls}"
    weights = probe_out["weights"]
    psf_probe = probe_out["psf"]
    assert weights.shape[:4] == (1, frames.shape[1], cfg.heads, queries.shape[1])
    assert torch.allclose(weights.sum(dim=-1), torch.ones_like(weights.sum(dim=-1)), atol=1e-5)
    assert psf_probe.shape == psf_ref.shape
    assert torch.allclose(psf_probe, psf_ref, rtol=1e-5, atol=1e-6)


def test_float32_psf_probes_step_avg_long_psf_fig04_continuity_and_companion_waterfall(
    tmp_path: Path,
) -> None:
    """Verify float32 PSF probe promotion, step-avg 5000-frame long_psf parity, fig04 continuity, and .best/.stable waterfall."""
    from dataclasses import asdict
    import json
    import shutil
    import types
    import numpy as np
    import torch

    from ultimate_project.cli import main as cli_main
    from ultimate_project.evaluation.psfr_eval import build_stamp_grid_geometry
    from ultimate_project.models.psfr import ExposureConfig, PSFReconstructionTransformer
    from ultimate_project.optics.propagation import integrated_on_axis_psf
    from ultimate_project.visualization.psfr_probes import (
        MAX_PROBE_BUNDLE_BYTES,
        _load_long_psf_reference,
        _load_run_waterfall_from_prefix,
    )

    # 1. --demo mode: every linear PSF intensity array is np.float32 and bundle < 100 MB.
    demo_dir = tmp_path / "demo_f32_bundle"
    assert cli_main(["psfr", "probes", "--demo", "--output-dir", str(demo_dir)]) == 0
    demo_bytes = sum(p.stat().st_size for p in demo_dir.rglob("*") if p.is_file())
    assert demo_bytes < MAX_PROBE_BUNDLE_BYTES

    with np.load(demo_dir / "fig01_exposure.npz", allow_pickle=False) as f01:
        assert f01["stack_psf_true_on_axis_j"].dtype == np.float32
        assert f01["stack_psf_pred_on_axis_j"].dtype == np.float32
    with np.load(demo_dir / "fig04_query_raycast.npz", allow_pickle=False) as f04:
        assert f04["grid_psf_crop64"].dtype == np.float32
        assert f04["walk_psf_pred"].dtype == np.float32
        assert f04["walk_psf_true"].dtype == np.float32
    with np.load(demo_dir / "fig08_polychromatic.npz", allow_pickle=False) as f08:
        for k in ("psf_true_bb", "psf_veran_bb", "psf_softmax_bb", "psf_true_mono_h", "psf_veran_mono_h"):
            assert f08[k].dtype == np.float32, f"Expected float32 for demo fig08[{k!r}]"

    # 2. Checkpoint mode with step-averaged exposures (containing faint halo pixels 1e-12 < 2.98e-8),
    #    exact Fraunhofer on-axis stamps (testing fig04 continuity across (0, 0, 1250 nm)),
    #    step-averaged 5,000-frame long_psf reference, and .best.pt / .stable.pt companion waterfall loading.
    rng = np.random.default_rng(707)
    pupil = np.zeros((32, 32), dtype=np.float32)
    pupil[4:28, 4:28] = 1.0
    field_ids = np.array([-1, 0, 1, 2, 3], dtype=np.int64)
    field_xy = np.array(
        [[0.0, 0.0], [-5.0, -5.0], [5.0, -5.0], [-5.0, 5.0], [10.5, 10.5]],
        dtype=np.float32,
    )
    cfg = ExposureConfig(
        frame_size=28,
        patch_grid=4,
        modes=6,
        command_tokens=3,
        dim=16,
        heads=2,
        encoder_pairs=1,
        phase_depth=1,
        psf_depth=1,
        frame_chunk=4,
        stamp=16,
        fft_size=64,
        psf_head="pixel_softmax",
    )
    prop_ns = types.SimpleNamespace(stamp=16, fft_size=64, frame_chunk=4, ref_nm=1250.0)
    pup_t = torch.from_numpy(pupil)

    win_dirs: list[Path] = []
    win_j_list: list[np.ndarray] = []
    win_k_list: list[np.ndarray] = []
    step_ns = 2_000_000
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, 32, dtype=np.float32),
        np.linspace(-1.0, 1.0, 32, dtype=np.float32),
        indexing="ij",
    )
    for wi in range(2):
        wdir = tmp_path / f"win_{wi}"
        wdir.mkdir()
        t_len = 2
        ticks = np.arange(t_len, dtype=np.int64) * step_ns + (10 + wi * t_len) * step_ns
        # Smooth low-order Zernike-like residual phase over the centered 24x24 pupil so pure unmodified Fraunhofer
        # on_j genuinely produces positive dark-fringe / outer-halo pixels in [1e-13, 2e-8) (below float16 underflow).
        z_coeff = rng.normal(0.0, 0.015, size=(t_len, 4)).astype(np.float32)
        phase = np.stack(
            [
                (
                    z_coeff[t, 0] * xx
                    + z_coeff[t, 1] * yy
                    + z_coeff[t, 2] * (xx * xx - yy * yy)
                    + z_coeff[t, 3] * (xx * xx + yy * yy)
                )
                * pupil
                for t in range(t_len)
            ],
            axis=0,
        ).astype(np.float32)
        on_j = integrated_on_axis_psf(torch.from_numpy(phase)[None], pup_t, torch.tensor([1250.0]), prop_ns)[0].numpy().astype(np.float32)
        on_k = integrated_on_axis_psf(torch.from_numpy(phase)[None], pup_t, torch.tensor([2200.0]), prop_ns)[0].numpy().astype(np.float32)
        # Keep on-axis stamp 100% pure unmodified Fraunhofer (exact fig04 (0, 0, 1250 nm) continuity) while injecting
        # an explicit 1e-12 outer-halo pixel (float16(1e-12) == 0.0) on off-axis stamps.
        psf_j = np.stack([on_j] + [on_j.copy() for _ in range(len(field_ids) - 1)], axis=0).astype(np.float32)
        psf_k = np.stack([on_k] + [on_k.copy() for _ in range(len(field_ids) - 1)], axis=0).astype(np.float32)
        psf_j[1:, 0, 0] = 1e-12
        psf_k[1:, 0, 0] = 1e-12
        win_j_list.append(psf_j)
        win_k_list.append(psf_k)

        np.save(wdir / "pupil.npy", pupil)
        np.save(wdir / "shwfs_frames.npy", rng.uniform(2.0, 15.0, size=(t_len, 28, 28)).astype(np.float32))
        np.save(wdir / "dm_commands.npy", rng.normal(0.0, 0.3, size=(t_len, 6)).astype(np.float32))
        np.save(wdir / "time_ticks.npy", ticks)
        np.save(wdir / "dm_command_time_ticks.npy", ticks - step_ns)
        np.save(wdir / "residual_phase.npy", phase)
        np.save(wdir / "field_ids.npy", field_ids)
        np.save(wdir / "field_xy_arcsec.npy", field_xy)
        np.save(wdir / "psf_j.npy", psf_j)  # Already 1x step-averaged!
        np.save(wdir / "psf_k.npy", psf_k)
        (wdir / "meta.json").write_text(
            json.dumps(
                {
                    "run_id": "run_stack_01",
                    "sample_kind": "training",
                    "window_index": wi,
                    "n_frames": t_len,
                    "applied_command_delay_steps": 1,
                    "bands_nm": [1250.0, 2200.0],
                    "phase_wavelength_nm": 1250.0,
                    "phase_unit": "rad",
                }
            ),
            encoding="utf-8",
        )
        win_dirs.append(wdir)

    # Step-averaged long_psf dir matching the 2 stacked windows (and a 5,000-frame step-averaged long_psf check!).
    mean_j = (0.5 * (win_j_list[0].astype(np.float64) + win_j_list[1].astype(np.float64))).astype(np.float32)
    mean_k = (0.5 * (win_k_list[0].astype(np.float64) + win_k_list[1].astype(np.float64))).astype(np.float32)

    long_4 = tmp_path / "long_psf_4"
    long_4.mkdir()
    np.save(long_4 / "pupil.npy", pupil)
    np.save(long_4 / "field_ids.npy", field_ids)
    np.save(long_4 / "field_xy_arcsec.npy", field_xy)
    np.save(long_4 / "psf_j.npy", mean_j)  # Already 1x step-averaged!
    np.save(long_4 / "psf_k.npy", mean_k)
    (long_4 / "meta.json").write_text(
        json.dumps({"run_id": "run_stack_01", "sample_kind": "long_psf", "n_frames": 4, "bands_nm": [1250.0, 2200.0]}),
        encoding="utf-8",
    )

    long_5000 = tmp_path / "long_psf_5000"
    long_5000.mkdir()
    np.save(long_5000 / "pupil.npy", pupil)
    np.save(long_5000 / "field_ids.npy", field_ids)
    np.save(long_5000 / "field_xy_arcsec.npy", field_xy)
    np.save(long_5000 / "psf_j.npy", mean_j)  # 1x step-averaged with n_frames=5000 (zero 1/5000 drop!)
    np.save(long_5000 / "psf_k.npy", mean_k)
    (long_5000 / "meta.json").write_text(
        json.dumps({"run_id": "run_stack_01", "sample_kind": "long_psf", "n_frames": 5000, "bands_nm": [1250.0, 2200.0]}),
        encoding="utf-8",
    )
    lj_5k, lk_5k, n_5k = _load_long_psf_reference(
        long_5000,
        primary_run_id="run_stack_01",
        field_ids=field_ids,
        field_xy=field_xy,
    )
    assert n_5k == 5000
    assert float(np.sum(np.abs(lj_5k[0].astype(np.float64) - mean_j[0].astype(np.float64)))) <= 1e-5
    assert float(np.sum(np.abs(lk_5k[0].astype(np.float64) - mean_k[0].astype(np.float64)))) <= 1e-5

    manifest_csv = tmp_path / "val.csv"
    manifest_csv.write_text("exposure_dir\n" + "\n".join(str(d) for d in win_dirs) + "\n", encoding="utf-8")

    # Build <stem>.pt, <stem>.best.pt, <stem>.stable.pt sharing <stem>.history.jsonl & <stem>.probes/step_*.npz
    mdl = PSFReconstructionTransformer(pupil, cfg).eval()
    ckpt_base = tmp_path / "run_model.pt"
    ckpt_best = tmp_path / "run_model.best.pt"
    ckpt_stable = tmp_path / "run_model.stable.pt"
    ckpt_payload = {
        "epoch": 3,
        "global_step": 3,
        "schedule": {"mode": "wsd", "lr": 2e-4, "warmup_fraction": 0.2, "cooldown_fraction": 0.2, "total_updates": 3},
        "settings": {
            "config": asdict(cfg),
            "cadence_s": 0.002,
            "command_delay_steps": 1,
            "command_mode": "real",
            "telemetry_features": {},
        },
        "model": mdl.state_dict(),
    }
    torch.save(ckpt_payload, ckpt_base)
    shutil.copy2(ckpt_base, ckpt_best)
    shutil.copy2(ckpt_base, ckpt_stable)

    geom = build_stamp_grid_geometry(cfg.stamp, pupil_diameter_px=32, fft_size=64, patch_grid=4)
    n_rad = len(geom.radial_centers_lam_d)
    n_mtf = len(geom.mtf_centers_u_norm)
    hist_path = tmp_path / "run_model.history.jsonl"
    probes_dir = tmp_path / "run_model.probes"
    probes_dir.mkdir()
    hist_lines = []
    for st in (1, 2, 3):
        hist_lines.append(
            json.dumps(
                {
                    "global_step": st,
                    "epoch": st,
                    "lr": 2e-4 / st,
                    "muon_grad_norm": 0.5 / st,
                    "adamw_grad_norm": 0.3 / st,
                    "layerscale_rms": {"all": 1e-4 * st},
                }
            )
        )
        np.savez_compressed(
            probes_dir / f"step_{st:06d}.npz",
            probe_kind=np.asarray("supervised"),
            global_step=np.int64(st),
            lr=np.float32(2e-4 / st),
            radial_dex_j=np.full(n_rad, 0.3 / st, dtype=np.float32),
            mtf_rel_error_j=np.full(n_mtf, 0.2 / st, dtype=np.float32),
        )
    hist_path.write_text("\n".join(hist_lines) + "\n", encoding="utf-8")

    # Direct companion waterfall resolution check across .pt, .best.pt, .stable.pt
    wf_base = _load_run_waterfall_from_prefix(ckpt_base, geom)
    wf_best = _load_run_waterfall_from_prefix(ckpt_best, geom)
    wf_stable = _load_run_waterfall_from_prefix(ckpt_stable, geom)
    assert wf_base is not None and wf_best is not None and wf_stable is not None
    assert len(wf_base["steps"]) == 3
    np.testing.assert_array_equal(wf_best["steps"], wf_base["steps"])
    np.testing.assert_array_equal(wf_stable["steps"], wf_base["steps"])

    # Full psfr probes run passing --checkpoint <stem>.best.pt and --long-psf-dir
    ckpt_bundle = tmp_path / "ckpt_best_bundle"
    assert (
        cli_main(
            [
                "psfr",
                "probes",
                "--checkpoint",
                str(ckpt_best),
                "--manifest",
                str(manifest_csv),
                "--long-psf-dir",
                str(long_4),
                "--output-dir",
                str(ckpt_bundle),
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    ckpt_bytes = sum(p.stat().st_size for p in ckpt_bundle.rglob("*") if p.is_file())
    assert ckpt_bytes < MAX_PROBE_BUNDLE_BYTES
    man_ckpt = json.loads((ckpt_bundle / "bundle_manifest.json").read_text(encoding="utf-8"))
    assert man_ckpt["stacking_summary"]["long_psf_stack_l1"] <= 1e-5

    with np.load(ckpt_bundle / "fig01_exposure.npz", allow_pickle=False) as f01_c:
        assert f01_c["stack_psf_true_on_axis_j"].dtype == np.float32
        assert f01_c["stack_psf_pred_on_axis_j"].dtype == np.float32
        # Pure Fraunhofer on_j genuinely contains dark-fringe / outer-halo pixels in [1e-13, 2e-8) that would
        # underflow to 0.0 in float16, and stack_psf_true_on_axis_j preserves them accurately in float32.
        for slot_idx, ref_on_j in ((0, win_j_list[0][0]), (-1, mean_j[0])):
            dark_coords = np.argwhere((ref_on_j >= 1e-13) & (ref_on_j < 2e-8))
            assert len(dark_coords) > 0, "Expected at least one Fraunhofer dark-fringe pixel in [1e-13, 2e-8)"
            dy, dx = int(dark_coords[0, 0]), int(dark_coords[0, 1])
            ref_val = float(ref_on_j[dy, dx])
            assert 1e-13 <= ref_val < 2e-8
            assert float(np.float16(ref_val)) == 0.0
            assert float(f01_c["stack_psf_true_on_axis_j"][slot_idx, dy, dx]) == pytest.approx(
                ref_val, rel=1e-5, abs=0.0
            )

    with np.load(ckpt_bundle / "fig04_query_raycast.npz", allow_pickle=False) as f04_c:
        assert f04_c["grid_psf_crop64"].dtype == np.float32
        assert f04_c["walk_psf_pred"].dtype == np.float32
        assert f04_c["walk_psf_true"].dtype == np.float32
        # Off-axis fig04 walk query preserves the injected 1e-12 halo pixel (which underflows to 0.0 in float16).
        assert float(np.float16(1e-12)) == 0.0
        assert float(f04_c["walk_psf_true"][1, 0, 0]) == pytest.approx(1e-12, rel=1e-5, abs=0.0)
        # Continuity across (0, 0, 1250 nm) between catalog FoV query (index 0) and Fraunhofer chromatic query!
        walk_q = f04_c["walk_queries"]
        n_fov = int(f04_c["walk_fov_count"])
        rad_true = f04_c["walk_radial_true"]
        chroma_j_idx = next(
            i
            for i in range(n_fov, len(walk_q))
            if abs(float(walk_q[i, 0])) <= 1e-5
            and abs(float(walk_q[i, 1])) <= 1e-5
            and abs(float(walk_q[i, 2]) - 1250.0) <= 5.0
        )
        np.testing.assert_allclose(rad_true[0], rad_true[chroma_j_idx], rtol=1e-4, atol=1e-5)

    with np.load(ckpt_bundle / "fig07_waterfall.npz", allow_pickle=False) as f07_c:
        assert len(f07_c["steps"]) == 3

    with np.load(ckpt_bundle / "fig08_polychromatic.npz", allow_pickle=False) as f08_c:
        for k in ("psf_true_bb", "psf_veran_bb", "psf_softmax_bb", "psf_true_mono_h", "psf_veran_mono_h"):
            assert f08_c[k].dtype == np.float32, f"Expected float32 for ckpt fig08[{k!r}]"


def test_fig04_stationary_ylims_and_fig07_passband_mtf_bounding(tmp_path: Path) -> None:
    """Verify Fig 4 stationary walk-wide y-limits, Fig 7 passband MTF bounding, and psfr render-paper exit 0."""
    import json
    import matplotlib.pyplot as plt
    import numpy as np

    from ultimate_project.cli import main as cli_main
    from ultimate_project.visualization import digital_paper as dp_mod

    bundle_dir = tmp_path / "demo_bundle"
    assert cli_main(["psfr", "probes", "--demo", "--output-dir", str(bundle_dir)]) == 0
    manifest = json.loads((bundle_dir / "bundle_manifest.json").read_text(encoding="utf-8"))

    # 1. Figure 4: ax_rad and ax_mtf y-axis limits are strictly identical (rtol=0, atol=0) across all walk steps.
    with np.load(bundle_dir / "fig04_query_raycast.npz", allow_pickle=False) as f04:
        d4 = {k: f04[k] for k in f04.files}
    n_walk = len(d4["walk_queries"])
    sample_steps = sorted({0, n_walk // 3, n_walk // 2, n_walk - 1})
    rad_ylims: list[tuple[float, float]] = []
    mtf_ylims: list[tuple[float, float]] = []
    for st in sample_steps:
        fig = dp_mod._render_fig04_frame(d4, manifest, st, dpi=100)
        try:
            ax_rad = next(ax for ax in fig.axes if ax.get_title() == "Radial Profile (λ/D)")
            ax_mtf = next(ax for ax in fig.axes if ax.get_title() == "Optical MTF & Cutoff")
            rad_ylims.append(tuple(float(v) for v in ax_rad.get_ylim()))
            mtf_ylims.append(tuple(float(v) for v in ax_mtf.get_ylim()))
        finally:
            plt.close(fig)
    for yl in rad_ylims[1:]:
        np.testing.assert_allclose(yl, rad_ylims[0], rtol=0.0, atol=0.0)
    for yl in mtf_ylims[1:]:
        np.testing.assert_allclose(yl, mtf_ylims[0], rtol=0.0, atol=0.0)

    # 2. Figure 7: out-of-band (u_n > 1.0 + 1e-6) ~2000.0 spikes are masked and never blow up ax_s2 y-axis.
    with np.load(bundle_dir / "fig07_waterfall.npz", allow_pickle=False) as f07:
        d7 = {k: np.array(f07[k], copy=True) for k in f07.files}
    u_n = np.asarray(d7["mtf_centers_u_norm"], dtype=np.float64)
    oob_mask = u_n > 1.0 + 1e-6
    assert bool(oob_mask.any()), "Expected out-of-band bins u_n > 1.0 in fig07_waterfall.npz"
    for key in ("mtf_waterfall_hellinger", "mtf_waterfall_mse", "mtf_waterfall_consistency"):
        arr = np.asarray(d7[key], dtype=np.float32)
        arr[:, ~oob_mask] = np.minimum(arr[:, ~oob_mask], 0.25)
        arr[:, oob_mask] = 2000.0
        d7[key] = arr

    n_wf = len(d7["steps"])
    wf_steps = sorted({0, n_wf // 2, n_wf - 1})
    s2_ylims: list[tuple[float, float]] = []
    for ci in wf_steps:
        fig = dp_mod._render_fig07_frame(d7, manifest, ci, dpi=100)
        try:
            ax_s2 = next(ax for ax in fig.axes if ax.get_title() == "MTF Error vs u / (D/λ)")
            s2_ylims.append(tuple(float(v) for v in ax_s2.get_ylim()))
            # Verify plotted data lines (excluding vertical axvline at u=1.0) mask out-of-band points to NaN.
            curve_lines = [ln for ln in ax_s2.get_lines() if len(ln.get_xdata()) == len(u_n)]
            assert len(curve_lines) >= 1
            for ln in curve_lines:
                ydata = np.asarray(ln.get_ydata(), dtype=np.float64)
                assert bool(np.isnan(ydata[oob_mask]).all())
                assert bool(np.isfinite(ydata[~oob_mask]).any())
        finally:
            plt.close(fig)
    for yl in s2_ylims[1:]:
        np.testing.assert_allclose(yl, s2_ylims[0], rtol=0.0, atol=0.0)
    assert s2_ylims[0][0] == pytest.approx(0.0, abs=0.0)
    assert s2_ylims[0][1] < 1.0

    # 3. psfr render-paper exits 0 on the demo bundle (static + videos with fast max-video-frames=2).
    out_figs = tmp_path / "rendered_paper"
    assert (
        cli_main(
            [
                "psfr",
                "render-paper",
                str(bundle_dir),
                "--output-dir",
                str(out_figs),
                "--dpi",
                "100",
                "--video-dpi",
                "72",
                "--max-video-frames",
                "2",
            ]
        )
        == 0
    )
    assert (out_figs / "fig04_query_raycast_chromatic.png").is_file()
    assert (out_figs / "fig07_wsd_frequency_waterfall.png").is_file()

def test_project_tokens_pca_rgb_sign_and_row_permutation_equivariance() -> None:
    """project_tokens_pca_rgb(-X) == project_tokens_pca_rgb(X) and project_tokens_pca_rgb(P @ X) == P @ rgb(X)."""
    from ultimate_project.visualization.psfr_probes import project_tokens_pca_rgb

    rng = np.random.default_rng(1234)
    # Skewed non-Gaussian latent factors make every principal axis carry a well-defined third moment.
    latent = rng.gamma(shape=2.0, scale=1.0, size=(96, 3)) * np.array([3.0, 2.0, 1.2])
    mixing = rng.normal(size=(3, 12))
    tokens = (latent @ mixing + 0.05 * rng.normal(size=(96, 12))).astype(np.float32)
    x_3d = tokens.reshape(4, 24, 12)

    rgb, ratios = project_tokens_pca_rgb(x_3d)
    rgb_neg, ratios_neg = project_tokens_pca_rgb(-x_3d)
    np.testing.assert_allclose(rgb_neg, rgb, rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(ratios_neg, ratios, rtol=0.0, atol=1e-6)

    # Row permutation across the flattened [T * A] token axis permutes RGB rows identically.
    perm = rng.permutation(96)
    flat_rgb, _ = project_tokens_pca_rgb(tokens[None])
    perm_rgb, perm_ratios = project_tokens_pca_rgb(tokens[perm][None])
    np.testing.assert_allclose(perm_rgb[0], flat_rgb[0][perm], rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(perm_ratios, ratios, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(flat_rgb.reshape(4, 24, 3), rgb, rtol=0.0, atol=1e-5)

    # Combined sign flip + permutation, and torch inputs, stay equivariant.
    both_rgb, _ = project_tokens_pca_rgb(torch.from_numpy(-tokens[perm][None]))
    np.testing.assert_allclose(both_rgb[0], flat_rgb[0][perm], rtol=0.0, atol=1e-5)
    assert rgb.dtype == np.float32 and float(rgb.min()) >= 0.0 and float(rgb.max()) <= 1.0


class _KeyRecordingDict(dict):
    """dict that records hard (``__getitem__``) and soft (``get`` / ``in``) key accesses."""

    def __init__(self, data: dict, hard: set, soft: set) -> None:
        super().__init__(data)
        self._hard = hard
        self._soft = soft

    def __getitem__(self, key):  # type: ignore[no-untyped-def]
        self._hard.add(key)
        return super().__getitem__(key)

    def get(self, key, default=None):  # type: ignore[no-untyped-def]
        self._soft.add(key)
        return super().get(key, default)

    def __contains__(self, key) -> bool:  # type: ignore[no-untyped-def]
        self._soft.add(key)
        return super().__contains__(key)


def _render_with_npz_key_spy(
    bundle_dir: Path,
    out_dir: Path,
    comp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[dict[str, set[str]], dict[str, set[str]], dict[str, set[str]]]:
    """Run render_paper_suite + export_web_companion_bundle while recording .npz key accesses per file."""
    from contextlib import contextmanager

    import ultimate_project.visualization.digital_paper as dp_mod

    hard: dict[str, set[str]] = {}
    soft: dict[str, set[str]] = {}
    exported: dict[str, set[str]] = {}
    orig_load = dp_mod._load_bundle_arrays

    def _spy_load(path: Path) -> dict:
        name = Path(path).name
        arrays = orig_load(path)
        exported[name] = set(arrays)
        return _KeyRecordingDict(arrays, hard.setdefault(name, set()), soft.setdefault(name, set()))

    @contextmanager
    def _spy_open(path: Path):  # type: ignore[no-untyped-def]
        yield _spy_load(path)

    monkeypatch.setattr(dp_mod, "_load_bundle_arrays", _spy_load)
    monkeypatch.setattr(dp_mod, "_open_bundle_npz", _spy_open)
    monkeypatch.setattr(dp_mod, "_fig_to_rgb", lambda _fig: np.zeros((4, 4, 3), dtype=np.uint8))
    monkeypatch.setattr(dp_mod, "_resolve_ffmpeg_exe", lambda: None)
    dp_mod.render_paper_suite(
        bundle_dir,
        out_dir,
        companion_dir=comp_dir,
        dpi=40,
        video_dpi=40,
        max_video_frames=2,
    )
    return exported, hard, soft


def _assert_bidirectional_npz_key_parity(
    bundle_dir: Path,
    exported: dict[str, set[str]],
    hard: dict[str, set[str]],
    soft: dict[str, set[str]],
) -> None:
    manifest = json.loads((bundle_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
    assert set(exported) == set(manifest["files"])
    for name, keys in exported.items():
        read_any = hard.get(name, set()) | soft.get(name, set())
        dead = keys - read_any
        assert not dead, f"{name} exports keys never read by digital_paper.py: {sorted(dead)}"
        phantom = hard.get(name, set()) - keys
        assert not phantom, f"digital_paper.py hard-reads keys absent from {name}: {sorted(phantom)}"


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"Non-RFC-8259 JSON constant {token!r}")


def _assert_strict_companion_json(comp_dir: Path) -> None:
    json_files = sorted(comp_dir.glob("fig0*.json")) + [comp_dir / "companion_manifest.json"]
    assert len(json_files) == 9
    for jf in json_files:
        text = jf.read_text(encoding="utf-8")
        json.loads(text, parse_constant=_reject_json_constant)
        for bad in ("NaN", "Infinity"):
            assert bad not in text, f"{jf.name} contains {bad}"


def test_companion_json_allow_nan_false_and_bidirectional_npz_key_spy_demo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--demo companion JSONs are strict RFC 8259, NaN payloads fail fast, and .npz keys match bidirectionally."""
    import ultimate_project.visualization.digital_paper as dp_mod

    bundle_dir = tmp_path / "demo_bundle"
    assert cli_main(["psfr", "probes", "--demo", "--output-dir", str(bundle_dir)]) == 0
    with pytest.MonkeyPatch.context() as spy_mp:
        exported, hard, soft = _render_with_npz_key_spy(bundle_dir, tmp_path / "figs", tmp_path / "comp", spy_mp)
    _assert_bidirectional_npz_key_parity(bundle_dir, exported, hard, soft)
    _assert_strict_companion_json(tmp_path / "comp")

    # A synthetic un-sanitized NaN float flowing into a companion JSON fails fast with ValueError.
    orig_load = dp_mod._load_bundle_arrays

    def _nan_poisoned(path: Path) -> dict:
        arrays = dict(orig_load(path))
        if Path(path).name == "fig02_whiskers.npz":
            for key, val in list(arrays.items()):
                if np.issubdtype(np.asarray(val).dtype, np.floating):
                    arrays[key] = np.full_like(val, np.nan)
        return arrays

    monkeypatch.setattr(dp_mod, "_load_bundle_arrays", _nan_poisoned)
    with pytest.raises(ValueError, match="(?i)out of range float values are not JSON compliant|nan"):
        dp_mod.export_web_companion_bundle(bundle_dir, tmp_path / "figs", tmp_path / "comp_nan", {"figures": {}})

    with pytest.raises(ValueError):
        dp_mod._companion_json_dumps({"x": float("nan")})
    with pytest.raises(ValueError):
        dp_mod._companion_json_dumps({"x": float("inf")})


def test_render_paper_default_uncapped_pacing_and_gif_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default max_video_frames=None exercises _fig01_pace, _fig05_pace, and _pace_hold_with_end; WebP failure -> GIF."""
    from PIL import Image

    import ultimate_project.visualization.digital_paper as dp_mod

    bundle_dir = tmp_path / "demo_bundle"
    assert cli_main(["psfr", "probes", "--demo", "--output-dir", str(bundle_dir)]) == 0

    recorded: dict[str, list[np.ndarray]] = {}

    def _record_encode(frames_rgb: list[np.ndarray], output_dir: Path, stem: str, *, fps: int = 20) -> dict:
        recorded[stem] = list(frames_rgb)
        return {"path": str(output_dir / f"{stem}.mp4"), "format": "mp4", "num_frames": len(frames_rgb), "fps": fps}

    frame_counter = iter(range(10**6))

    def _unique_rgb(_fig: object) -> np.ndarray:
        arr = np.zeros((4, 4, 3), dtype=np.uint8)
        arr[0, 0, 0] = next(frame_counter) % 251
        return arr

    with pytest.MonkeyPatch.context() as pace_mp:
        pace_mp.setattr(dp_mod, "_encode_animation", _record_encode)
        pace_mp.setattr(dp_mod, "_fig_to_rgb", _unique_rgb)
        dp_mod.render_paper_suite(bundle_dir, tmp_path / "figs", dpi=40, video_dpi=40, max_video_frames=None)

    import itertools

    def _run_lengths(frames: list[np.ndarray]) -> list[int]:
        return [sum(1 for _ in g) for _k, g in itertools.groupby(frames, key=id)]

    assert set(recorded) == set(dp_mod.PAPER_FIGURE_STEMS)
    # _fig01_pace: [6, 4, ..., 4, 16] -> 4 n + 14
    reps01 = _run_lengths(recorded["fig01_exposure_cinema"])
    n01 = len(reps01)
    assert n01 >= 3
    assert reps01 == [6, *([4] * (n01 - 2)), 16]
    assert len(recorded["fig01_exposure_cinema"]) == 4 * n01 + 14
    # _fig05_pace: base 3 with 8 / 10 / 16 / 8 holds at buildup start, buildup end, wipe peak, end -> 3 n + 30
    reps05 = _run_lengths(recorded["fig05_science_subtraction"])
    n05 = len(reps05)
    assert n05 > 13
    expected05 = [3] * n05
    expected05[0] = 8
    expected05[n05 - 13 - 1] = 10
    expected05[n05 - 13 + 7] = 16
    expected05[-1] = 8
    assert reps05 == expected05
    assert len(recorded["fig05_science_subtraction"]) == 3 * n05 + 30
    # _pace_hold_with_end(hold=4, end_extra): [8, 4, ..., 4, 4 + end_extra] -> 4 n + 4 + end_extra
    for stem, end_extra in (
        ("fig03_flowing_pupil_pca_omega", 12),
        ("fig04_query_raycast_chromatic", 8),
        ("fig06_multimae_wind_tubes", 16),
        ("fig07_wsd_frequency_waterfall", 12),
    ):
        reps_u = _run_lengths(recorded[stem])
        n_u = len(reps_u)
        assert n_u >= 2
        assert reps_u == [8, *([4] * (n_u - 2)), 4 + end_extra], stem
        assert len(recorded[stem]) == 4 * n_u + 4 + end_extra, stem
    # Constant-hold figures: max(16, round(108 / n)) per unique frame
    for stem in ("fig02_whisker_weather", "fig08_polychromatic_filter_otf"):
        reps_c = _run_lengths(recorded[stem])
        n_u = len(reps_c)
        expected_hold = max(16, int(round(108 / max(1, n_u))))
        assert reps_c == [expected_hold] * n_u, stem
        assert len(recorded[stem]) == n_u * expected_hold, stem

    # .webp failure -> non-empty multi-frame .gif fallback when imageio-ffmpeg is unavailable
    monkeypatch.setattr(dp_mod, "_resolve_ffmpeg_exe", lambda: None)
    orig_save = Image.Image.save

    def _fail_webp(self: Image.Image, fp: object, format: str | None = None, **kwargs: object) -> None:  # noqa: A002
        if (format or "").upper() == "WEBP" or str(fp).lower().endswith(".webp"):
            raise OSError("WebP animation encoder unavailable")
        return orig_save(self, fp, format=format, **kwargs)

    monkeypatch.setattr(Image.Image, "save", _fail_webp)
    frames = [np.full((6, 8, 3), 40 * i, dtype=np.uint8) for i in range(5)]
    out_dir = tmp_path / "gif_out"
    out_dir.mkdir()
    meta = dp_mod._encode_animation(frames, out_dir, "fallback_anim", fps=20)
    assert meta["format"] == "gif"
    gif_path = Path(meta["path"])
    assert gif_path.suffix == ".gif" and gif_path.is_file() and gif_path.stat().st_size > 0
    assert not list(out_dir.glob("*.webp"))
    with Image.open(gif_path) as gif_img:
        assert getattr(gif_img, "n_frames", 1) == 5


@pytest.mark.parametrize("device_name", _available_devices())
def test_unified_otf_psf_and_phase_query_sliced_attention_parity(
    device_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exact float32 query-sliced PSF and (0, 0) spatial phase patch parity on unified_otf."""
    from ultimate_project.models.psfr import UnifiedVeranFieldPSFDecoder, _apply_rms_norm

    torch.manual_seed(43)
    device = torch.device(device_name)
    pupil = torch.zeros(32, 32, dtype=torch.float32)
    pupil[4:28, 4:28] = 1.0
    cfg = ExposureConfig(
        frame_size=28,
        patch_grid=4,
        modes=12,
        command_tokens=4,
        dim=24,
        decoder_dim=16,
        heads=2,
        encoder_pairs=2,
        phase_depth=1,
        psf_depth=2,
        stamp=16,
        fft_size=64,
        psf_head="unified_otf",
        coherent_fourier_max_cycles=8,
        uncert_polar_rings=5,
    )
    adapters = {"aux": TelemetryAdapter(3, cfg.dim)}
    model = PSFReconstructionTransformer(pupil, cfg, telemetry_adapters=adapters).to(device).eval()
    assert model.phase_decoder is None
    assert isinstance(model.psf_decoder, UnifiedVeranFieldPSFDecoder)

    # Set non-trivial LayerScale (gamma=1.0) so 2D RoPE cannot hide behind 1e-4 init scaling.
    with torch.no_grad():
        for blk in model.psf_decoder.blocks:
            blk.ls1.gamma.fill_(1.0)
            blk.ls2.gamma.fill_(1.0)

    frames = torch.rand(1, 3, 28, 28, device=device) * 40.0
    commands = torch.randn(1, 3, 12, device=device)
    aux_vals = torch.randn(1, 2, 3, device=device)
    aux_times = torch.tensor([[0.5, 2.0]], device=device)
    memory = model.encode(frames, commands, telemetry={"aux": (aux_vals, aux_times)})
    n_all = int(memory.subapertures.shape[1] * (memory.subapertures.shape[2] + cfg.command_tokens) + 2)

    # 1. UnifiedVeranFieldPSFDecoder PSF query-sliced parity, coordinate deduplication, and zero forward() calls.
    all_queries = torch.tensor(
        [
            [
                [0.0, 0.0, 1250.0],
                [0.0, 0.0, 2200.0],
                [5.0, -3.5, 1635.0],
                [-8.0, 6.5, 2200.0],
                [10.5, 10.5, 1250.0],
            ]
        ],
        dtype=torch.float32,
        device=device,
    )
    forward_calls = 0
    orig_forward = model.psf_decoder.forward
    orig_softmax = torch.softmax
    softmax_shapes: list[tuple[int, ...]] = []

    def _forbid_forward(*args: object, **kwargs: object) -> object:
        nonlocal forward_calls
        forward_calls += 1
        return orig_forward(*args, **kwargs)  # type: ignore[arg-type]

    def _spy_softmax(inp: torch.Tensor, dim: int, *args: object, **kwargs: object) -> torch.Tensor:
        softmax_shapes.append(tuple(inp.shape))
        return orig_softmax(inp, dim, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(model.psf_decoder, "forward", _forbid_forward)
    monkeypatch.setattr(torch, "softmax", _spy_softmax)
    full_res = extract_psf_query_sliced_attention(model.psf_decoder, memory, all_queries)
    sel_idx = [0, 2, 4]
    sliced_res = extract_psf_query_sliced_attention(model.psf_decoder, memory, all_queries[:, sel_idx])
    monkeypatch.setattr(model.psf_decoder, "forward", orig_forward)
    monkeypatch.setattr(torch, "softmax", orig_softmax)

    assert forward_calls == 0
    assert not any(sh[-2:] == (n_all, n_all) for sh in softmax_shapes)

    with torch.inference_mode():
        ref_psf = model.psf_decoder(memory, all_queries[:, sel_idx]).float()
        ref_on_phase = model.decode_phase(memory).float()

    assert sliced_res["weights"].dtype == torch.float32
    assert sliced_res["weights"].shape[:4] == (1, 3, cfg.heads, len(sel_idx))
    torch.testing.assert_close(
        sliced_res["weights"].sum(dim=-1),
        torch.ones_like(sliced_res["weights"].sum(dim=-1)),
        rtol=0.0,
        atol=1e-6,
    )
    torch.testing.assert_close(
        sliced_res["weights"],
        full_res["weights"][:, :, :, sel_idx, :],
        rtol=1e-5,
        atol=1e-6,
    )
    # Paired (0, 0, 1250) and (0, 0, 2200) share identical field cross-attention weights.
    torch.testing.assert_close(
        full_res["weights"][:, :, :, 0, :],
        full_res["weights"][:, :, :, 1, :],
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(sliced_res["psf"], ref_psf, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(sliced_res["coherent_phase"][:, 0].float(), ref_on_phase, rtol=1e-5, atol=1e-6)
    gauge_sum = sliced_res["spot_fraction"] + sliced_res["dm_fraction"] + sliced_res["context_fraction"]
    torch.testing.assert_close(gauge_sum, torch.ones_like(gauge_sum), rtol=0.0, atol=1e-6)
    assert (sliced_res["d_sigma2"] >= 0.0).all()

    # 2. (0, 0) spatial pupil query-sliced phase attention when phase_decoder is None (N_sel <= 8).
    tiles_chosen = [0, 3, 5, 10, 12, 15]
    phase_softmax_shapes: list[tuple[int, ...]] = []

    def _spy_phase_softmax(inp: torch.Tensor, dim: int, *args: object, **kwargs: object) -> torch.Tensor:
        phase_softmax_shapes.append(tuple(inp.shape))
        return orig_softmax(inp, dim, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(torch, "softmax", _spy_phase_softmax)
    ph_sliced = extract_phase_query_sliced_attention(
        model.phase_decoder,
        memory,
        tile_indices=tiles_chosen,
        psf_decoder=model.psf_decoder,
    )
    monkeypatch.setattr(torch, "softmax", orig_softmax)

    assert not any(sh[-2:] == (n_all, n_all) for sh in phase_softmax_shapes)
    assert all(sh[-2] == len(tiles_chosen) for sh in phase_softmax_shapes)
    assert ph_sliced["weights"].dtype == torch.float32
    assert ph_sliced["subaperture_weights"].dtype == torch.float32
    torch.testing.assert_close(
        ph_sliced["weights"].sum(dim=-1),
        torch.ones_like(ph_sliced["weights"].sum(dim=-1)),
        rtol=0.0,
        atol=1e-6,
    )
    torch.testing.assert_close(
        ph_sliced["subaperture_weights"].sum(dim=-1),
        torch.ones_like(ph_sliced["subaperture_weights"].sum(dim=-1)),
        rtol=0.0,
        atol=1e-6,
    )

    # Dense reference across all G_q^2 + 1 on-axis tokens for exact row & latent parity.
    u_dec = model.psf_decoder
    zero_xy = torch.zeros((1, 1, 2), dtype=torch.float32, device=device)
    with torch.inference_mode():
        q_all = (
            u_dec._build_field_query_tokens(zero_xy, memory.subapertures.dtype)
            .float()
            .unsqueeze(1)
            .expand(1, 3, 1, u_dec.tokens_per_field, -1)
            .reshape(3, u_dec.tokens_per_field, -1)
        )
        q_coords_all = u_dec._query_rope_coords(1, device)
        b_kv = u_dec._project_block_kv(memory)
        for blk, (kr, vh) in zip(u_dec.blocks[:-1], b_kv[:-1], strict=True):
            q_all = blk.forward_with_kv(q_all, kr, vh, q_coords_all)
        lb = u_dec.blocks[-1]
        kr_l, _vh_l = b_kv[-1]
        qn = _apply_rms_norm(lb.norm_q, q_all)
        qp = _apply_rms_norm(lb.cross.q_norm, lb.cross._reshape_heads(lb.cross.q_proj(qn)))
        qr = lb.cross._apply_2d_rope(qp, q_coords_all).float()
        dense_weights = torch.softmax(
            torch.matmul(qr, kr_l.float().transpose(-2, -1)) / math.sqrt(float(lb.cross.head_dim)),
            dim=-1,
        )
        ref_spatial, _ = u_dec.decode_field_latents(memory, zero_xy)
        ref_patches = u_dec.patch_head(ref_spatial[0, :, 0]).float().reshape(
            3, u_dec.num_spatial_tokens, u_dec.patch_h, u_dec.patch_w
        )

    torch.testing.assert_close(
        ph_sliced["weights"],
        dense_weights[:, :, tiles_chosen, :],
        rtol=1e-5,
        atol=1e-6,
    )
    torch.testing.assert_close(
        ph_sliced["spatial_tokens"],
        ref_spatial[0, :, 0, tiles_chosen, :].float(),
        rtol=1e-5,
        atol=1e-6,
    )
    torch.testing.assert_close(
        ph_sliced["tile_phase"],
        ref_patches[:, tiles_chosen],
        rtol=1e-5,
        atol=1e-6,
    )

    with pytest.raises(ValueError, match="N_sel"):
        extract_phase_query_sliced_attention(
            model.phase_decoder,
            memory,
            tile_indices=list(range(9)),  # 9 > 8
            psf_decoder=model.psf_decoder,
        )


def test_psfr_probes_unified_otf_primary_and_secondary_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify psfr probes with unified_otf as --checkpoint and --veran-otf-checkpoint plus bidirectional key parity."""
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", None)

    pupil = np.zeros((32, 32), dtype=np.float32)
    pupil[4:28, 4:28] = 1.0
    exp_w0 = _write_mini_exposure(tmp_path / "exp_u_w0", pupil, seed=301, run_id="r_u", window_index=0)
    exp_w1 = _write_mini_exposure(tmp_path / "exp_u_w1", pupil, seed=302, run_id="r_u", window_index=1)
    del exp_w1
    val_csv = tmp_path / "val_u.csv"
    val_csv.write_text("exposure_dir\nexp_u_w0\nexp_u_w1\n", encoding="utf-8")

    common_cfg = {
        "frame_size": 28,
        "patch_grid": 4,
        "modes": 16,
        "command_tokens": 2,
        "dim": 16,
        "decoder_dim": 16,
        "heads": 2,
        "encoder_pairs": 2,
        "phase_depth": 1,
        "frame_chunk": 2,
        "stamp": 32,
        "fft_size": 128,
        "ref_nm": 1250.0,
        "field_radius_arcsec": 10.5,
        "encoder_attention": "interleaved",
        "psf_depth": 1,
        "psf_use_commands": True,
    }
    soft_cfg_dict = dict(common_cfg, psf_head="pixel_softmax")
    soft_mod = PSFReconstructionTransformer(pupil, ExposureConfig(**soft_cfg_dict))
    ckpt_soft = tmp_path / "soft.pt"
    torch.save(
        {
            "epoch": 1,
            "global_step": 2,
            "schedule": {"mode": "wsd", "lr": 2e-4, "warmup_fraction": 0.25, "cooldown_fraction": 0.25, "total_updates": 2},
            "settings": {
                "objective": "supervised-v1",
                "config": soft_cfg_dict,
                "psf_head": "pixel_softmax",
                "cadence_s": 0.002,
                "command_delay_steps": 1,
                "command_mode": "real",
                "telemetry_features": {},
            },
            "model": soft_mod.state_dict(),
        },
        ckpt_soft,
    )

    uni_cfg_dict = dict(
        common_cfg,
        psf_head="unified_otf",
        coherent_fourier_max_cycles=8,
        uncert_polar_rings=5,
    )
    uni_mod = PSFReconstructionTransformer(pupil, ExposureConfig(**uni_cfg_dict))
    assert uni_mod.phase_decoder is None
    ckpt_uni = tmp_path / "unified_otf.pt"
    torch.save(
        {
            "epoch": 1,
            "global_step": 2,
            "schedule": {"mode": "wsd", "lr": 2e-4, "warmup_fraction": 0.25, "cooldown_fraction": 0.25, "total_updates": 2},
            "settings": {
                "objective": "supervised-v1",
                "config": uni_cfg_dict,
                "psf_head": "unified_otf",
                "cadence_s": 0.002,
                "command_delay_steps": 1,
                "command_mode": "real",
                "telemetry_features": {},
            },
            "model": uni_mod.state_dict(),
        },
        ckpt_uni,
    )

    # 1. unified_otf as primary --checkpoint (phase_decoder is None, zero redundant decode_phase pass).
    decode_phase_calls = 0
    orig_decode_phase = PSFReconstructionTransformer.decode_phase

    def _spy_decode_phase(self: PSFReconstructionTransformer, *args: object, **kwargs: object) -> torch.Tensor:
        nonlocal decode_phase_calls
        decode_phase_calls += 1
        return orig_decode_phase(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(PSFReconstructionTransformer, "decode_phase", _spy_decode_phase)
    uni_bundle = tmp_path / "uni_primary_bundle"
    assert (
        cli_main(
            [
                "psfr",
                "probes",
                "--checkpoint",
                str(ckpt_uni),
                "--manifest",
                str(val_csv),
                "--output-dir",
                str(uni_bundle),
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    monkeypatch.setattr(PSFReconstructionTransformer, "decode_phase", orig_decode_phase)
    assert decode_phase_calls == 0

    m_uni = json.loads((uni_bundle / "bundle_manifest.json").read_text(encoding="utf-8"))
    assert m_uni["total_bytes"] < MAX_PROBE_BUNDLE_BYTES
    assert m_uni["available_ablations"]["veran_otf_checkpoint"] is True

    with np.load(uni_bundle / "fig01_exposure.npz", allow_pickle=False) as f01:
        assert f01["stack_psf_true_on_axis_j"].dtype == np.float32
        assert f01["stack_psf_pred_on_axis_j"].dtype == np.float32
        assert f01["phase_query_sliced_attn"].dtype == np.float32
        q_tiles = f01["phase_query_tile_indices"]
        p_ids = set(f01["phase_patch_ids"].tolist())
        assert 1 <= len(q_tiles) <= 8
        assert set(q_tiles.tolist()) <= p_ids
        np.testing.assert_allclose(f01["phase_query_sliced_attn"].astype(np.float64).sum(axis=-1), 1.0, atol=1e-5)

    with np.load(uni_bundle / "fig04_query_raycast.npz", allow_pickle=False) as f04:
        assert f04["walk_psf_pred"].dtype == np.float32
        assert f04["grid_psf_crop64"].dtype == np.float32
        walk_q = f04["walk_queries"]
        n_fov = int(f04["walk_fov_count"])
        chroma_j_idx = next(
            i
            for i in range(n_fov, len(walk_q))
            if abs(float(walk_q[i, 0])) <= 1e-5
            and abs(float(walk_q[i, 1])) <= 1e-5
            and abs(float(walk_q[i, 2]) - 1250.0) <= 5.0
        )
        np.testing.assert_allclose(f04["walk_psf_pred"][0], f04["walk_psf_pred"][chroma_j_idx], rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(f04["walk_psf_true"][0], f04["walk_psf_true"][chroma_j_idx], rtol=1e-4, atol=1e-5)

    with np.load(uni_bundle / "fig08_polychromatic.npz", allow_pickle=False) as f08:
        assert str(f08["primary_psf_head"]) == "unified_otf"
        assert bool(f08["has_veran_otf"]) is True
        assert bool(f08["has_head_comparison"]) is False
        assert np.isfinite(f08["psf_veran_bb"]).all()
        assert np.isfinite(f08["otf_rcoh_mag"]).all()
        assert np.isfinite(f08["otf_runcert"]).all()
        assert (f08["lag_d_sigma2_radial"] >= 0.0).all()

    with pytest.MonkeyPatch.context() as spy_mp:
        exp_u, hard_u, soft_u = _render_with_npz_key_spy(
            uni_bundle, tmp_path / "uni_figs", tmp_path / "uni_comp", spy_mp
        )
    _assert_bidirectional_npz_key_parity(uni_bundle, exp_u, hard_u, soft_u)
    _assert_strict_companion_json(tmp_path / "uni_comp")

    # 2. pixel_softmax primary + unified_otf as --veran-otf-checkpoint succeeds; unified_otf + pixel_softmax rejects.
    cmp_bundle = tmp_path / "soft_plus_uni_bundle"
    assert (
        cli_main(
            [
                "psfr",
                "probes",
                "--checkpoint",
                str(ckpt_soft),
                "--exposure-dir",
                str(exp_w0),
                "--veran-otf-checkpoint",
                str(ckpt_uni),
                "--output-dir",
                str(cmp_bundle),
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    with np.load(cmp_bundle / "fig08_polychromatic.npz", allow_pickle=False) as f08_cmp:
        assert str(f08_cmp["primary_psf_head"]) == "pixel_softmax"
        assert bool(f08_cmp["has_veran_otf"]) is True
        assert bool(f08_cmp["has_head_comparison"]) is True
        assert np.isfinite(f08_cmp["psf_veran_bb"]).all()
        assert np.isfinite(f08_cmp["otf_rcoh_mag"]).all()

    with pytest.raises(ValueError, match="must use psf_head='veran_otf' or 'unified_otf'"):
        cli_main(
            [
                "psfr",
                "probes",
                "--checkpoint",
                str(ckpt_uni),
                "--exposure-dir",
                str(exp_w0),
                "--veran-otf-checkpoint",
                str(ckpt_soft),
                "--output-dir",
                str(tmp_path / "bad_veran_out"),
                "--device",
                "cpu",
            ]
        )
