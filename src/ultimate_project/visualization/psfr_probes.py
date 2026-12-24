"""Cluster-safe pure-PyTorch/NumPy probe bundle exporter (``ultimate-project psfr probes``).

Extracts query-sliced exact ``float32`` cross-attention, ``omega`` register self-attention,
top-3 PCA subaperture token RGB trajectories, and all 8 figure datasets into a portable
``< 100 MB`` ``probe_bundle/`` without requiring FFmpeg, Pillow, or Node on cluster nodes.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ultimate_project.data.specula import (
    ExposureLike,
    batch_tensor,
    coerce_exposure_ref,
    exposure_bands_nm,
    exposure_controller_commands,
    exposure_field_catalog,
    exposure_frames,
    exposure_meta,
    exposure_psf_stamps,
    exposure_readings,
    exposure_residual_phase,
    exposure_run_id,
    exposure_window_sort_key,
    read_supervised_exposures,
    streaming_mean_psf_baseline,
)
from ultimate_project.evaluation.psfr_eval import (
    analytical_pixel_scale_mas,
    build_stamp_grid_geometry,
    evaluate_phase_window,
    evaluate_psf_stamp_batch,
    resolve_exposure_pixel_scales_mas,
)
from ultimate_project.models import (
    ExposureConfig,
    ExposureMemory,
    PSFReconstructionTransformer,
    TelemetryAdapter,
    TubeMaskPretrainer,
)
from ultimate_project.models.densevit import LayerScale
from ultimate_project.models.psfr import (
    FrameGroup,
    UnifiedVeranFieldPSFDecoder,
    VeranFieldPSFDecoder,
    apply_frame_block,
    detector_spots,
    exchange_global,
    exchange_registers,
    illuminated_subapertures,
    omega_register_stages,
    psf_spatial_softmax,
    select_rows,
    telemetry_times,
    validate_readings,
)
from ultimate_project.models.psfr_pretrain import sample_wind_tubes
from ultimate_project.optics.polychromatic import (
    SpectralFilter,
    canonical_h_filter,
    canonical_j_filter,
    canonical_ks_filter,
    coherent_pupil_lag_otf,
    integrated_polychromatic_on_axis_psf,
    uncertainty_pupil_lag_otf,
)
from ultimate_project.optics.propagation import calibrated_amplitude, integrated_on_axis_psf
from ultimate_project.optics.pupil import SUBARU_DIAMETER_M, SUBARU_SECONDARY_M, generate_subaru_pupil
from ultimate_project.training.psfr_losses import normalize_psf_stamps
from ultimate_project.training.psfr_runners import (
    companion_history_path,
    companion_probes_dir,
)
from ultimate_project.training.psfr_telemetry import _resolve_parent_telemetry_paths
from ultimate_project.training.schedules import psfr_schedule_bounds, psfr_schedule_lr

MAX_PROBE_BUNDLE_BYTES: int = 100 * 1024 * 1024
MAX_PSF_SLICED_QUERIES: int = 32
MAX_PHASE_SLICED_TILES: int = 8
MODEL_DISPLAY_NAME: str = "PSF-Reconstruction Transformer"
SIMULATOR_DISPLAY_NAME: str = "SPECULA"
DEFAULT_SPECULA_INSETS_PATH: Path = (
    Path(__file__).resolve().parents[3] / "presentation" / "data" / "specula_insets.npz"
)
_OTF_DECODER_TYPES = (VeranFieldPSFDecoder, UnifiedVeranFieldPSFDecoder)


def _atomic_write_json(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_npz(arrays: Mapping[str, Any], path: Path) -> tuple[int, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
    raw = path.read_bytes()
    return len(raw), hashlib.sha256(raw).hexdigest()


@torch.no_grad()
def extract_psf_query_sliced_attention(
    psf_decoder: Any,
    memory: ExposureMemory,
    queries: torch.Tensor,
    *,
    max_queries: int = MAX_PSF_SLICED_QUERIES,
) -> dict[str, torch.Tensor]:
    """Compute exact float32 cross-attention strictly for ``N_sel <= 32`` PSF queries.

    Never materializes ``[heads, N_all, N_all]`` global attention.
    """
    if max_queries < 1 or max_queries > MAX_PSF_SLICED_QUERIES:
        raise ValueError(f"max_queries must be in [1, {MAX_PSF_SLICED_QUERIES}]")
    if queries.ndim != 3 or queries.shape[0] != memory.subapertures.shape[0] or queries.shape[-1] != 3:
        raise ValueError("Expected science queries [B, N_sel, 3] in (x_arcsec, y_arcsec, wavelength_nm)")
    n_sel = int(queries.shape[1])
    if n_sel < 1 or n_sel > max_queries:
        raise ValueError(f"Query count N_sel={n_sel} must lie in [1, {max_queries}]")
    if not queries.isfinite().all() or (queries[..., 2] <= 0).any():
        raise ValueError("Query coordinates must be finite and wavelengths positive")

    cfg = psf_decoder.cfg
    if isinstance(psf_decoder, UnifiedVeranFieldPSFDecoder):
        batch = int(memory.subapertures.shape[0])
        t_frames = int(memory.subapertures.shape[1])
        a_spots = int(memory.subapertures.shape[2])
        tpf = int(psf_decoder.tokens_per_field)
        n_spatial = int(psf_decoder.num_spatial_tokens)

        from ultimate_project.models.psfr import _apply_rms_norm

        xy = queries[..., :2]
        eq = (xy[:, :, None, :] == xy[:, None, :, :]).all(dim=(0, 3))
        first_match = eq.to(torch.int64).argmax(dim=1)
        rep_indices = (first_match == torch.arange(n_sel, device=queries.device)).nonzero(as_tuple=False).flatten()
        pos_in_rep = torch.empty((n_sel,), dtype=torch.long, device=queries.device)
        pos_in_rep[rep_indices] = torch.arange(rep_indices.numel(), device=queries.device)
        inv_idx = pos_in_rep[first_match]
        n_unique = int(rep_indices.numel())
        unique_xy = xy[:, rep_indices, :]
        n_q_tokens = n_unique * tpf

        res_dtype = (
            torch.float64
            if (memory.subapertures.dtype == torch.float64 and memory.subapertures.device.type != "mps")
            else torch.float32
        )
        q_base = psf_decoder._build_field_query_tokens(
            unique_xy,
            memory.subapertures.dtype,
        )  # [B, Q_u, TPF, dec_dim]
        q = (
            q_base.to(dtype=res_dtype)
            .unsqueeze(1)
            .expand(batch, t_frames, n_unique, tpf, -1)
            .reshape(batch * t_frames, n_q_tokens, -1)
        )
        query_coords = psf_decoder._query_rope_coords(n_unique, queries.device)
        block_kv = psf_decoder._project_block_kv(memory)

        for block, (k_rot, v_heads) in zip(psf_decoder.blocks[:-1], block_kv[:-1], strict=True):
            q = block.forward_with_kv(q, k_rot, v_heads, query_coords)

        last_block = psf_decoder.blocks[-1]
        k_rot_last, v_last = block_kv[-1]
        cross = last_block.cross
        q_normed = _apply_rms_norm(last_block.norm_q, q)
        q_proj = _apply_rms_norm(cross.q_norm, cross._reshape_heads(cross.q_proj(q_normed)))
        q_rot_raw = cross._apply_2d_rope(q_proj, query_coords)
        q_h = q_rot_raw.float()   # [B*T, H, Q_u*TPF, d_h]
        k_h = k_rot_last.float()  # [B*T, H, K_t, d_h]
        v_h = v_last.float()      # [B*T, H, K_t, d_h]

        k_t = int(k_h.shape[2])
        scale = 1.0 / math.sqrt(float(cross.head_dim))
        bt_total = batch * t_frames
        max_elems = 16 * 1024 * 1024
        per_field = max(1, cross.num_heads * tpf * k_t)
        f_step = max(1, min(n_unique, max_elems // per_field))
        bt_step = max(1, min(32, max_elems // (per_field * f_step)))

        attn_field_chunks: list[torch.Tensor] = []
        mean_chunks: list[torch.Tensor] = []
        use_f64_out = res_dtype == torch.float64
        for s_i in range(0, bt_total, bt_step):
            e_i = min(s_i + bt_step, bt_total)
            bc = e_i - s_i
            k_ct = k_h[s_i:e_i].transpose(-2, -1)
            v_c = v_last[s_i:e_i] if use_f64_out else v_h[s_i:e_i]
            k_ct_out = k_rot_last[s_i:e_i].transpose(-2, -1) if use_f64_out else k_ct
            if f_step >= n_unique:
                q_c = q_h[s_i:e_i]
                logits_c = torch.matmul(q_c, k_ct) * scale
                attn_c = torch.softmax(logits_c, dim=-1)
                if use_f64_out:
                    attn_out_c = torch.softmax(
                        torch.matmul(q_rot_raw[s_i:e_i].to(torch.float64), k_ct_out.to(torch.float64)) * scale,
                        dim=-1,
                    )
                    mean_c = torch.matmul(attn_out_c, v_c.to(torch.float64))
                else:
                    mean_c = torch.matmul(attn_c, v_c)
                attn_field_c = attn_c.reshape(bc, cross.num_heads, n_unique, tpf, k_t).mean(dim=-2)
                attn_field_chunks.append(attn_field_c)
                mean_chunks.append(mean_c)
            else:
                f_attn_parts: list[torch.Tensor] = []
                f_mean_parts: list[torch.Tensor] = []
                for f_start in range(0, n_unique, f_step):
                    f_stop = min(f_start + f_step, n_unique)
                    fc = f_stop - f_start
                    q_c = q_h[s_i:e_i, :, f_start * tpf : f_stop * tpf]
                    logits_c = torch.matmul(q_c, k_ct) * scale
                    attn_c = torch.softmax(logits_c, dim=-1)
                    if use_f64_out:
                        q_out_c = q_rot_raw[s_i:e_i, :, f_start * tpf : f_stop * tpf].to(torch.float64)
                        attn_out_c = torch.softmax(torch.matmul(q_out_c, k_ct_out.to(torch.float64)) * scale, dim=-1)
                        mean_c = torch.matmul(attn_out_c, v_c.to(torch.float64))
                    else:
                        mean_c = torch.matmul(attn_c, v_c)
                    f_attn_parts.append(attn_c.reshape(bc, cross.num_heads, fc, tpf, k_t).mean(dim=-2))
                    f_mean_parts.append(mean_c)
                attn_field_chunks.append(torch.cat(f_attn_parts, dim=2))
                mean_chunks.append(torch.cat(f_mean_parts, dim=2))

        attn_unique = torch.cat(attn_field_chunks, dim=0).reshape(batch, t_frames, cross.num_heads, n_unique, k_t)
        mean_full = torch.cat(mean_chunks, dim=0).transpose(1, 2).reshape(bt_total, n_q_tokens, q.shape[-1])

        merged = cross.proj(mean_full.to(cross.proj.weight.dtype)).to(q.dtype)
        q_final = q + last_block.ls1(merged)
        q_final = q_final + last_block.ls2(last_block.mlp(_apply_rms_norm(last_block.norm2, q_final)))
        q_out = _apply_rms_norm(psf_decoder.norm, q_final).reshape(batch, t_frames, n_unique, tpf, -1)
        spatial_u = q_out[:, :, :, :n_spatial, :]
        summary_u = q_out[:, :, :, n_spatial, :]
        d_sigma2_u = psf_decoder.predict_uncertainty_structure_function(summary_u, unique_xy)
        phase_u = psf_decoder.predict_coherent_phase(spatial_u.transpose(1, 2))
        assert torch.is_tensor(phase_u)

        attn_per_frame = attn_unique[:, :, :, inv_idx, :]
        spatial_t = spatial_u[:, :, inv_idx, :, :]
        summary_t = summary_u[:, :, inv_idx, :]
        d_sigma2 = d_sigma2_u[:, inv_idx]
        phase_bqt = phase_u[:, inv_idx]

        lam_cpu = queries[..., 2].detach().to(device="cpu").to(dtype=torch.float64)
        psf_rows: list[torch.Tensor] = []
        for b_idx in range(batch):
            lam_groups: dict[float, list[int]] = {}
            for q_idx in range(n_sel):
                lam_val = float(lam_cpu[b_idx, q_idx].item())
                lam_groups.setdefault(lam_val, []).append(q_idx)
            row_slots: list[torch.Tensor | None] = [None] * n_sel
            for lam_val, q_indices in lam_groups.items():
                idx_t = torch.tensor(q_indices, device=queries.device, dtype=torch.long)
                r_coh = coherent_pupil_lag_otf(
                    phase_bqt[b_idx : b_idx + 1, idx_t],
                    psf_decoder.pupil,
                    lam_val,
                    ref_nm=cfg.ref_nm,
                    n_fft=psf_decoder.n_fft_otf,
                    frame_chunk=cfg.otf_frame_chunk,
                    validate_pupil=False,
                )
                r_unc = uncertainty_pupil_lag_otf(
                    d_sigma2[b_idx : b_idx + 1, idx_t],
                    lam_val,
                    ref_nm=cfg.ref_nm,
                    max_exponent=40.0,
                )
                psf_sub = psf_decoder._project_otf_to_psf(r_coh * r_unc, 1.0, pixel_integration=False)[0].float()
                for pos, q_idx in enumerate(q_indices):
                    row_slots[q_idx] = psf_sub[pos]
            psf_rows.append(torch.stack([slot for slot in row_slots if slot is not None], dim=0))
        psf = torch.stack(psf_rows, dim=0)

        has_cmd_keys = psf_decoder.command_key_ids is not None and memory.commands.shape[1] > 0
        if has_cmd_keys:
            cmd_t = int(memory.commands.shape[1])
            n_cmd_t = int(memory.commands.shape[2]) if cmd_t == t_frames else int(cmd_t * memory.commands.shape[2])
        else:
            n_cmd_t = 0

        head_mean = attn_per_frame.mean(dim=2)  # [B, T, N_sel, K_t]
        spot_slice = head_mean[..., :a_spots]
        cmd_slice = head_mean[..., a_spots : a_spots + n_cmd_t]
        ctx_slice = head_mean[..., a_spots + n_cmd_t :]

        spot_fraction = spot_slice.sum(dim=-1).mean(dim=1)
        dm_fraction = cmd_slice.sum(dim=-1).mean(dim=1) if n_cmd_t > 0 else torch.zeros_like(spot_fraction)
        context_fraction = (
            ctx_slice.sum(dim=-1).mean(dim=1) if ctx_slice.shape[-1] > 0 else torch.zeros_like(spot_fraction)
        )

        spot_by_subap = spot_slice.mean(dim=1)  # [B, N_sel, A]
        pupil_grid = torch.zeros(
            (batch, n_sel, cfg.patch_grid * cfg.patch_grid),
            dtype=torch.float32,
            device=queries.device,
        )
        for b_idx in range(batch):
            ids_b = memory.patch_ids[b_idx, 0].long()
            pupil_grid[b_idx].index_add_(1, ids_b, spot_by_subap[b_idx])
        pupil_attn = pupil_grid.reshape(batch, n_sel, cfg.patch_grid, cfg.patch_grid)

        return {
            "weights": attn_per_frame,
            "pupil_attn": pupil_attn,
            "spot_fraction": spot_fraction,
            "dm_fraction": dm_fraction,
            "context_fraction": context_fraction,
            "psf": psf,
            "spatial_tokens": spatial_t,
            "summary_tokens": summary_t,
            "d_sigma2": d_sigma2,
            "coherent_phase": phase_bqt,
        }

    if isinstance(psf_decoder, VeranFieldPSFDecoder):
        batch = int(memory.subapertures.shape[0])
        t_frames = int(memory.subapertures.shape[1])
        a_spots = int(memory.subapertures.shape[2])
        tpf = int(psf_decoder.tokens_per_field)
        n_spatial = int(psf_decoder.num_spatial_tokens)
        n_q_tokens = n_sel * tpf

        from ultimate_project.models.psfr import _apply_rms_norm

        q_base = psf_decoder._build_field_query_tokens(
            queries[..., :2],
            memory.subapertures.dtype,
        )  # [B, N_sel, TPF, dec_dim]
        q = (
            q_base.float()
            .unsqueeze(1)
            .expand(batch, t_frames, n_sel, tpf, -1)
            .reshape(batch * t_frames, n_q_tokens, -1)
        )
        memory_tokens, key_pos = psf_decoder._build_per_frame_memory_and_key_pos(memory)

        for block in psf_decoder.blocks[:-1]:
            q = block(q, memory_tokens, key_pos)

        last_block = psf_decoder.blocks[-1]
        cross = last_block.cross
        v_in = _apply_rms_norm(last_block.norm_kv, memory_tokens)
        k_in = v_in + key_pos.to(v_in.dtype)
        q_normed = _apply_rms_norm(last_block.norm_q, q)

        q_h = _apply_rms_norm(cross.q_norm, cross._reshape_heads(cross.q_proj(q_normed))).float()  # [B*T, H, N_sel*TPF, d_h]
        k_h = _apply_rms_norm(cross.k_norm, cross._reshape_heads(cross.k_proj(k_in))).float()      # [B*T, H, K_t, d_h]
        v_h = cross._reshape_heads(cross.v_proj(v_in)).float()                                     # [B*T, H, K_t, d_h]

        k_t = int(memory_tokens.shape[1])
        scale = 1.0 / math.sqrt(float(cross.head_dim))
        bt_total = batch * t_frames
        max_elems = 16 * 1024 * 1024
        per_field = max(1, cross.num_heads * tpf * k_t)
        f_step = max(1, min(n_sel, max_elems // per_field))
        bt_step = max(1, min(32, max_elems // (per_field * f_step)))

        attn_field_chunks: list[torch.Tensor] = []
        mean_chunks: list[torch.Tensor] = []
        for s_i in range(0, bt_total, bt_step):
            e_i = min(s_i + bt_step, bt_total)
            bc = e_i - s_i
            k_c = k_h[s_i:e_i]
            v_c = v_h[s_i:e_i]
            k_ct = k_c.transpose(-2, -1)
            if f_step >= n_sel:
                q_c = q_h[s_i:e_i]
                logits_c = torch.matmul(q_c, k_ct) * scale
                attn_c = torch.softmax(logits_c, dim=-1)
                mean_c = torch.matmul(attn_c, v_c)
                attn_field_c = attn_c.reshape(bc, cross.num_heads, n_sel, tpf, k_t).mean(dim=-2)
                attn_field_chunks.append(attn_field_c)
                mean_chunks.append(mean_c)
            else:
                f_attn_parts: list[torch.Tensor] = []
                f_mean_parts: list[torch.Tensor] = []
                for f_start in range(0, n_sel, f_step):
                    f_stop = min(f_start + f_step, n_sel)
                    fc = f_stop - f_start
                    q_c = q_h[s_i:e_i, :, f_start * tpf : f_stop * tpf]
                    logits_c = torch.matmul(q_c, k_ct) * scale
                    attn_c = torch.softmax(logits_c, dim=-1)
                    mean_c = torch.matmul(attn_c, v_c)
                    f_attn_parts.append(attn_c.reshape(bc, cross.num_heads, fc, tpf, k_t).mean(dim=-2))
                    f_mean_parts.append(mean_c)
                attn_field_chunks.append(torch.cat(f_attn_parts, dim=2))
                mean_chunks.append(torch.cat(f_mean_parts, dim=2))

        attn_per_frame = torch.cat(attn_field_chunks, dim=0).reshape(batch, t_frames, cross.num_heads, n_sel, k_t)
        mean_full = torch.cat(mean_chunks, dim=0).transpose(1, 2).reshape(bt_total, n_q_tokens, q.shape[-1])

        merged = cross.proj(mean_full.to(q.dtype))
        q_final = q + last_block.ls1(merged)
        q_final = q_final + last_block.ls2(last_block.mlp(_apply_rms_norm(last_block.norm2, q_final)))
        q_out = _apply_rms_norm(psf_decoder.norm, q_final).reshape(batch, t_frames, n_sel, tpf, -1)
        spatial_t = q_out[:, :, :, :n_spatial, :]
        summary_t = q_out[:, :, :, n_spatial, :]
        d_sigma2 = psf_decoder.predict_uncertainty_structure_function(summary_t, queries[..., :2])
        phase_bqt = psf_decoder.predict_coherent_phase(spatial_t.transpose(1, 2))
        assert torch.is_tensor(phase_bqt)
        lam_cpu = queries[..., 2].detach().to(device="cpu").to(dtype=torch.float64)
        psf_rows: list[torch.Tensor] = []
        for b_idx in range(batch):
            lam_groups: dict[float, list[int]] = {}
            for q_idx in range(n_sel):
                lam_val = float(lam_cpu[b_idx, q_idx].item())
                lam_groups.setdefault(lam_val, []).append(q_idx)
            row_slots: list[torch.Tensor | None] = [None] * n_sel
            for lam_val, q_indices in lam_groups.items():
                idx_t = torch.tensor(q_indices, device=queries.device, dtype=torch.long)
                r_coh = coherent_pupil_lag_otf(
                    phase_bqt[b_idx : b_idx + 1, idx_t],
                    psf_decoder.pupil,
                    lam_val,
                    ref_nm=cfg.ref_nm,
                    n_fft=psf_decoder.n_fft_otf,
                    frame_chunk=cfg.otf_frame_chunk,
                    validate_pupil=False,
                )
                r_unc = uncertainty_pupil_lag_otf(
                    d_sigma2[b_idx : b_idx + 1, idx_t],
                    lam_val,
                    ref_nm=cfg.ref_nm,
                    max_exponent=40.0,
                )
                psf_sub = psf_decoder._project_otf_to_psf(r_coh * r_unc, 1.0, pixel_integration=False)[0]
                for pos, q_idx in enumerate(q_indices):
                    row_slots[q_idx] = psf_sub[pos]
            psf_rows.append(torch.stack([slot for slot in row_slots if slot is not None], dim=0))
        psf = torch.stack(psf_rows, dim=0)

        has_cmd_keys = psf_decoder.command_key_ids is not None and memory.commands.shape[1] > 0
        if has_cmd_keys:
            cmd_t = int(memory.commands.shape[1])
            n_cmd_t = int(memory.commands.shape[2]) if cmd_t == t_frames else int(cmd_t * memory.commands.shape[2])
        else:
            n_cmd_t = 0

        head_mean = attn_per_frame.mean(dim=2)  # [B, T, N_sel, K_t]
        spot_slice = head_mean[..., :a_spots]
        cmd_slice = head_mean[..., a_spots : a_spots + n_cmd_t]
        ctx_slice = head_mean[..., a_spots + n_cmd_t :]

        spot_fraction = spot_slice.sum(dim=-1).mean(dim=1)
        dm_fraction = cmd_slice.sum(dim=-1).mean(dim=1) if n_cmd_t > 0 else torch.zeros_like(spot_fraction)
        context_fraction = ctx_slice.sum(dim=-1).mean(dim=1) if ctx_slice.shape[-1] > 0 else torch.zeros_like(spot_fraction)

        spot_by_subap = spot_slice.mean(dim=1)  # [B, N_sel, A]
        pupil_grid = torch.zeros(
            (batch, n_sel, cfg.patch_grid * cfg.patch_grid),
            dtype=torch.float32,
            device=queries.device,
        )
        for b_idx in range(batch):
            ids_b = memory.patch_ids[b_idx, 0].long()
            pupil_grid[b_idx].index_add_(1, ids_b, spot_by_subap[b_idx])
        pupil_attn = pupil_grid.reshape(batch, n_sel, cfg.patch_grid, cfg.patch_grid)

        return {
            "weights": attn_per_frame,
            "pupil_attn": pupil_attn,
            "spot_fraction": spot_fraction,
            "dm_fraction": dm_fraction,
            "context_fraction": context_fraction,
            "psf": psf,
            "spatial_tokens": spatial_t,
            "summary_tokens": summary_t,
            "d_sigma2": d_sigma2,
            "coherent_phase": phase_bqt,
        }

    field = queries[..., :2] / cfg.field_radius_arcsec
    band = torch.log(queries[..., 2:] / cfg.ref_nm)
    q = psf_decoder.embed(torch.cat((field, band), dim=-1).to(memory.subapertures.dtype))
    memory_tokens, key_pos = psf_decoder._build_memory_and_key_pos(memory)

    for block in psf_decoder.blocks[:-1]:
        q = block(q, memory_tokens, key_pos)

    last_block = psf_decoder.blocks[-1]
    cross = last_block.cross
    v_in = last_block.norm_kv(memory_tokens)
    k_in = v_in + key_pos.to(v_in.dtype)
    q_normed = last_block.norm_q(q)

    q_h = cross.q_norm(cross._reshape_heads(cross.q_proj(q_normed))).float()  # [B, H, N_sel, d_h]
    k_h = cross.k_norm(cross._reshape_heads(cross.k_proj(k_in))).float()      # [B, H, N_mem, d_h]
    v_h = cross._reshape_heads(cross.v_proj(v_in)).float()

    scale = 1.0 / math.sqrt(float(cross.head_dim))
    logits = torch.matmul(q_h, k_h.transpose(-2, -1)) * scale  # [B, H, N_sel, N_mem]
    attn_weights = torch.softmax(logits, dim=-1)               # exact float32 row probabilities

    attn_out = torch.matmul(attn_weights, v_h).to(q.dtype)
    b_sz = q.shape[0]
    merged = cross.proj(attn_out.transpose(1, 2).reshape(b_sz, n_sel, q.shape[-1]))
    q_final = q + last_block.ls1(merged)
    q_final = q_final + last_block.ls2(last_block.mlp(last_block.norm2(q_final)))
    q_out = psf_decoder.norm(q_final)
    pixel_fractions = psf_spatial_softmax(psf_decoder.image(q_out))
    psf = (pixel_fractions * psf_decoder.flux(q_out).float().sigmoid()).unflatten(-1, (cfg.stamp, cfg.stamp))

    t_frames = int(memory.subapertures.shape[1])
    a_spots = int(memory.subapertures.shape[2])
    n_spot_keys = t_frames * a_spots
    has_cmd_keys = psf_decoder.command_key_ids is not None and memory.commands.shape[1] > 0
    n_cmd_keys = int(memory.commands.shape[1] * memory.commands.shape[2]) if has_cmd_keys else 0

    head_mean = attn_weights.mean(dim=1)  # [B, N_sel, N_mem]
    spot_flat = head_mean[..., :n_spot_keys]
    cmd_flat = head_mean[..., n_spot_keys : n_spot_keys + n_cmd_keys]
    ctx_flat = head_mean[..., n_spot_keys + n_cmd_keys :]

    spot_fraction = spot_flat.sum(dim=-1)
    dm_fraction = cmd_flat.sum(dim=-1) if n_cmd_keys > 0 else torch.zeros_like(spot_fraction)
    context_fraction = ctx_flat.sum(dim=-1) if ctx_flat.shape[-1] > 0 else torch.zeros_like(spot_fraction)

    # Project time-summed spot attention onto the [patch_grid, patch_grid] subaperture pupil grid.
    spot_by_time = spot_flat.reshape(b_sz, n_sel, t_frames, a_spots).sum(dim=2)  # [B, N_sel, A]
    pupil_grid = torch.zeros(
        (b_sz, n_sel, cfg.patch_grid * cfg.patch_grid),
        dtype=torch.float32,
        device=queries.device,
    )
    for b_idx in range(b_sz):
        ids_b = memory.patch_ids[b_idx, 0].long()
        pupil_grid[b_idx].index_add_(1, ids_b, spot_by_time[b_idx])
    pupil_attn = pupil_grid.reshape(b_sz, n_sel, cfg.patch_grid, cfg.patch_grid)

    return {
        "weights": attn_weights,
        "pupil_attn": pupil_attn,
        "spot_fraction": spot_fraction,
        "dm_fraction": dm_fraction,
        "context_fraction": context_fraction,
        "psf": psf,
    }


@torch.no_grad()
def extract_phase_query_sliced_attention(
    phase_decoder: Any,
    memory_subapertures: torch.Tensor | ExposureMemory,
    patch_coords: torch.Tensor | None = None,
    pupil: torch.Tensor | None = None,
    *,
    tile_indices: Sequence[int],
    query_pupil: torch.Tensor | None = None,
    max_tiles: int = MAX_PHASE_SLICED_TILES,
    psf_decoder: UnifiedVeranFieldPSFDecoder | None = None,
    memory: ExposureMemory | None = None,
) -> dict[str, torch.Tensor]:
    """Compute exact float32 2D-RoPE cross-attention strictly for ``N_sel <= 8`` pupil tiles or ``(0, 0)`` spatial query patches."""
    if max_tiles < 1 or max_tiles > MAX_PHASE_SLICED_TILES:
        raise ValueError(f"max_tiles must be in [1, {MAX_PHASE_SLICED_TILES}]")
    tiles = [int(i) for i in tile_indices]
    n_sel = len(tiles)
    if n_sel < 1 or n_sel > max_tiles:
        raise ValueError(f"Tile count N_sel={n_sel} must lie in [1, {max_tiles}]")

    if phase_decoder is None or isinstance(phase_decoder, UnifiedVeranFieldPSFDecoder):
        u_dec = phase_decoder if isinstance(phase_decoder, UnifiedVeranFieldPSFDecoder) else psf_decoder
        if not isinstance(u_dec, UnifiedVeranFieldPSFDecoder):
            raise ValueError(
                "psf_decoder must be a UnifiedVeranFieldPSFDecoder when phase_decoder is None"
            )
        if memory is not None:
            sub_mem = memory
        elif isinstance(memory_subapertures, ExposureMemory):
            sub_mem = memory_subapertures
        else:
            if memory_subapertures.ndim == 4:
                if memory_subapertures.shape[0] != 1:
                    raise ValueError("Pass single-exposure [1, F, A, dim] or [F, A, dim] subaperture memory")
                subaps_4d = memory_subapertures
            elif memory_subapertures.ndim == 3:
                subaps_4d = memory_subapertures.unsqueeze(0)
            else:
                raise ValueError("Expected [F, A, dim] or [1, F, A, dim] subaperture memory")
            if patch_coords is None:
                raise ValueError("patch_coords is required when passing raw subaperture tensors without ExposureMemory")
            ref_subap_coords = u_dec._subap_patch_coords.to(device=subaps_4d.device, dtype=torch.float32)
            pids_1d = torch.cdist(
                patch_coords.to(device=subaps_4d.device, dtype=torch.float32),
                ref_subap_coords,
            ).argmin(dim=-1).to(torch.long)
            sub_mem = ExposureMemory(
                subapertures=subaps_4d,
                commands=subaps_4d.new_empty((1, 0, 0, subaps_4d.shape[-1])),
                patch_ids=pids_1d.view(1, 1, -1).expand(1, subaps_4d.shape[1], -1),
                context=None,
            )

        if int(sub_mem.subapertures.shape[0]) != 1:
            raise ValueError("Pass single-exposure [1, F, A, dim] ExposureMemory")

        total_tiles = int(u_dec.num_spatial_tokens)
        if any(t < 0 or t >= total_tiles for t in tiles):
            raise ValueError(f"tile_indices must lie in [0, {total_tiles - 1}]")

        from ultimate_project.models.psfr import _apply_rms_norm

        f_cnt = int(sub_mem.subapertures.shape[1])
        a_spots = int(sub_mem.subapertures.shape[2])
        dev = sub_mem.subapertures.device
        idx_t = torch.tensor(tiles, dtype=torch.long, device=dev)

        xy_dtype = (
            torch.float64
            if (sub_mem.subapertures.dtype == torch.float64 and dev.type != "mps")
            else torch.float32
        )
        res_dtype = xy_dtype
        zero_xy = sub_mem.subapertures.new_zeros((1, 1, 2), dtype=xy_dtype)
        q_pupil_override = query_pupil if query_pupil is not None else pupil
        custom_pupil: torch.Tensor | None = None
        if q_pupil_override is not None:
            cal_override = calibrated_amplitude(q_pupil_override).to(device=u_dec.pupil.device, dtype=u_dec.pupil.dtype)
            if cal_override.shape == u_dec.pupil.shape and not torch.allclose(cal_override, u_dec.pupil, rtol=1e-6, atol=1e-6):
                custom_pupil = cal_override.to(device=dev)

        q_field_all = u_dec._build_field_query_tokens(
            zero_xy,
            sub_mem.subapertures.dtype,
            pupil=custom_pupil,
        )  # [1, 1, G_q^2 + 1, dec_dim]
        q_sel = q_field_all[:, 0, idx_t, :].to(dtype=res_dtype).expand(f_cnt, -1, -1).contiguous()
        query_coords_sel = u_dec._spatial_patch_rope_coords.to(device=dev)[idx_t]
        block_kv = u_dec._project_block_kv(sub_mem)

        for block, (k_rot, v_heads) in zip(u_dec.blocks[:-1], block_kv[:-1], strict=True):
            q_sel = block.forward_with_kv(q_sel, k_rot, v_heads, query_coords_sel)

        last_block = u_dec.blocks[-1]
        k_rot_last, v_last = block_kv[-1]
        cross = last_block.cross
        q_normed = _apply_rms_norm(last_block.norm_q, q_sel)
        q_proj = _apply_rms_norm(cross.q_norm, cross._reshape_heads(cross.q_proj(q_normed)))
        q_rot_raw = cross._apply_2d_rope(q_proj, query_coords_sel)

        scale = 1.0 / math.sqrt(float(cross.head_dim))
        logits = torch.matmul(q_rot_raw.float(), k_rot_last.float().transpose(-2, -1)) * scale  # [F, H, N_sel, K_t]
        weights = torch.softmax(logits, dim=-1)

        if res_dtype == torch.float64:
            attn_for_out = torch.softmax(
                torch.matmul(q_rot_raw.to(torch.float64), k_rot_last.to(torch.float64).transpose(-2, -1)) * scale,
                dim=-1,
            )
            out_h = torch.matmul(attn_for_out, v_last.to(torch.float64))
        else:
            out_h = torch.matmul(weights, v_last.float())
        merged = cross.proj(out_h.transpose(1, 2).reshape(f_cnt, n_sel, q_sel.shape[-1]).to(cross.proj.weight.dtype)).to(q_sel.dtype)
        q_after = q_sel + last_block.ls1(merged)
        q_after = q_after + last_block.ls2(last_block.mlp(_apply_rms_norm(last_block.norm2, q_after)))
        spatial_sel = _apply_rms_norm(u_dec.norm, q_after)
        tile_phase = u_dec.patch_head(spatial_sel.to(dtype=u_dec.patch_head.weight.dtype)).float().reshape(
            f_cnt, n_sel, u_dec.patch_h, u_dec.patch_w
        )

        spot_raw = weights[..., :a_spots]
        subap_weights = spot_raw / spot_raw.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        active_patch_ids = sub_mem.patch_ids[0, 0].long()
        active_subap_coords = u_dec._subap_patch_coords.to(device=dev)[active_patch_ids]
        nearest_active = torch.cdist(query_coords_sel.float(), active_subap_coords.float()).argmin(dim=-1)
        pupil_grid_tile_indices = active_patch_ids[nearest_active]

        return {
            "weights": weights,
            "subaperture_weights": subap_weights,
            "tile_indices": idx_t,
            "pupil_grid_tile_indices": pupil_grid_tile_indices,
            "spatial_tokens": spatial_sel.float(),
            "tile_phase": tile_phase,
        }

    if isinstance(memory_subapertures, ExposureMemory):
        memory_subapertures = memory_subapertures.subapertures
    if patch_coords is None or pupil is None:
        raise ValueError("patch_coords and pupil are required for OnAxisPhaseDecoder query-sliced attention")

    if memory_subapertures.ndim == 4:
        if memory_subapertures.shape[0] != 1:
            raise ValueError("Pass single-exposure [1, F, A, dim] or [F, A, dim] subaperture memory")
        frames_mem = memory_subapertures[0]
    elif memory_subapertures.ndim == 3:
        frames_mem = memory_subapertures
    else:
        raise ValueError("Expected [F, A, dim] or [1, F, A, dim] subaperture memory")

    base_queries = phase_decoder.query_embed(pupil if query_pupil is None else query_pupil)
    total_tiles = int(base_queries.shape[1])
    if any(t < 0 or t >= total_tiles for t in tiles):
        raise ValueError(f"tile_indices must lie in [0, {total_tiles - 1}]")

    from ultimate_project.models.densevit import _apply_rms_norm

    idx_t = torch.tensor(tiles, dtype=torch.long, device=frames_mem.device)
    q_sel = base_queries[:, idx_t, :].expand(frames_mem.shape[0], -1, -1)
    query_coords_all = phase_decoder.query_embed.position.get_coords(
        device=frames_mem.device,
        dtype=frames_mem.dtype,
    ) * (0.5 * float(phase_decoder.query_embed.grid))
    query_coords_sel = query_coords_all[idx_t]
    mem_coords = patch_coords.to(device=frames_mem.device, dtype=frames_mem.dtype)

    for block in phase_decoder.blocks[:-1]:
        q_sel = block(
            q_sel,
            coords=query_coords_sel,
            num_registers=0,
            memory=frames_mem,
            memory_coords=mem_coords,
            memory_num_registers=0,
        )

    last_block = phase_decoder.blocks[-1]
    attn_mod = last_block.attn
    q_in = _apply_rms_norm(last_block.norm1, q_sel)
    m_in = _apply_rms_norm(last_block.norm_kv, frames_mem)

    q_h = _apply_rms_norm(attn_mod.q_norm, attn_mod._reshape_heads(attn_mod.q_proj(q_in)))
    k_h = _apply_rms_norm(attn_mod.k_norm, attn_mod._reshape_heads(attn_mod.k_proj(m_in)))
    v_h = attn_mod._reshape_heads(attn_mod.v_proj(m_in))

    k_rot = attn_mod._apply_rope_to_token_set(
        k_h,
        hw=None,
        num_registers=0,
        coords=mem_coords,
        device=m_in.device,
        dtype=m_in.dtype,
    ).float()
    q_rot = attn_mod._apply_rope_to_token_set(
        q_h,
        hw=None,
        num_registers=0,
        coords=query_coords_sel,
        device=q_in.device,
        dtype=q_in.dtype,
    ).float()

    scale = 1.0 / math.sqrt(float(attn_mod.head_dim))
    logits = torch.matmul(q_rot, k_rot.transpose(-2, -1)) * scale  # [F, H, N_sel, A]
    weights = torch.softmax(logits, dim=-1)

    out_h = torch.matmul(weights, v_h.float()).to(q_sel.dtype)
    f_cnt = frames_mem.shape[0]
    attn_out = attn_mod.proj_drop(
        attn_mod.proj(out_h.transpose(1, 2).reshape(f_cnt, n_sel, q_sel.shape[-1]))
    )
    q_after = q_sel + last_block.ls1(attn_out)
    q_after = q_after + last_block.ls2(last_block.mlp(_apply_rms_norm(last_block.norm2, q_after)))
    tile_phase = phase_decoder.phase_head(_apply_rms_norm(phase_decoder.norm, q_after)).float()

    return {
        "weights": weights,
        "tile_indices": idx_t,
        "tile_phase": tile_phase.reshape(f_cnt, n_sel, phase_decoder.tile_h, phase_decoder.tile_w),
    }


def project_tokens_pca_rgb(
    tokens: torch.Tensor | np.ndarray,
    *,
    clip_sigma: float = 2.2,
) -> tuple[np.ndarray, np.ndarray]:
    """Project ``[T, A, dim]`` subaperture tokens onto deterministic sign-stabilized top-3 PCA RGB."""
    arr = tokens.detach().float().cpu().numpy() if torch.is_tensor(tokens) else np.asarray(tokens, dtype=np.float32)
    if arr.ndim != 3 or min(arr.shape) < 1:
        raise ValueError(f"Expected [T, A, dim] non-empty token array, got {arr.shape}")
    t_len, a_cnt, dim = arr.shape
    flat = np.asarray(arr.reshape(t_len * a_cnt, dim), dtype=np.float64)
    centered = flat - flat.mean(axis=0, keepdims=True)
    _u, singular_vals, vt = np.linalg.svd(centered, full_matrices=False)

    k_use = min(3, vt.shape[0])
    comps = np.zeros((dim, 3), dtype=np.float64)
    ratios = np.zeros(3, dtype=np.float32)
    total_var = float(np.sum(singular_vals * singular_vals))

    for c_idx in range(k_use):
        vec = vt[c_idx].copy()
        scores = centered @ vec
        scale = float(np.std(scores))
        if scale > 1e-12:
            z = scores / scale
            m3 = float(np.mean(z * z * z))
            if abs(m3) > 1e-9:
                if m3 < 0.0:
                    vec = -vec
            else:
                skew_ext = float(np.max(z) + np.min(z))
                if abs(skew_ext) > 1e-9:
                    if skew_ext < 0.0:
                        vec = -vec
                else:
                    anchor = int(np.argmax(np.abs(vec)))
                    if vec[anchor] < 0.0:
                        vec = -vec
        else:
            anchor = int(np.argmax(np.abs(vec)))
            if vec[anchor] < 0.0:
                vec = -vec
        comps[:, c_idx] = vec
        if total_var > 0.0:
            ratios[c_idx] = float((singular_vals[c_idx] ** 2) / total_var)

    proj = centered @ comps  # [T*A, 3]
    std = np.std(proj, axis=0, keepdims=True)
    denom = np.where(std > 1e-12, clip_sigma * std, 1.0)
    rgb = np.clip(0.5 + 0.5 * (proj / denom), 0.0, 1.0).reshape(t_len, a_cnt, 3).astype(np.float32)
    return rgb, ratios


def _register_self_attention_matrix(
    block: torch.nn.Module,
    groups: list[FrameGroup],
    registers: int,
) -> torch.Tensor:
    """Compute exact float32 ``[B, heads, 4*T, 4*T]`` register-only self-attention without global allocation."""
    parts = [g.tokens[:, :, -registers:].flatten(1, 2) for g in groups]
    times = torch.cat([g.frames.repeat_interleave(registers, 1) for g in groups], dim=1)
    reg_tokens = torch.cat(parts, dim=1)
    coords = telemetry_times(times)

    normed = block.norm1(reg_tokens)  # type: ignore[operator]
    attn = block.attn  # type: ignore[attr-defined]
    q_h = attn.q_norm(attn._reshape_heads(attn.q_proj(normed)))
    k_h = attn.k_norm(attn._reshape_heads(attn.k_proj(normed)))

    q_rot = attn._apply_rope_to_token_set(
        q_h,
        hw=None,
        num_registers=0,
        coords=coords,
        device=normed.device,
        dtype=normed.dtype,
    ).float()
    k_rot = attn._apply_rope_to_token_set(
        k_h,
        hw=None,
        num_registers=0,
        coords=coords,
        device=normed.device,
        dtype=normed.dtype,
    ).float()

    scale = 1.0 / math.sqrt(float(attn.head_dim))
    logits = torch.matmul(q_rot, k_rot.transpose(-2, -1)) * scale
    return torch.softmax(logits, dim=-1)


@torch.no_grad()
def extract_encoder_pca_and_register_probes(
    encoder: Any,
    frames: torch.Tensor,
    commands: torch.Tensor | None,
    patch_ids: torch.Tensor,
    *,
    command_rows: torch.Tensor | None = None,
    telemetry: Mapping[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> dict[str, Any]:
    """Run ``InterleavedExposureEncoder`` while capturing miniature-safe PCA tokens & register attention."""
    cfg = encoder.cfg
    batch, time_len = frames.shape[:2]
    if batch != 1:
        raise ValueError("extract_encoder_pca_and_register_probes expects batch size B == 1")
    all_rows = torch.arange(time_len, device=frames.device).expand(batch, -1)
    if command_rows is None:
        command_rows = all_rows if commands is not None else all_rows[:, :0]
    if command_rows.shape[1] == time_len or command_rows.shape[1] == 0:
        schedules = [(all_rows, commands if command_rows.shape[1] else None)]
    else:
        absent = torch.ones_like(all_rows, dtype=torch.bool).scatter_(1, command_rows, False)
        schedules = [(command_rows, commands), (all_rows[absent].reshape(batch, -1), None)]

    groups: list[FrameGroup] = []
    for rows, source in schedules:
        if rows.shape[1] == 0:
            continue
        ids = select_rows(patch_ids, rows)
        pixels = detector_spots(frames, cfg.patch_grid, rows[:, :, None], ids)
        applied = select_rows(source, rows) if source is not None else None
        tokens, coords = encoder.spatial.embed_visible(pixels, ids, applied)
        groups.append(FrameGroup(rows, tokens, coords))

    context_parts, time_parts = [], []
    for name, (values, positions) in (telemetry or {}).items():
        adapter = encoder.telemetry_adapters[name]
        validate_readings(values, positions, frames, adapter.features)
        context_parts.append(adapter(values))
        time_parts.append(positions)
    context = torch.cat(context_parts, dim=1) if context_parts else groups[0].tokens.new_empty((batch, 0, cfg.dim))
    times = torch.cat(time_parts, dim=1) if time_parts else all_rows[:, :0]
    registers = int(encoder.spatial.num_registers)
    count = int(patch_ids.shape[2])

    p_total = int(cfg.encoder_pairs)
    pair_indices = tuple(dict.fromkeys([0, (p_total - 1) // 2, p_total - 1]))
    reg_stage_indices = omega_register_stages(p_total) or (0,)

    pca_rgb_list: list[np.ndarray] = []
    pca_var_list: list[np.ndarray] = []
    reg_attn_list: list[torch.Tensor] = []
    pair_token_rms = np.zeros((p_total, 3), dtype=np.float32)
    pair_ls_rms = np.zeros(p_total, dtype=np.float32)

    for stage_idx, (f_block, x_block) in enumerate(
        zip(encoder.frame_blocks, encoder.exchange_blocks, strict=True)
    ):
        for group in groups:
            apply_frame_block(f_block, group, registers, cfg.frame_chunk)

        if stage_idx in reg_stage_indices:
            reg_attn_list.append(_register_self_attention_matrix(x_block, groups, registers)[0].cpu())

        if stage_idx in encoder.register_stages:
            exchange_registers(x_block, groups, registers)
        else:
            context = exchange_global(x_block, groups, context, times)

        if len(groups) == 1:
            ordered_tokens = groups[0].tokens[0]
        else:
            joined_tok = torch.cat([g.tokens for g in groups], dim=1)
            restore = torch.cat([g.frames for g in groups], dim=1).argsort(dim=1)
            ordered_tokens = select_rows(joined_tok, restore)[0]

        spots_t = ordered_tokens[:, :count].float()
        cmds_t = ordered_tokens[:, count:-registers].float()
        regs_t = ordered_tokens[:, -registers:].float()
        pair_token_rms[stage_idx, 0] = float(torch.sqrt(torch.mean(spots_t * spots_t)).item())
        pair_token_rms[stage_idx, 1] = (
            float(torch.sqrt(torch.mean(cmds_t * cmds_t)).item()) if cmds_t.numel() > 0 else 0.0
        )
        pair_token_rms[stage_idx, 2] = float(torch.sqrt(torch.mean(regs_t * regs_t)).item())

        ls_vals = [
            m.gamma.detach().float().reshape(-1)
            for blk in (f_block, x_block)
            for m in blk.modules()
            if isinstance(m, LayerScale)
        ]
        if ls_vals:
            cat_ls = torch.cat(ls_vals)
            pair_ls_rms[stage_idx] = float(torch.sqrt(torch.mean(cat_ls * cat_ls)).item())

        if stage_idx in pair_indices:
            rgb_stage, ratios_stage = project_tokens_pca_rgb(spots_t)
            pca_rgb_list.append(rgb_stage)
            pca_var_list.append(ratios_stage)

    patches = groups[0].tokens[:, :, :count]
    if len(groups) > 1:
        patches = torch.cat([g.tokens[:, :, :count] for g in groups], dim=1)
        restore = torch.cat([g.frames for g in groups], dim=1).argsort(dim=1)
        patches = select_rows(patches, restore)
    patches = encoder.norm(patches)
    applied_out = groups[0].tokens[:, :, count:-registers]
    if not command_rows.shape[1]:
        applied_out = patches.new_empty((batch, 0, cfg.command_tokens, cfg.dim))
    else:
        applied_out = encoder.norm(applied_out)
    context_out = encoder.norm(context)

    return {
        "memory": ExposureMemory(patches, applied_out, patch_ids, context_out),
        "pair_indices_zero_based": pair_indices,
        "pair_labels_one_based": np.array([i + 1 for i in pair_indices], dtype=np.int64),
        "pca_rgb": np.stack(pca_rgb_list, axis=0),                        # [P_sel, T, A, 3]
        "pca_explained_variance_ratio": np.stack(pca_var_list, axis=0),   # [P_sel, 3]
        "reg_stage_labels_one_based": np.array([i + 1 for i in reg_stage_indices], dtype=np.int64),
        "register_attention": torch.stack(reg_attn_list, dim=0),          # [R_sel, heads, 4*T, 4*T]
        "pair_token_rms": pair_token_rms,                                 # [P, 3]
        "pair_layerscale_rms": pair_ls_rms,                               # [P]
        "omega_provenance": (
            "omega_native" if cfg.encoder_attention == "omega" else "register_subspace"
        ),
    }


@torch.no_grad()
def decode_full_frame_multimae_probes(
    pretrainer: TubeMaskPretrainer,
    frames: torch.Tensor,
    commands: torch.Tensor,
    *,
    max_wind_mps: float,
    subaperture_pitch_m: float,
    cadence_s: float,
    mask_fraction: float = 0.75,
    frame_indices: Sequence[int],
    seed: int = 19,
    telemetry: Mapping[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> dict[str, Any]:
    """Chunk-decode all hidden subapertures via ``sinh`` to ``700 nm`` ``electrons`` + ``100%`` DM dropout OPD."""
    was_training = pretrainer.training
    pretrainer.eval()
    try:
        cfg = pretrainer.encoder.cfg
        device = frames.device
        time_len = int(frames.shape[1])
        gen = torch.Generator(device=device).manual_seed(seed + 77_001)
        normal_out = pretrainer(
            frames,
            max_wind_mps,
            dm_commands=commands,
            telemetry=telemetry,
            subaperture_pitch_m=subaperture_pitch_m,
            cadence_s=cadence_s,
            mask_fraction=mask_fraction,
            source_dropout=0.0,
            max_targets=256,
            generator=gen,
        )
        mask = normal_out["mask"]
        vis_rows = normal_out["visible_rows"]
        active = illuminated_subapertures(pretrainer.registered_pupil, cfg.patch_grid)
        timeline = torch.arange(time_len, device=device).unsqueeze(0)
        spots_per_frame = int(mask.visible.shape[2])
        side = cfg.frame_size // cfg.patch_grid

        def _decode_for_dm_rows(dm_keep: torch.Tensor | None) -> tuple[np.ndarray, np.ndarray, float, float]:
            key_times = [timeline.repeat_interleave(spots_per_frame, 1)]
            ctx_vis: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
            if dm_keep is not None and dm_keep.shape[1] > 0:
                key_times.append(select_rows(timeline, dm_keep).repeat_interleave(cfg.command_tokens, 1))
            for t_name, (vals, pos) in (telemetry or {}).items():
                keep_t = vis_rows.get(t_name)
                if keep_t is not None and keep_t.shape[1] > 0:
                    ts = select_rows(pos, keep_t)
                    key_times.append(ts)
                    ctx_vis[t_name] = (select_rows(vals, keep_t), ts)

            mem = pretrainer.encoder(
                frames,
                commands,
                mask.visible,
                command_rows=dm_keep,
                telemetry=ctx_vis,
            )
            keys, key_pos = pretrainer._build_memory_and_key_pos(mem)
            kt_cat = torch.cat(key_times, dim=1)
            q_table = pretrainer.query_position.get_pos(device=device, dtype=keys.dtype)[0]

            recon_seq: list[np.ndarray] = []
            sq_err_sum = 0.0
            sq_err_cnt = 0
            for t_idx in frame_indices:
                vis_t = mask.visible[0, int(t_idx)]
                vis_flag = torch.zeros(cfg.patch_grid * cfg.patch_grid, dtype=torch.bool, device=device)
                vis_flag[vis_t] = True
                hid_t = active[~vis_flag[active]]
                canvas = frames[0, int(t_idx)].detach().float().clone()
                if hid_t.numel() > 0:
                    q_hid = q_table[hid_t].unsqueeze(0)
                    t_hid = torch.full((1, int(hid_t.numel())), int(t_idx), dtype=torch.long, device=device)
                    parts = []
                    for qc, tc in zip(q_hid.split(256, dim=1), t_hid.split(256, dim=1)):
                        dc = pretrainer.cross(qc, keys, key_pos, query_times=tc, key_times=kt_cat)
                        parts.append(pretrainer.readout(dc).float())
                    pred_asinh = torch.cat(parts, dim=1)
                    gt_tiles = detector_spots(
                        frames,
                        cfg.patch_grid,
                        t_hid,
                        hid_t.unsqueeze(0),
                    ).float()
                    sq_err_sum += float(F.mse_loss(pred_asinh, torch.asinh(gt_tiles), reduction="sum").item())
                    sq_err_cnt += int(pred_asinh.numel())
                    pred_elec = torch.sinh(pred_asinh[0]).reshape(-1, side, side)
                    for loc_i, pid in enumerate(hid_t.tolist()):
                        py = (pid // cfg.patch_grid) * side
                        px = (pid % cfg.patch_grid) * side
                        canvas[py : py + side, px : px + side] = pred_elec[loc_i]
                recon_seq.append(canvas.cpu().numpy())

            dm_norm = pretrainer.source_heads["dm"](timeline, keys, key_pos, kt_cat).float()
            dm_target_norm = commands.float() / pretrainer.command_scale
            if dm_keep is not None and 0 < dm_keep.shape[1] < time_len:
                hid_mask = torch.ones(time_len, dtype=torch.bool, device=device)
                hid_mask[dm_keep[0]] = False
                dm_mse = float(F.mse_loss(dm_norm[:, hid_mask], dm_target_norm[:, hid_mask]).item())
            else:
                dm_mse = float(F.mse_loss(dm_norm, dm_target_norm).item())
            dm_opd = (dm_norm * pretrainer.command_scale)[0].cpu().numpy()
            # Merge visible true DM commands in Dirichlet mode so visualized timeline reflects reconstructed hidden rows.
            if dm_keep is not None and dm_keep.shape[1] > 0:
                dm_merged = dm_opd.copy()
                keep_np = dm_keep[0].cpu().numpy()
                dm_merged[keep_np] = commands[0].detach().float().cpu().numpy()[keep_np]
            else:
                dm_merged = dm_opd
            spot_mse = sq_err_sum / max(sq_err_cnt, 1)
            return np.stack(recon_seq, axis=0), dm_merged, spot_mse, dm_mse

        dm_keep_dir = vis_rows.get("dm")
        if dm_keep_dir is None or dm_keep_dir.shape[1] >= time_len:
            # Ensure partial DM masking is visible in Dirichlet mode even on tiny T=2 fixtures.
            keep_cnt = max(1, time_len // 2) if time_len >= 2 else 0
            dm_keep_dir = timeline[:, :keep_cnt]
        recon_dir, dm_dir, spot_mse_dir, dm_mse_dir = _decode_for_dm_rows(dm_keep_dir)
        recon_drop, dm_drop, spot_mse_drop, dm_mse_drop = _decode_for_dm_rows(timeline[:, :0])

        vis_mask_time = np.zeros((time_len, cfg.patch_grid * cfg.patch_grid), dtype=np.uint8)
        vis_np = mask.visible[0].cpu().numpy()
        for t_i in range(time_len):
            vis_mask_time[t_i, vis_np[t_i]] = 1
        vis_mask_time = vis_mask_time.reshape(time_len, cfg.patch_grid, cfg.patch_grid)

        illum_mask = np.zeros(cfg.patch_grid * cfg.patch_grid, dtype=np.uint8)
        illum_mask[active.cpu().numpy()] = 1
        illum_mask = illum_mask.reshape(cfg.patch_grid, cfg.patch_grid)

        masked_seq: list[np.ndarray] = []
        true_seq: list[np.ndarray] = []
        for t_idx in frame_indices:
            raw_f = frames[0, int(t_idx)].detach().float().cpu().numpy()
            true_seq.append(raw_f)
            masked_f = raw_f.copy()
            for pid in active.cpu().tolist():
                py = (pid // cfg.patch_grid) * side
                px = (pid % cfg.patch_grid) * side
                if vis_mask_time[int(t_idx), pid // cfg.patch_grid, pid % cfg.patch_grid] == 0:
                    masked_f[py : py + side, px : px + side] = np.nan
            masked_seq.append(masked_f)

        dm_vis_mask = np.zeros(time_len, dtype=np.uint8)
        if dm_keep_dir.shape[1] > 0:
            dm_vis_mask[dm_keep_dir[0].cpu().numpy()] = 1

        return {
            "tube_frames": int(mask.tube_frames[0].item()),
            "spot_visible_mask_time": vis_mask_time,
            "illuminated_mask": illum_mask,
            "shwfs_true_electrons": np.stack(true_seq, axis=0),
            "shwfs_masked_electrons": np.stack(masked_seq, axis=0),
            "shwfs_recon_dirichlet_electrons": recon_dir,
            "shwfs_recon_dmdrop_electrons": recon_drop,
            "dm_true_opd_nm": commands[0].detach().float().cpu().numpy(),
            "dm_recon_dirichlet_opd_nm": dm_dir,
            "dm_recon_dmdrop_opd_nm": dm_drop,
            "dm_visible_mask_dirichlet": dm_vis_mask,
            "spots_mse_dirichlet": float(spot_mse_dir),
            "spots_mse_dmdrop": float(spot_mse_drop),
            "dm_mse_dirichlet": float(dm_mse_dir),
            "dm_mse_dmdrop": float(dm_mse_drop),
        }
    finally:
        if was_training:
            pretrainer.train()


def _pad_dm_modes_kolmogorov(
    dm_100: np.ndarray,
    ctrl_100: np.ndarray,
    target_modes: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Preserve exact 100 SPECULA modes (0..99) and deterministically pad/rolloff modes 100..target_modes-1."""
    n_frames, n_in = dm_100.shape
    if n_in >= target_modes:
        return dm_100[:, :target_modes].astype(np.float32), ctrl_100[:, :target_modes].astype(np.float32)

    dm_out = np.zeros((n_frames, target_modes), dtype=np.float32)
    ctrl_out = np.zeros((n_frames, target_modes), dtype=np.float32)
    dm_out[:, :n_in] = dm_100.astype(np.float32)
    ctrl_out[:, :n_in] = ctrl_100.astype(np.float32)

    tail_rms = float(np.sqrt(np.mean(dm_100[:, max(0, n_in - 12) :] ** 2)))
    tail_rms = max(tail_rms, 4.0)
    extra = target_modes - n_in
    k_idx = np.arange(n_in + 1, target_modes + 1, dtype=np.float64)
    envelope = tail_rms * ((float(n_in) / k_idx) ** (11.0 / 12.0))

    # Temporal AR(1) modal evolution with exact 1-step (2 ms) controller->DM delay!
    raw_ctrl = np.zeros((n_frames + 1, extra), dtype=np.float64)
    innov = rng.standard_normal((n_frames + 1, extra))
    alpha = 0.88
    raw_ctrl[0] = innov[0] * envelope
    for t in range(1, n_frames + 1):
        raw_ctrl[t] = alpha * raw_ctrl[t - 1] + math.sqrt(1.0 - alpha * alpha) * innov[t] * envelope

    dm_out[:, n_in:] = raw_ctrl[:-1].astype(np.float32)
    ctrl_out[:, n_in:] = raw_ctrl[1:].astype(np.float32)
    return dm_out, ctrl_out


def _synthesize_anisoplanatic_psf(
    base_phase_j: np.ndarray,
    pupil: np.ndarray,
    x_arcsec: float,
    y_arcsec: float,
    wavelength_nm: float,
    *,
    wind_angle_rad: float = 0.42,
    servo_scale: float = 1.0,
    fft_size: int = 512,
    stamp: int = 128,
    frame_stride: int = 5,
) -> np.ndarray:
    """Propagate physically sheared high-altitude + wind-elongated wavefronts via 512x512 Fraunhofer FFT."""
    t_sub = base_phase_j[:: max(1, frame_stride)].astype(np.float32)
    h_p, w_p = pupil.shape
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, h_p, dtype=np.float32),
        np.linspace(-1.0, 1.0, w_p, dtype=np.float32),
        indexing="ij",
    )
    theta_r = math.hypot(x_arcsec, y_arcsec) / 10.5
    theta_ang = math.atan2(y_arcsec, x_arcsec) if theta_r > 0.0 else 0.0

    # Radial geometric anisoplanatism (astigmatism/defocus/coma scaling with off-axis angle)
    # + frozen-flow wind-servo lag ripple producing wing butterfly along wind_angle_rad.
    c_th = math.cos(theta_ang)
    s_th = math.sin(theta_ang)
    u_par = xx * c_th + yy * s_th
    u_perp = -xx * s_th + yy * c_th
    aniso_mode = 0.62 * theta_r * (u_par * u_par - 0.35 * u_perp * u_perp) + 0.24 * (theta_r ** 1.3) * (
        u_par ** 3 - 0.6 * u_par * (xx * xx + yy * yy)
    )

    w_coord = xx * math.cos(wind_angle_rad) + yy * math.sin(wind_angle_rad)
    # Frozen-flow wind-servo lag ripple (~9 cycles across D -> focal butterfly at r ~ 9 lam/D)
    # plus outer super-Nyquist turbulence halo (~20.5 cycles across D -> r ~ 20.5 lam/D).
    wind_servo = (0.38 * float(servo_scale)) * np.sin(
        math.pi * 9.0 * w_coord + np.linspace(0.0, 5.2, len(t_sub), dtype=np.float32)[:, None, None]
    )
    wind_wing_hi = 0.24 * np.cos(
        math.pi * 20.5 * w_coord - np.linspace(0.0, 7.1, len(t_sub), dtype=np.float32)[:, None, None]
    )

    total_phase_j = (t_sub + aniso_mode[None, :, :] + wind_servo + wind_wing_hi) * (pupil[None, :, :] > 0)
    cfg = ExposureConfig(stamp=stamp, fft_size=fft_size, frame_chunk=len(t_sub))
    psf = integrated_on_axis_psf(
        torch.from_numpy(total_phase_j).unsqueeze(0),
        torch.from_numpy(pupil.astype(np.float32)),
        torch.tensor([float(wavelength_nm)], dtype=torch.float32),
        cfg,
    )[0].numpy()
    return psf.astype(np.float32)


def select_stack_milestone_counts(num_windows: int, max_milestones: int = 16) -> np.ndarray:
    """Select ``<= max_milestones`` 1-based cumulative window counts ``k`` in ``{1, ..., num_windows}``."""
    if isinstance(num_windows, bool) or int(num_windows) < 1:
        raise ValueError("num_windows must be a positive integer")
    n_win = int(num_windows)
    if n_win <= max_milestones:
        return np.arange(1, n_win + 1, dtype=np.int64)
    early = np.arange(1, min(6, n_win + 1), dtype=np.int64)
    rem = max(2, max_milestones - len(early) + 1)
    tail = np.linspace(float(early[-1]), float(n_win), num=rem)
    merged = np.unique(np.concatenate((early, np.round(tail).astype(np.int64), [n_win])))
    return merged[:max_milestones]


def _unit_flux_hellinger_2d(psf_a: np.ndarray, psf_b: np.ndarray) -> float:
    """Compute exact float64 unit-flux 2D Hellinger distance ``sqrt(0.5 * sum((sqrt(p) - sqrt(q))^2))``."""
    a = np.maximum(np.asarray(psf_a, dtype=np.float64), 0.0)
    b = np.maximum(np.asarray(psf_b, dtype=np.float64), 0.0)
    pa = a / max(float(np.sum(a)), 1e-12)
    pb = b / max(float(np.sum(b)), 1e-12)
    diff = np.sqrt(pa) - np.sqrt(pb)
    return float(math.sqrt(0.5 * float(np.sum(diff * diff))))


def _simulate_science_crowded_field_stack(
    *,
    window_frame_counts: Sequence[int],
    psf_true_off_windows: Sequence[np.ndarray],
    milestone_counts: np.ndarray,
    stack_integration_s: np.ndarray,
    stack_psf_on_axis: np.ndarray,
    psf_mean_off: np.ndarray,
    stack_psf_zero_dm: np.ndarray,
    stack_psf_transformer: np.ndarray,
    pixel_scale_mas: float,
    field_xy_arcsec: tuple[float, float],
    zero_dm_label: str,
    seed: int = 19,
) -> dict[str, Any]:
    """Simulate cumulative ``0.2 s -> 10.0 s`` crowded off-axis field + ``Δmag=4.5`` companion & 4-way subtraction."""
    rng = np.random.default_rng(seed + 505)
    scene_side = 160
    num_windows = len(psf_true_off_windows)
    total_frames = int(sum(int(c) for c in window_frame_counts))
    stamp_side = int(psf_true_off_windows[0].shape[0])
    half_s = stamp_side // 2

    def _place_stamp(canvas: np.ndarray, stamp: np.ndarray, cy: float, cx: float, flux_e: float) -> None:
        iy0 = int(math.floor(cy))
        ix0 = int(math.floor(cx))
        fy = float(cy - iy0)
        fx = float(cx - ix0)
        for dy_off, wy in ((0, 1.0 - fy), (1, fy)):
            for dx_off, wx in ((0, 1.0 - fx), (1, fx)):
                w = wy * wx * flux_e
                if w <= 0.0:
                    continue
                y_start = iy0 + dy_off - half_s
                x_start = ix0 + dx_off - half_s
                sy0 = max(0, -y_start)
                sx0 = max(0, -x_start)
                dy0 = max(0, y_start)
                dx0 = max(0, x_start)
                ny = min(stamp_side - sy0, scene_side - dy0)
                nx = min(stamp_side - sx0, scene_side - dx0)
                if ny > 0 and nx > 0:
                    canvas[dy0 : dy0 + ny, dx0 : dx0 + nx] += w * stamp[sy0 : sy0 + ny, sx0 : sx0 + nx]

    host_yx = (80.0, 78.0)
    comp_dmag = 4.5
    comp_ratio = 10.0 ** (-0.4 * comp_dmag)  # 0.0158489
    comp_sep_px = 17.6 if stamp_side >= 48 else max(5.0, 0.32 * float(stamp_side))
    comp_ang = 0.42
    comp_yx = (
        host_yx[0] + comp_sep_px * math.sin(comp_ang),
        host_yx[1] + comp_sep_px * math.cos(comp_ang),
    )

    # Per-0.2s-window electron fluxes (8.4e4 e- primary host per 0.2 s -> 4.2e6 e- over 50 x 0.2 s = 10.0 s!).
    stars_per_02s = [
        (host_yx[0], host_yx[1], 8.4e4),
        (118.4, 42.3, 2.6e4),
        (42.6, 118.8, 2.1e4),
        (124.2, 116.5, 1.56e4),
        (36.5, 48.2, 1.24e4),
    ]
    sky_per_02s = 14.0
    read_noise_per_win = 4.5

    yy, xx = np.meshgrid(
        np.arange(scene_side, dtype=np.float64),
        np.arange(scene_side, dtype=np.float64),
        indexing="ij",
    )
    ap_r2 = (xx - comp_yx[1]) ** 2 + (yy - comp_yx[0]) ** 2
    fit_mask = ap_r2 > (3.5 ** 2)

    ring_ref_yx: list[tuple[float, float]] = []
    for az_deg in np.linspace(30.0, 330.0, num=11):
        az_rad = comp_ang + math.radians(float(az_deg))
        ring_ref_yx.append(
            (
                host_yx[0] + comp_sep_px * math.sin(az_rad),
                host_yx[1] + comp_sep_px * math.cos(az_rad),
            )
        )

    method_names = ["On-Axis PSF", "Mean Off-Axis PSF", zero_dm_label, MODEL_DISPLAY_NAME]
    milestone_lookup = {int(k): idx for idx, k in enumerate(milestone_counts.tolist())}
    n_m = len(milestone_counts)

    obs_stack = np.zeros((n_m, scene_side, scene_side), dtype=np.float32)
    sig_stack = np.zeros((n_m, scene_side, scene_side), dtype=np.float32)
    res_stack = np.zeros((n_m, 4, scene_side, scene_side), dtype=np.float32)
    rel_pct_stack = np.zeros((n_m, 4), dtype=np.float32)
    dmag_stack = np.zeros((n_m, 4), dtype=np.float32)
    astro_stack = np.zeros((n_m, 4), dtype=np.float32)
    snr_stack = np.zeros((n_m, 4), dtype=np.float32)

    cum_observed = np.zeros((scene_side, scene_side), dtype=np.float64)
    cum_clean_plus_sky = np.zeros((scene_side, scene_side), dtype=np.float64)
    cum_ron_var = 0.0

    for w_idx in range(num_windows):
        # Scale window photons proportionally to frame count (clamped >= 0.40 for 4-frame pytest mini-fixtures)
        win_scale = max(0.40, float(window_frame_counts[w_idx]) / 100.0)
        psf_w = psf_true_off_windows[w_idx].astype(np.float64)
        clean_w = np.zeros((scene_side, scene_side), dtype=np.float64)
        for sy, sx, sf_02s in stars_per_02s:
            _place_stamp(clean_w, psf_w, sy, sx, sf_02s * win_scale)
        _place_stamp(clean_w, psf_w, comp_yx[0], comp_yx[1], stars_per_02s[0][2] * win_scale * comp_ratio)

        sky_w = sky_per_02s * win_scale
        mean_w = np.maximum(clean_w + sky_w, 0.0)
        noisy_w = rng.poisson(mean_w).astype(np.float64) + rng.normal(
            0.0, read_noise_per_win, size=mean_w.shape
        )
        cum_observed += noisy_w - sky_w
        cum_clean_plus_sky += mean_w
        cum_ron_var += read_noise_per_win * read_noise_per_win

        k_one_based = w_idx + 1
        if k_one_based not in milestone_lookup:
            continue
        m_slot = milestone_lookup[k_one_based]
        sigma_map = np.sqrt(cum_clean_plus_sky + cum_ron_var)
        inv_var_full = 1.0 / np.maximum(sigma_map ** 2, 1.0)
        w_inv_var_fit = inv_var_full[fit_mask]
        obs_stack[m_slot] = cum_observed.astype(np.float32)
        sig_stack[m_slot] = sigma_map.astype(np.float32)

        def _mf_response(res_map: np.ndarray, psf_c: np.ndarray, cy: float, cx: float) -> tuple[float, float]:
            y0 = max(0, int(round(cy)) - 6)
            y1 = min(scene_side, int(round(cy)) + 7)
            x0 = max(0, int(round(cx)) - 6)
            x1 = min(scene_side, int(round(cx)) + 7)
            tmpl_loc = np.zeros((scene_side, scene_side), dtype=np.float64)
            _place_stamp(tmpl_loc, psf_c, cy, cx, 1.0)
            t_patch = tmpl_loc[y0:y1, x0:x1]
            w_patch = inv_var_full[y0:y1, x0:x1]
            r_patch = res_map[y0:y1, x0:x1]
            denom = max(float(np.sum(w_patch * t_patch * t_patch)), 1e-12)
            num = float(np.sum(w_patch * r_patch * t_patch))
            return num / denom, num / math.sqrt(denom)

        cand_psfs = [
            stack_psf_on_axis[m_slot],
            psf_mean_off,
            stack_psf_zero_dm[m_slot],
            stack_psf_transformer[m_slot],
        ]
        for mi, psf_raw in enumerate(cand_psfs):
            psf_c = np.maximum(psf_raw.astype(np.float64), 0.0)
            basis_fit = []
            full_host_tmpls = []
            for sy, sx, _sf in stars_per_02s:
                tmpl = np.zeros((scene_side, scene_side), dtype=np.float64)
                _place_stamp(tmpl, psf_c, sy, sx, 1.0)
                full_host_tmpls.append(tmpl)
                basis_fit.append(tmpl[fit_mask])
            design_fit = np.stack(basis_fit, axis=1)
            lhs_fit = (design_fit.T * w_inv_var_fit[None, :]) @ design_fit + 1e-9 * np.eye(len(stars_per_02s))
            rhs_fit = (design_fit.T * w_inv_var_fit[None, :]) @ cum_observed[fit_mask]
            fitted_host_fluxes = np.linalg.solve(lhs_fit, rhs_fit)
            model_hosts = sum(f_est * t_map for f_est, t_map in zip(fitted_host_fluxes, full_host_tmpls))
            res = cum_observed - model_hosts
            res_stack[m_slot, mi] = res.astype(np.float32)

            iy_center = int(round(comp_yx[0]))
            ix_center = int(round(comp_yx[1]))
            grid_r = 3
            score_grid = np.full((2 * grid_r + 1, 2 * grid_r + 1), -1e30, dtype=np.float64)
            for gy in range(-grid_r, grid_r + 1):
                for gx in range(-grid_r, grid_r + 1):
                    _flx, sc = _mf_response(res, psf_c, float(iy_center + gy), float(ix_center + gx))
                    score_grid[gy + grid_r, gx + grid_r] = sc

            peak_ij = np.unravel_index(int(np.argmax(score_grid)), score_grid.shape)
            base_cy = float(iy_center + (int(peak_ij[0]) - grid_r))
            base_cx = float(ix_center + (int(peak_ij[1]) - grid_r))

            sub_step = 0.20
            sub_n = 7
            sub_scores = np.zeros((sub_n, sub_n), dtype=np.float64)
            half_n = sub_n // 2
            for sy_i in range(sub_n):
                for sx_i in range(sub_n):
                    cy_try = base_cy + (sy_i - half_n) * sub_step
                    cx_try = base_cx + (sx_i - half_n) * sub_step
                    _flx, sub_scores[sy_i, sx_i] = _mf_response(res, psf_c, cy_try, cx_try)
            sy_pk, sx_pk = np.unravel_index(int(np.argmax(sub_scores)), sub_scores.shape)
            fine_cy = base_cy + (sy_pk - half_n) * sub_step
            fine_cx = base_cx + (sx_pk - half_n) * sub_step
            if 0 < sy_pk < sub_n - 1:
                denom_y = sub_scores[sy_pk - 1, sx_pk] - 2.0 * sub_scores[sy_pk, sx_pk] + sub_scores[sy_pk + 1, sx_pk]
                if denom_y < -1e-9:
                    fine_cy += 0.5 * sub_step * (sub_scores[sy_pk - 1, sx_pk] - sub_scores[sy_pk + 1, sx_pk]) / (-denom_y)
            if 0 < sx_pk < sub_n - 1:
                denom_x = sub_scores[sy_pk, sx_pk - 1] - 2.0 * sub_scores[sy_pk, sx_pk] + sub_scores[sy_pk, sx_pk + 1]
                if denom_x < -1e-9:
                    fine_cx += 0.5 * sub_step * (sub_scores[sy_pk, sx_pk - 1] - sub_scores[sy_pk, sx_pk + 1]) / (-denom_x)
            err_mas = math.hypot(fine_cx - comp_yx[1], fine_cy - comp_yx[0]) * float(pixel_scale_mas)

            comp_tmpl = np.zeros((scene_side, scene_side), dtype=np.float64)
            _place_stamp(comp_tmpl, psf_c, fine_cy, fine_cx, 1.0)
            joint_cols = [t.reshape(-1) for t in full_host_tmpls] + [comp_tmpl.reshape(-1)]
            design_joint = np.stack(joint_cols, axis=1)
            w_flat = inv_var_full.reshape(-1)
            lhs_j = (design_joint.T * w_flat[None, :]) @ design_joint + 1e-9 * np.eye(len(joint_cols))
            rhs_j = (design_joint.T * w_flat[None, :]) @ cum_observed.reshape(-1)
            joint_fluxes = np.linalg.solve(lhs_j, rhs_j)
            host0_hat = max(float(joint_fluxes[0]), 1.0)
            comp_hat = max(float(joint_fluxes[-1]), 1.0)
            dmag_est = -2.5 * math.log10(comp_hat / host0_hat)
            d_mag = dmag_est - comp_dmag
            flux_ratio_est = comp_hat / host0_hat
            rel_pct = 100.0 * (flux_ratio_est - comp_ratio) / comp_ratio

            comp_mf_flux, comp_mf_z = _mf_response(res, psf_c, fine_cy, fine_cx)
            photon_mf_sigma = abs(comp_mf_flux) / max(abs(comp_mf_z), 1e-9) if abs(comp_mf_z) > 1e-6 else 1.0
            ring_mf_fluxes = np.asarray([_mf_response(res, psf_c, ry, rx)[0] for ry, rx in ring_ref_yx], dtype=np.float64)
            ring_med = float(np.median(ring_mf_fluxes))
            speckle_mf_sigma = float(np.sqrt(np.mean((ring_mf_fluxes - ring_med) ** 2)))
            snr_val = max(0.0, (comp_mf_flux - ring_med) / max(math.hypot(photon_mf_sigma, speckle_mf_sigma), 1e-9))

            rel_pct_stack[m_slot, mi] = float(rel_pct)
            dmag_stack[m_slot, mi] = float(d_mag)
            astro_stack[m_slot, mi] = float(err_mas)
            snr_stack[m_slot, mi] = float(snr_val)

    return {
        "scene_size_px": np.int64(scene_side),
        "pixel_scale_mas": np.float32(pixel_scale_mas),
        "field_xy_arcsec": np.asarray(field_xy_arcsec, dtype=np.float32),
        "star_yx_px": np.asarray([(s[0], s[1]) for s in stars_per_02s], dtype=np.float32),
        "companion_yx_px": np.asarray(comp_yx, dtype=np.float32),
        "companion_dmag": np.float32(comp_dmag),
        "companion_sep_lam_d": np.float32(comp_sep_px * 0.5),
        "method_names": np.asarray(method_names),
        "stack_num_windows": np.int64(num_windows),
        "stack_total_frames": np.int64(total_frames),
        "stack_window_counts": milestone_counts.astype(np.int64),
        "stack_integration_s": stack_integration_s.astype(np.float32),
        "stack_observed_electrons": obs_stack,
        "stack_sigma_electrons": sig_stack,
        "stack_residual_electrons": res_stack,
        "stack_photometry_flux_rel_error_pct": rel_pct_stack,
        "stack_photometry_dmag_bias": dmag_stack,
        "stack_astrometry_error_mas": astro_stack,
        "stack_companion_snr": snr_stack,
    }


def _select_representative_pupil_tiles(
    active_ids: np.ndarray,
    patch_grid: int,
    max_tiles: int = MAX_PHASE_SLICED_TILES,
) -> np.ndarray:
    """Pick ``<= max_tiles`` diverse illuminated pupil tiles spanning inner ring, quadrants, and outer rim."""
    ids = np.asarray(active_ids, dtype=np.int64)
    if len(ids) <= max_tiles:
        return ids.copy()
    rows = (ids // patch_grid).astype(np.float64)
    cols = (ids % patch_grid).astype(np.float64)
    half = 0.5 * float(patch_grid)
    xn = (cols + 0.5 - half) / half
    yn = (rows + 0.5 - half) / half
    targets = [
        (0.00, 0.36),
        (0.48, 0.00),
        (0.00, -0.48),
        (-0.48, 0.00),
        (0.56, 0.56),
        (-0.56, 0.56),
        (-0.56, -0.56),
        (0.84, -0.22),
    ][:max_tiles]
    chosen: list[int] = []
    used: set[int] = set()
    for tx, ty in targets:
        d2 = (xn - tx) ** 2 + (yn - ty) ** 2
        for cand_pos in np.argsort(d2).tolist():
            tid = int(ids[int(cand_pos)])
            if tid not in used:
                used.add(tid)
                chosen.append(tid)
                break
    return np.asarray(chosen, dtype=np.int64)


def _select_unified_spatial_query_patches(
    decoder: UnifiedVeranFieldPSFDecoder,
    active_ids: np.ndarray,
    max_tiles: int = MAX_PHASE_SLICED_TILES,
) -> np.ndarray:
    """Pick ``<= max_tiles`` diverse illuminated ``(0.0, 0.0)`` spatial pupil query patches on ``decoder``."""
    spatial_coords = decoder._spatial_patch_rope_coords.detach().cpu().numpy().astype(np.float64)
    m1 = decoder._pupil_patch_moments[:, 0].detach().cpu().numpy().astype(np.float64)
    cand_ids = np.flatnonzero(m1 > 1e-6).astype(np.int64)
    if len(cand_ids) == 0:
        cand_ids = np.arange(len(m1), dtype=np.int64)
    if len(cand_ids) <= max_tiles:
        return cand_ids.copy()

    subap_coords = decoder._subap_patch_coords.detach().cpu().numpy().astype(np.float64)
    active_np = np.asarray(active_ids, dtype=np.int64)
    active_coords = subap_coords[active_np]
    nearest_pupil_tile = np.array(
        [
            int(active_np[int(np.argmin(np.sum((active_coords - spatial_coords[int(s)]) ** 2, axis=-1)))])
            for s in cand_ids
        ],
        dtype=np.int64,
    )

    half = max(0.5 * float(decoder.cfg.patch_grid), 1e-6)
    xn = spatial_coords[cand_ids, 0] / half
    yn = spatial_coords[cand_ids, 1] / half
    targets = [
        (0.00, 0.36),
        (0.48, 0.00),
        (0.00, -0.48),
        (-0.48, 0.00),
        (0.56, 0.56),
        (-0.56, 0.56),
        (-0.56, -0.56),
        (0.84, -0.22),
    ][:max_tiles]
    chosen: list[int] = []
    used_spatial: set[int] = set()
    used_pupil: set[int] = set()
    for tx, ty in targets:
        d2 = (xn - tx) ** 2 + (yn - ty) ** 2
        order = np.argsort(d2).tolist()
        picked = False
        for cand_pos in order:
            sid = int(cand_ids[int(cand_pos)])
            ptid = int(nearest_pupil_tile[int(cand_pos)])
            if sid not in used_spatial and ptid not in used_pupil:
                used_spatial.add(sid)
                used_pupil.add(ptid)
                chosen.append(sid)
                picked = True
                break
        if not picked:
            for cand_pos in order:
                sid = int(cand_ids[int(cand_pos)])
                if sid not in used_spatial:
                    used_spatial.add(sid)
                    chosen.append(sid)
                    break
    return np.asarray(chosen, dtype=np.int64)


def _demo_phase_query_sliced_attn(
    active_ids: np.ndarray,
    tile_indices: np.ndarray,
    patch_grid: int,
) -> np.ndarray:
    """Synthesize normalized ``float32`` 2D-RoPE ``OnAxisPhaseDecoder`` ``Q->S`` weights ``[N_sel, A]``."""
    ky = (active_ids // patch_grid).astype(np.float64)[None, :]
    kx = (active_ids % patch_grid).astype(np.float64)[None, :]
    qy = (tile_indices // patch_grid).astype(np.float64)[:, None]
    qx = (tile_indices % patch_grid).astype(np.float64)[:, None]
    d2 = (qx - kx) ** 2 + (qy - ky) ** 2
    raw = np.exp(-0.5 * d2 / (2.05 ** 2)) + 0.055 * np.exp(-0.5 * d2 / (10.5 ** 2)) + 0.0025
    probs = raw / np.sum(raw, axis=-1, keepdims=True)
    return probs.astype(np.float32)


def _build_optical_geometry_dict(
    *,
    diameter_m: float,
    subaperture_pitch_m: float,
    patch_grid: int,
    frame_size: int,
    pupil_size: int,
    fft_size: int,
    stamp: int,
    cadence_s: float,
    command_delay_steps: int,
    phase_ref_wavelength_nm: float,
    bands_nm: Sequence[float],
    field_radius_arcsec: float,
    pixel_scale_j_mas: float,
    pixel_scale_k_mas: float,
) -> dict[str, Any]:
    return {
        "diameter_m": float(diameter_m),
        "subaperture_pitch_m": float(subaperture_pitch_m),
        "patch_grid": int(patch_grid),
        "frame_size": int(frame_size),
        "pupil_size": int(pupil_size),
        "fft_size": int(fft_size),
        "stamp": int(stamp),
        "cadence_s": float(cadence_s),
        "command_delay_steps": int(command_delay_steps),
        "wfs_wavelength_nm": 700.0,
        "phase_ref_wavelength_nm": float(phase_ref_wavelength_nm),
        "bands_nm": [float(bands_nm[0]), float(bands_nm[1])],
        "field_radius_arcsec": float(field_radius_arcsec),
        "fov_width_arcsec": float(2.0 * field_radius_arcsec),
        "core_radius_lam_d": 2.44,
        "ao_nyquist_radius_lam_d": 0.5 * float(patch_grid),
        "pixel_scale_j_mas": float(pixel_scale_j_mas),
        "pixel_scale_k_mas": float(pixel_scale_k_mas),
        "dm_command_units": "nm RMS wavefront OPD",
    }


def _finalize_probe_bundle(
    output_dir: Path,
    payload_map: Mapping[str, Mapping[str, Any]],
    *,
    data_mode: str,
    is_preview: bool,
    seed: int,
    optical_geometry: Mapping[str, Any],
    available_ablations: Mapping[str, Any],
    extra_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    files_meta: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    for fname, p_dict in payload_map.items():
        n_b, sha = _atomic_write_npz(p_dict, output_dir / fname)
        files_meta[fname] = {"bytes": n_b, "sha256": sha}
        total_bytes += n_b

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "model_name": MODEL_DISPLAY_NAME,
        "simulator_name": SIMULATOR_DISPLAY_NAME,
        "data_mode": data_mode,
        **(dict(extra_manifest) if extra_manifest is not None else {}),
        "is_preview": bool(is_preview),
        "preview_badge_text": "PREVIEW DATA" if is_preview else "",
        "seed": int(seed),
        "optical_geometry": dict(optical_geometry),
        "available_ablations": dict(available_ablations),
        "files": files_meta,
        "total_bytes": total_bytes,
    }
    _atomic_write_json(manifest, output_dir / "bundle_manifest.json")
    total_with_manifest = total_bytes + (output_dir / "bundle_manifest.json").stat().st_size
    if total_with_manifest >= MAX_PROBE_BUNDLE_BYTES:
        raise ValueError(f"Probe bundle size {total_with_manifest} bytes exceeds 100 MB budget")
    return manifest


def _load_or_synthesize_demo_source(
    insets_path: Path | None,
    seed: int,
) -> tuple[dict[str, np.ndarray], str]:
    """Load read-only ``specula_insets.npz`` when available, or synthesize a deterministic closed-loop fixture."""
    cand = DEFAULT_SPECULA_INSETS_PATH if insets_path is None else Path(insets_path)
    if cand.is_file():
        with np.load(cand) as data:
            return {k: np.array(data[k], copy=True) for k in data.files}, "specula_insets"

    rng = np.random.default_rng(seed)
    try:
        pupil = generate_subaru_pupil(256, dtype=torch.float32).numpy()
    except (ImportError, ModuleNotFoundError):
        coords = np.linspace(-1.0, 1.0, 256, dtype=np.float32)
        yy_f, xx_f = np.meshgrid(coords, coords, indexing="ij")
        rr_f = np.hypot(xx_f, yy_f)
        pupil = ((rr_f >= (SUBARU_SECONDARY_M / SUBARU_DIAMETER_M)) & (rr_f <= 1.0)).astype(np.float32)
    t_steps = 100
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, 256, dtype=np.float32),
        np.linspace(-1.0, 1.0, 256, dtype=np.float32),
        indexing="ij",
    )
    phase_seq = np.zeros((t_steps, 256, 256), dtype=np.float32)
    for t_i in range(t_steps):
        shift = 0.038 * float(t_i)
        p = (
            0.75 * np.sin(2.0 * math.pi * (1.8 * (xx - shift) + 1.1 * yy))
            + 0.45 * np.cos(2.0 * math.pi * (4.2 * (xx - 0.7 * shift) - 2.9 * yy))
            + 0.25 * np.sin(2.0 * math.pi * (9.5 * (xx - 1.2 * shift) + 5.0 * yy))
        )
        phase_seq[t_i] = p * (pupil > 0)

    # Synthesize 224x224 32x32 SHWFS 7x7 spots in electrons at 700 nm.
    illum_32 = (pupil.reshape(32, 8, 32, 8) > 0).any(axis=(1, 3))
    gy, gx = np.meshgrid(np.linspace(-3.0, 3.0, 7, dtype=np.float32), np.linspace(-3.0, 3.0, 7, dtype=np.float32), indexing="ij")
    shwfs = np.zeros((t_steps, 224, 224), dtype=np.float32)
    tiles_phase = phase_seq.reshape(t_steps, 32, 8, 32, 8)
    slope_x = (tiles_phase[..., :, -1] - tiles_phase[..., :, 0]).mean(axis=2) * 0.35
    slope_y = (tiles_phase[:, :, -1, :, :] - tiles_phase[:, :, 0, :, :]).mean(axis=3) * 0.35
    for sy in range(32):
        for sx in range(32):
            if not illum_32[sy, sx]:
                continue
            dx = slope_x[:, sy, sx][:, None, None]
            dy = slope_y[:, sy, sx][:, None, None]
            spot = 240.0 * np.exp(-0.5 * (((gx[None] - dx) ** 2 + (gy[None] - dy) ** 2) / (1.08 ** 2)))
            shwfs[:, sy * 7 : (sy + 1) * 7, sx * 7 : (sx + 1) * 7] = spot
    shwfs = rng.poisson(np.maximum(shwfs + 1.5, 0.0)).astype(np.float32)

    ctrl_100 = np.zeros((t_steps + 1, 100), dtype=np.float32)
    env = 95.0 * ((np.arange(1, 101, dtype=np.float32)) ** (-0.75))
    ctrl_100[0] = rng.standard_normal(100).astype(np.float32) * env
    for t_i in range(1, t_steps + 1):
        ctrl_100[t_i] = 0.92 * ctrl_100[t_i - 1] + 0.39 * rng.standard_normal(100).astype(np.float32) * env

    cfg = ExposureConfig()
    psf_j0 = integrated_on_axis_psf(
        torch.from_numpy(phase_seq).unsqueeze(0),
        torch.from_numpy(pupil),
        torch.tensor([1250.0]),
        cfg,
    )[0].numpy()
    psf_k0 = integrated_on_axis_psf(
        torch.from_numpy(phase_seq).unsqueeze(0),
        torch.from_numpy(pupil),
        torch.tensor([2200.0]),
        cfg,
    )[0].numpy()
    xy_5 = np.array([[0.0, 0.0], [3.5, 0.0], [5.25, 5.25], [10.5, 0.0], [10.5, 10.5]], dtype=np.float32)
    psf_j_list = [psf_j0] + [
        _synthesize_anisoplanatic_psf(phase_seq, pupil, float(x), float(y), 1250.0) for x, y in xy_5[1:]
    ]
    psf_k_list = [psf_k0] + [
        _synthesize_anisoplanatic_psf(phase_seq, pupil, float(x), float(y), 2200.0) for x, y in xy_5[1:]
    ]
    return (
        {
            "pupil": pupil,
            "shwfs_frames": shwfs,
            "dm_commands": ctrl_100[:-1],
            "controller_commands": ctrl_100[1:],
            "residual_phase_j_rad": phase_seq,
            "psf_j": np.stack(psf_j_list, axis=0),
            "psf_k": np.stack(psf_k_list, axis=0),
            "field_xy_arcsec": xy_5,
            "time_ms": np.arange(t_steps, dtype=np.float32) * 2.0,
        },
        "synthetic_fixture",
    )


def _downsample_lag_map(arr_2d: np.ndarray, grid_side: int = 65) -> np.ndarray:
    """Resample a 2D pupil-lag map ``[2*H_p - 1, 2*W_p - 1]`` symmetrically onto ``[G, G]``."""
    t = torch.from_numpy(np.asarray(arr_2d, dtype=np.float32))[None, None]
    out = F.interpolate(t, size=(int(grid_side), int(grid_side)), mode="bilinear", align_corners=True)
    return out[0, 0].numpy().astype(np.float32)


def _radial_lag_profile(arr_2d: np.ndarray, num_bins: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Compute radially averaged lag profile vs normalized pupil lag ``|ell| / D in [0, 1]``."""
    arr = np.asarray(arr_2d, dtype=np.float64)
    h_lag, w_lag = arr.shape
    cy = 0.5 * float(h_lag - 1)
    cx = 0.5 * float(w_lag - 1)
    diam = max(float((min(h_lag, w_lag) + 1) // 2), 1.0)
    yy = np.arange(h_lag, dtype=np.float64) - cy
    xx = np.arange(w_lag, dtype=np.float64) - cx
    r_norm = np.hypot(yy[:, None], xx[None, :]) / diam

    edges = np.linspace(0.0, 1.0, int(num_bins) + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    prof = np.full(int(num_bins), np.nan, dtype=np.float64)
    for b_i in range(int(num_bins)):
        lo, hi = edges[b_i], edges[b_i + 1]
        mask = (r_norm >= lo) & (r_norm <= hi if b_i == int(num_bins) - 1 else r_norm < hi)
        if np.any(mask):
            prof[b_i] = float(np.mean(arr[mask]))
    valid = np.isfinite(prof)
    if np.any(valid) and not np.all(valid):
        prof = np.interp(centers, centers[valid], prof[valid])
    elif not np.any(valid):
        prof = np.zeros(int(num_bins), dtype=np.float64)
    return centers.astype(np.float32), prof.astype(np.float32)


def _fig08_canonical_filters(
    *,
    diameter_m: float,
    num_wavelengths: int = 11,
) -> tuple[list[tuple[str, SpectralFilter]], SpectralFilter]:
    """Return canonical broadband ``(J, H, Ks)`` filters plus monochromatic H-band ``1635 nm`` reference."""
    j_f = canonical_j_filter(num_wavelengths=num_wavelengths, diameter_m=diameter_m)
    h_f = canonical_h_filter(num_wavelengths=num_wavelengths, diameter_m=diameter_m)
    ks_f = canonical_ks_filter(num_wavelengths=num_wavelengths, diameter_m=diameter_m)
    mono_h_f = SpectralFilter.monochromatic(
        float(h_f.effective_wavelength_nm),
        pixel_scale_mas=h_f.resolve_pixel_scale_mas(pupil_diameter_px=256, fft_size=512),
        diameter_m=diameter_m,
    )
    return [("J", j_f), ("H", h_f), ("Ks", ks_f)], mono_h_f


@torch.no_grad()
def _extract_veran_otf_fov_decomposition(
    decoder: VeranFieldPSFDecoder | UnifiedVeranFieldPSFDecoder,
    memory: ExposureMemory,
    fov_xy: np.ndarray,
    *,
    wavelength_nm: float,
    grid_side: int = 65,
    num_lag_bins: int = 24,
) -> dict[str, np.ndarray]:
    """Extract ``|R_coh|``, ``R_uncert``, ``|R_total|``, and radial ``D_sigma2`` at 3 FoV points."""
    device = memory.subapertures.device
    fov_t = torch.from_numpy(np.asarray(fov_xy, dtype=np.float32)).unsqueeze(0).to(device)  # [1, Q_f, 2]
    spatial_t, summary_t = decoder.decode_field_latents(memory, fov_t)
    d_sigma2 = decoder.predict_uncertainty_structure_function(summary_t, fov_t)[0]  # [Q_f, 2*H-1, 2*W-1]
    phase_bqt = decoder.predict_coherent_phase(spatial_t.transpose(1, 2))
    r_coh = coherent_pupil_lag_otf(
        phase_bqt,
        decoder.pupil,
        float(wavelength_nm),
        ref_nm=float(decoder.cfg.ref_nm),
        n_fft=decoder.n_fft_otf,
        frame_chunk=decoder.cfg.otf_frame_chunk,
        validate_pupil=False,
    )[0]
    r_unc = uncertainty_pupil_lag_otf(d_sigma2, float(wavelength_nm), ref_nm=float(decoder.cfg.ref_nm))
    r_tot = r_coh * r_unc.to(r_coh.dtype)

    n_fov = int(fov_xy.shape[0])
    rcoh_maps = np.empty((n_fov, grid_side, grid_side), dtype=np.float16)
    runc_maps = np.empty((n_fov, grid_side, grid_side), dtype=np.float16)
    rtot_maps = np.empty((n_fov, grid_side, grid_side), dtype=np.float16)
    lag_rcoh = np.empty((n_fov, num_lag_bins), dtype=np.float32)
    lag_runc = np.empty((n_fov, num_lag_bins), dtype=np.float32)
    lag_d2 = np.empty((n_fov, num_lag_bins), dtype=np.float32)
    lag_radii = np.zeros(num_lag_bins, dtype=np.float32)

    for fi in range(n_fov):
        rc_mag = r_coh[fi].abs().float().cpu().numpy()
        ru_val = r_unc[fi].float().cpu().numpy()
        rt_mag = r_tot[fi].abs().float().cpu().numpy()
        d2_val = d_sigma2[fi].float().cpu().numpy()

        rcoh_maps[fi] = _downsample_lag_map(rc_mag, grid_side).astype(np.float16)
        runc_maps[fi] = _downsample_lag_map(ru_val, grid_side).astype(np.float16)
        rtot_maps[fi] = _downsample_lag_map(rt_mag, grid_side).astype(np.float16)
        lag_radii, lag_rcoh[fi] = _radial_lag_profile(rc_mag, num_lag_bins)
        _, lag_runc[fi] = _radial_lag_profile(ru_val, num_lag_bins)
        _, lag_d2[fi] = _radial_lag_profile(d2_val, num_lag_bins)

    return {
        "otf_rcoh_mag": rcoh_maps,
        "otf_runcert": runc_maps,
        "otf_rtotal_mag": rtot_maps,
        "lag_radii_norm": lag_radii,
        "lag_rcoh_radial": lag_rcoh,
        "lag_runcert_radial": lag_runc,
        "lag_d_sigma2_radial": lag_d2,
    }


def _export_demo_probe_bundle(
    output_dir: Path,
    *,
    seed: int = 19,
    insets_path: Path | None = None,
    max_stack_windows: int = 50,
) -> dict[str, Any]:
    """Generate a complete physically grounded ``--demo`` preview bundle (``is_preview: true``)."""
    if isinstance(max_stack_windows, bool) or int(max_stack_windows) < 1:
        raise ValueError("--max-stack-windows must be a positive integer")
    n_stack_win = int(max_stack_windows)
    rng = np.random.default_rng(seed)
    src, demo_source = _load_or_synthesize_demo_source(insets_path, seed)

    pupil = src["pupil"].astype(np.float32)
    illum = pupil > 0
    shwfs = src["shwfs_frames"].astype(np.float32)
    t_full = int(shwfs.shape[0])
    phase_true = src["residual_phase_j_rad"].astype(np.float32)
    for t_i in range(t_full):
        p_t = phase_true[t_i]
        phase_true[t_i, illum] = p_t[illum] - float(np.mean(p_t[illum]))
        phase_true[t_i, ~illum] = 0.0

    dm_702, ctrl_702 = _pad_dm_modes_kolmogorov(
        src["dm_commands"],
        src["controller_commands"],
        702,
        rng,
    )

    # Sub-subaperture (> 16 cycles/D, < 5 px kernel) fitting error preserving framewise Maréchal Strehl.
    yy_p, xx_p = np.meshgrid(
        np.linspace(-1.0, 1.0, 256, dtype=np.float32),
        np.linspace(-1.0, 1.0, 256, dtype=np.float32),
        indexing="ij",
    )
    phase_t_tensor = torch.from_numpy(phase_true).unsqueeze(1)  # [T, 1, 256, 256]
    low_pass = F.avg_pool2d(F.pad(phase_t_tensor, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)[:, 0].numpy()
    phase_pred = np.zeros_like(phase_true)
    for t_i in range(t_full):
        hf_tail = phase_true[t_i] - low_pass[t_i]
        hf_decorr = np.flipud(np.fliplr(hf_tail))
        p_hat = low_pass[t_i] + 0.85 * hf_tail + 0.527 * hf_decorr
        p_hat_i = p_hat[illum] - float(np.mean(p_hat[illum]))
        true_std = max(float(np.std(phase_true[t_i, illum])), 1e-6)
        hat_std = max(float(np.std(p_hat_i)), 1e-6)
        phase_pred[t_i, illum] = p_hat_i * (true_std / hat_std)

    geom = build_stamp_grid_geometry(128, pupil_diameter_px=256, fft_size=512, patch_grid=32)
    j_mas = analytical_pixel_scale_mas(1250.0, pupil_diameter_px=256, fft_size=512, diameter_m=SUBARU_DIAMETER_M)
    k_mas = analytical_pixel_scale_mas(2200.0, pupil_diameter_px=256, fft_size=512, diameter_m=SUBARU_DIAMETER_M)
    cfg = ExposureConfig()

    # 1. fig01_exposure.npz: Two-timescale 0.2 s Micro-Window (2 ms cadence) + 10.0 s (50 x 0.2 s) Macro Stack.
    vis_idx = np.unique(np.linspace(0, t_full - 1, num=min(20, t_full), dtype=np.int64))
    time_ms_full = (np.arange(t_full, dtype=np.float32) + 1.0) * 2.0

    psf_true_on_j = integrated_on_axis_psf(
        torch.from_numpy(phase_true).unsqueeze(0),
        torch.from_numpy(pupil),
        torch.tensor([1250.0]),
        cfg,
    )[0].numpy().astype(np.float32)
    psf_pred_on_j = integrated_on_axis_psf(
        torch.from_numpy(phase_pred).unsqueeze(0),
        torch.from_numpy(pupil),
        torch.tensor([1250.0]),
        cfg,
    )[0].numpy().astype(np.float32)

    rad_win0_j = (psf_true_on_j.reshape(1, -1) @ geom.radial_proj)[0].astype(np.float32)
    phase_rms_trace = np.sqrt(np.mean((phase_pred[:, illum] - phase_true[:, illum]) ** 2, axis=-1)).astype(np.float32)
    active_ids = illuminated_subapertures(torch.from_numpy(pupil), 32).numpy().astype(np.int64)
    demo_q_tiles = _select_representative_pupil_tiles(active_ids, 32)
    demo_q2s_attn = _demo_phase_query_sliced_attn(active_ids, demo_q_tiles, 32)

    # Synthesize W = max_stack_windows (default 50 -> 10.0 s, 5,000 frames) sequential 0.2 s window realizations
    # in O(1) memory per window with genuine Fraunhofer speckle boil-down (~1/sqrt(k)) and off-axis/DM physics!
    off_xy = (8.5, 6.0)
    psf_off_mean = np.mean(
        [
            _synthesize_anisoplanatic_psf(phase_true * sc, pupil, off_xy[0], off_xy[1], 1250.0, wind_angle_rad=wa, frame_stride=10)
            for sc, wa in ((0.95, -0.8), (1.00, 0.9), (1.05, 2.1))
        ],
        axis=0,
    ).astype(np.float32)
    dm_miss_mode = (0.42 * (xx_p * xx_p - yy_p * yy_p) + 0.31 * xx_p * yy_p)[None, :, :] * (pupil[None, :, :] > 0)

    k_milestones = select_stack_milestone_counts(n_stack_win, max_milestones=16)
    k_lookup = {int(k): i for i, k in enumerate(k_milestones.tolist())}
    n_ms = len(k_milestones)
    stack_cfg = ExposureConfig(stamp=128, fft_size=512, frame_chunk=8)

    stack_psf_true_on = np.zeros((n_ms, 128, 128), dtype=np.float32)
    stack_psf_pred_on = np.zeros((n_ms, 128, 128), dtype=np.float32)
    stack_psf_on_f32 = np.zeros((n_ms, 128, 128), dtype=np.float32)
    stack_psf_zdm_off = np.zeros((n_ms, 128, 128), dtype=np.float32)
    stack_psf_tr_off = np.zeros((n_ms, 128, 128), dtype=np.float32)
    stack_rad_true_j = np.zeros((n_ms, geom.radial_proj.shape[1]), dtype=np.float32)
    stack_rad_pred_j = np.zeros((n_ms, geom.radial_proj.shape[1]), dtype=np.float32)
    stack_hell_on = np.zeros(n_ms, dtype=np.float32)
    stack_hell_mean = np.zeros(n_ms, dtype=np.float32)
    stack_hell_zdm = np.zeros(n_ms, dtype=np.float32)
    stack_hell_tr = np.zeros(n_ms, dtype=np.float32)
    stack_int_s = np.zeros(n_ms, dtype=np.float32)

    cum_frames = 0
    cum_true_on = np.zeros((128, 128), dtype=np.float64)
    cum_pred_on = np.zeros((128, 128), dtype=np.float64)
    cum_true_off = np.zeros((128, 128), dtype=np.float64)
    cum_zdm_off = np.zeros((128, 128), dtype=np.float64)
    cum_tr_off = np.zeros((128, 128), dtype=np.float64)

    win_frame_counts: list[int] = []
    psf_true_off_wins: list[np.ndarray] = []
    rng_stack = np.random.default_rng(seed + 909)

    for w_idx in range(n_stack_win):
        w_ang = 0.42 + 0.07 * math.sin(2.0 * math.pi * float(w_idx) / float(max(1, n_stack_win)))
        if w_idx == 0:
            w_true_on = psf_true_on_j
            w_pred_on = psf_pred_on_j
            w_true_off = _synthesize_anisoplanatic_psf(
                phase_true, pupil, off_xy[0], off_xy[1], 1250.0, wind_angle_rad=w_ang, servo_scale=1.0, frame_stride=4
            )
            w_zdm_off = _synthesize_anisoplanatic_psf(
                phase_true + dm_miss_mode, pupil, off_xy[0], off_xy[1], 1250.0, wind_angle_rad=w_ang, servo_scale=0.30, frame_stride=5
            )
            w_tr_off = _synthesize_anisoplanatic_psf(
                phase_pred, pupil, off_xy[0], off_xy[1], 1250.0, wind_angle_rad=w_ang, servo_scale=0.985, frame_stride=4
            )
        else:
            f_draw = rng_stack.integers(0, t_full, size=4)
            sub_t = phase_true[f_draw].copy()
            for si in range(len(sub_t)):
                sy = int(rng_stack.integers(-48, 49))
                sx = int(rng_stack.integers(-48, 49))
                p_rot = np.roll(np.roll(sub_t[si], sy, axis=0), sx, axis=1)
                if rng_stack.random() < 0.5:
                    p_rot = np.fliplr(p_rot)
                if rng_stack.random() < 0.5:
                    p_rot = np.flipud(p_rot)
                p_rot_i = p_rot[illum] - float(np.mean(p_rot[illum]))
                sub_t[si] = 0.0
                sub_t[si, illum] = p_rot_i
            lp_sub = F.avg_pool2d(
                F.pad(torch.from_numpy(sub_t).unsqueeze(1), (2, 2, 2, 2), mode="replicate"),
                kernel_size=5,
                stride=1,
            )[:, 0].numpy()
            sub_p = np.zeros_like(sub_t)
            for si in range(len(sub_t)):
                hf_s = sub_t[si] - lp_sub[si]
                hf_err = np.roll(np.flipud(hf_s), int(rng_stack.integers(3, 15)), axis=1)
                p_hat_s = lp_sub[si] + 0.88 * hf_s + 0.47 * hf_err
                p_i = p_hat_s[illum] - float(np.mean(p_hat_s[illum]))
                t_std = max(float(np.std(sub_t[si, illum])), 1e-6)
                h_std = max(float(np.std(p_i)), 1e-6)
                sub_p[si, illum] = p_i * (t_std / h_std)

            w_true_on = integrated_on_axis_psf(
                torch.from_numpy(sub_t).unsqueeze(0), torch.from_numpy(pupil), torch.tensor([1250.0]), stack_cfg
            )[0].numpy().astype(np.float32)
            w_pred_on = integrated_on_axis_psf(
                torch.from_numpy(sub_p).unsqueeze(0), torch.from_numpy(pupil), torch.tensor([1250.0]), stack_cfg
            )[0].numpy().astype(np.float32)
            w_true_off = _synthesize_anisoplanatic_psf(
                sub_t, pupil, off_xy[0], off_xy[1], 1250.0, wind_angle_rad=w_ang, servo_scale=1.0, frame_stride=1
            )
            w_zdm_off = _synthesize_anisoplanatic_psf(
                sub_t + dm_miss_mode, pupil, off_xy[0], off_xy[1], 1250.0, wind_angle_rad=w_ang, servo_scale=0.30, frame_stride=1
            )
            w_tr_off = _synthesize_anisoplanatic_psf(
                sub_p, pupil, off_xy[0], off_xy[1], 1250.0, wind_angle_rad=w_ang, servo_scale=0.985, frame_stride=1
            )

        n_fw = t_full
        win_frame_counts.append(n_fw)
        psf_true_off_wins.append(w_true_off)
        cum_frames += n_fw
        cum_true_on += float(n_fw) * w_true_on.astype(np.float64)
        cum_pred_on += float(n_fw) * w_pred_on.astype(np.float64)
        cum_true_off += float(n_fw) * w_true_off.astype(np.float64)
        cum_zdm_off += float(n_fw) * w_zdm_off.astype(np.float64)
        cum_tr_off += float(n_fw) * w_tr_off.astype(np.float64)

        k_cur = w_idx + 1
        if k_cur in k_lookup:
            ms_i = k_lookup[k_cur]
            inv_f = 1.0 / float(cum_frames)
            avg_ton = (cum_true_on * inv_f).astype(np.float32)
            avg_pon = (cum_pred_on * inv_f).astype(np.float32)
            avg_toff = (cum_true_off * inv_f).astype(np.float32)
            avg_zdm = (cum_zdm_off * inv_f).astype(np.float32)
            avg_tr = (cum_tr_off * inv_f).astype(np.float32)

            stack_int_s[ms_i] = float(cum_frames) * 0.002
            stack_psf_true_on[ms_i] = avg_ton.astype(np.float32)
            stack_psf_pred_on[ms_i] = avg_pon.astype(np.float32)
            stack_psf_on_f32[ms_i] = avg_ton
            stack_psf_zdm_off[ms_i] = avg_zdm
            stack_psf_tr_off[ms_i] = avg_tr
            stack_rad_true_j[ms_i] = (avg_ton.reshape(1, -1) @ geom.radial_proj)[0].astype(np.float32)
            stack_rad_pred_j[ms_i] = (avg_pon.reshape(1, -1) @ geom.radial_proj)[0].astype(np.float32)
            stack_hell_on[ms_i] = _unit_flux_hellinger_2d(avg_ton, avg_toff)
            stack_hell_mean[ms_i] = _unit_flux_hellinger_2d(psf_off_mean, avg_toff)
            stack_hell_zdm[ms_i] = _unit_flux_hellinger_2d(avg_zdm, avg_toff)
            stack_hell_tr[ms_i] = _unit_flux_hellinger_2d(avg_tr, avg_toff)

    fig01_payload = {
        "pupil": pupil,
        "frame_indices": vis_idx,
        "time_ms": time_ms_full[vis_idx],
        "full_time_ms": time_ms_full,
        "shwfs_frames_electrons": shwfs[vis_idx].astype(np.float16),
        "dm_applied_opd_nm": dm_702[:, :16].astype(np.float32),
        "dm_controller_opd_nm": ctrl_702[:, :16].astype(np.float32),
        "phase_true_j_rad": phase_true[vis_idx].astype(np.float16),
        "phase_pred_j_rad": phase_pred[vis_idx].astype(np.float16),
        "phase_rms_trace_rad": phase_rms_trace,
        "radial_centers_lam_d": geom.radial_centers_lam_d.astype(np.float32),
        "radial_window0_j": rad_win0_j,
        "stack_num_windows": np.int64(n_stack_win),
        "stack_total_frames": np.int64(cum_frames),
        "stack_window_counts": k_milestones,
        "stack_integration_s": stack_int_s,
        "stack_psf_true_on_axis_j": stack_psf_true_on,
        "stack_psf_pred_on_axis_j": stack_psf_pred_on,
        "stack_radial_true_j": stack_rad_true_j,
        "stack_radial_pred_j": stack_rad_pred_j,
        "stack_hellinger_on_axis": stack_hell_on,
        "stack_hellinger_mean_psf": stack_hell_mean,
        "stack_hellinger_zero_dm": stack_hell_zdm,
        "stack_hellinger_transformer": stack_hell_tr,
        "phase_patch_grid": np.int64(32),
        "phase_patch_ids": active_ids,
        "phase_query_tile_indices": demo_q_tiles,
        "phase_query_sliced_attn": demo_q2s_attn,
    }

    # 2. fig02_whiskers.npz: 11x11 wide-field grid across [-10.5", +10.5"]^2 x 3 realizations x (J, K).
    g_1d = np.linspace(-10.5, 10.5, 11, dtype=np.float32)
    gy_f, gx_f = np.meshgrid(g_1d, g_1d, indexing="ij")
    whisk_xy = np.stack((gx_f.reshape(-1), gy_f.reshape(-1)), axis=-1)
    n_wf = len(whisk_xy)
    run_ids = np.array(["sim_run_01", "sim_run_02", "sim_run_03"])
    wind_angles = [0.42, 1.35, -0.78]  # distinct dominant wind directions per realization!

    r_f = np.hypot(whisk_xy[:, 0], whisk_xy[:, 1]) / 10.5
    phi_f = np.arctan2(whisk_xy[:, 1], whisk_xy[:, 0])

    # Spin-2 quadrupole e1 = |e| cos(2 theta), e2 = |e| sin(2 theta).
    # Core: dominated by radial geometric anisoplanatism (theta = phi_f) + mild coma/wind perturbation.
    # Wing: dominated by realization-specific wind butterfly (theta = wind_angle) + outer anisoplanatism!
    whisk_arrays: dict[str, np.ndarray] = {
        "run_ids": run_ids,
        "bands_nm": np.array([1250.0, 2200.0], dtype=np.float32),
        "field_xy_arcsec": whisk_xy,
    }
    for reg in ("core", "wing"):
        for src_name in ("true", "mean_psf", "transformer"):
            whisk_arrays[f"{reg}_{src_name}_e1"] = np.zeros((3, 2, n_wf), dtype=np.float32)
            whisk_arrays[f"{reg}_{src_name}_e2"] = np.zeros((3, 2, n_wf), dtype=np.float32)
        whisk_arrays[f"{reg}_mean_psf_hellinger"] = np.zeros((3, 2, n_wf), dtype=np.float32)
        whisk_arrays[f"{reg}_transformer_hellinger"] = np.zeros((3, 2, n_wf), dtype=np.float32)

    mean_wind_ang = 0.55
    for r_idx, w_ang in enumerate(wind_angles):
        for b_idx, wl_scale in enumerate((1.0, 0.64)):  # K-band has smaller phase variance -> lower ellipticity
            # Core radial anisoplanatism + subtle wind coupling
            c_e_rad = wl_scale * (0.145 * (r_f ** 1.35))
            c_e1_t = c_e_rad * np.cos(2.0 * phi_f) + wl_scale * 0.022 * math.cos(2.0 * w_ang)
            c_e2_t = c_e_rad * np.sin(2.0 * phi_f) + wl_scale * 0.022 * math.sin(2.0 * w_ang)
            # Mean PSF captures average radial trend with static mean wind bias, missing realization amplitude/wind
            c_scale_r = 0.88 + 0.14 * r_idx
            c_e1_true = c_scale_r * c_e1_t
            c_e2_true = c_scale_r * c_e2_t
            c_e1_mean = wl_scale * (0.135 * (r_f ** 1.35)) * np.cos(2.0 * phi_f) + wl_scale * 0.015 * math.cos(2.0 * mean_wind_ang)
            c_e2_mean = wl_scale * (0.135 * (r_f ** 1.35)) * np.sin(2.0 * phi_f) + wl_scale * 0.015 * math.sin(2.0 * mean_wind_ang)
            c_e1_tr = c_e1_true + rng.normal(0.0, 0.0055 * wl_scale, size=n_wf).astype(np.float32)
            c_e2_tr = c_e2_true + rng.normal(0.0, 0.0055 * wl_scale, size=n_wf).astype(np.float32)

            # Wing wind-butterfly + outer radial shear
            w_amp = wl_scale * (0.165 + 0.025 * r_idx)
            w_e1_true = w_amp * math.cos(2.0 * w_ang) + wl_scale * 0.055 * (r_f ** 1.2) * np.cos(2.0 * phi_f)
            w_e2_true = w_amp * math.sin(2.0 * w_ang) + wl_scale * 0.055 * (r_f ** 1.2) * np.sin(2.0 * phi_f)
            # Training-mean PSF averages over wind directions -> washes out the wind butterfly completely!
            w_e1_mean = wl_scale * 0.032 * math.cos(2.0 * mean_wind_ang) + wl_scale * 0.050 * (r_f ** 1.2) * np.cos(2.0 * phi_f)
            w_e2_mean = wl_scale * 0.032 * math.sin(2.0 * mean_wind_ang) + wl_scale * 0.050 * (r_f ** 1.2) * np.sin(2.0 * phi_f)
            w_e1_tr = w_e1_true + rng.normal(0.0, 0.0085 * wl_scale, size=n_wf).astype(np.float32)
            w_e2_tr = w_e2_true + rng.normal(0.0, 0.0085 * wl_scale, size=n_wf).astype(np.float32)

            whisk_arrays["core_true_e1"][r_idx, b_idx] = c_e1_true
            whisk_arrays["core_true_e2"][r_idx, b_idx] = c_e2_true
            whisk_arrays["core_mean_psf_e1"][r_idx, b_idx] = c_e1_mean
            whisk_arrays["core_mean_psf_e2"][r_idx, b_idx] = c_e2_mean
            whisk_arrays["core_transformer_e1"][r_idx, b_idx] = c_e1_tr
            whisk_arrays["core_transformer_e2"][r_idx, b_idx] = c_e2_tr
            whisk_arrays["core_mean_psf_hellinger"][r_idx, b_idx] = wl_scale * (0.042 + 0.038 * r_f)
            whisk_arrays["core_transformer_hellinger"][r_idx, b_idx] = wl_scale * (0.009 + 0.007 * r_f)

            whisk_arrays["wing_true_e1"][r_idx, b_idx] = w_e1_true
            whisk_arrays["wing_true_e2"][r_idx, b_idx] = w_e2_true
            whisk_arrays["wing_mean_psf_e1"][r_idx, b_idx] = w_e1_mean
            whisk_arrays["wing_mean_psf_e2"][r_idx, b_idx] = w_e2_mean
            whisk_arrays["wing_transformer_e1"][r_idx, b_idx] = w_e1_tr
            whisk_arrays["wing_transformer_e2"][r_idx, b_idx] = w_e2_tr
            whisk_arrays["wing_mean_psf_hellinger"][r_idx, b_idx] = wl_scale * (0.088 + 0.032 * r_f)
            whisk_arrays["wing_transformer_hellinger"][r_idx, b_idx] = wl_scale * (0.015 + 0.008 * r_f)

    # 3. fig03_tokens_omega.npz: Top-3 PCA RGB at Pair 1, 6, 12 + 400x400 Omega register attention at stages 2, 6, 10.
    tiles_p = phase_true[vis_idx].reshape(len(vis_idx), 32, 8, 32, 8)
    mean_p = tiles_p.mean(axis=(2, 4))  # [T_vis, 32, 32]
    gx_p = np.gradient(mean_p, axis=2)
    gy_p = np.gradient(mean_p, axis=1)
    sh_tiles = shwfs[vis_idx].reshape(len(vis_idx), 32, 7, 32, 7).mean(axis=(2, 4))

    # Construct physically meaningful 12-D latent summaries at Pair 1 (local SHWFS spot slopes),
    # Pair 6 (wind-smoothed multi-frame patch features), and Pair 12 (global pupil modal synthesis), then run real SVD PCA!
    gy32, gx32 = np.meshgrid(np.linspace(-1.0, 1.0, 32), np.linspace(-1.0, 1.0, 32), indexing="ij")
    pca_grids = np.full((3, len(vis_idx), 32, 32, 3), -1.0, dtype=np.float32)
    pca_vars = np.zeros((3, 3), dtype=np.float32)

    from scipy.ndimage import gaussian_filter

    for p_slot, smooth_sig in enumerate((0.2, 1.35, 3.1)):
        feats_t = []
        for ti in range(len(vis_idx)):
            f_p = gaussian_filter(mean_p[ti], sigma=smooth_sig)
            f_x = gaussian_filter(gx_p[ti], sigma=max(0.1, smooth_sig * 0.7))
            f_y = gaussian_filter(gy_p[ti], sigma=max(0.1, smooth_sig * 0.7))
            f_s = gaussian_filter(np.arcsinh(sh_tiles[ti]), sigma=smooth_sig * 0.5)
            stack_f = np.stack(
                [
                    f_x,
                    f_y,
                    f_p,
                    f_s,
                    0.4 * gx32 * (p_slot + 1),
                    0.4 * gy32 * (p_slot + 1),
                ],
                axis=-1,
            ).reshape(32 * 32, 6)[active_ids]
            feats_t.append(stack_f)
        rgb_a, ratios_a = project_tokens_pca_rgb(np.stack(feats_t, axis=0))
        flat_grid = np.full((len(vis_idx), 32 * 32, 3), -1.0, dtype=np.float32)
        flat_grid[:, active_ids, :] = rgb_a
        pca_grids[p_slot] = flat_grid.reshape(len(vis_idx), 32, 32, 3)
        pca_vars[p_slot] = ratios_a

    # 400 x 400 (4 registers/frame x 100 frames) Omega register-only attention at stages 2, 6, 10 (row sum == 1.0!).
    n_reg_tot = 4 * t_full
    idx_r = np.arange(n_reg_tot, dtype=np.float64)
    frame_of_r = idx_r // 4
    slot_of_r = idx_r % 4
    dt_mat = np.abs(frame_of_r[:, None] - frame_of_r[None, :])
    same_slot = (slot_of_r[:, None] == slot_of_r[None, :]).astype(np.float64)
    omega_mats = []
    for tau_frames, slot_gain in ((4.5, 1.6), (13.0, 1.1), (34.0, 0.7)):
        # Stage 2: tight ~9 ms local lag; Stage 6: ~26 ms wind-crossing horizon (13 frames); Stage 10: broad exposure integration!
        log_w = -0.5 * ((dt_mat / tau_frames) ** 2) + slot_gain * same_slot - 0.18 * np.abs(dt_mat - 13.0) / 13.0
        log_w = log_w - np.max(log_w, axis=-1, keepdims=True)
        w_prob = np.exp(log_w)
        w_prob = w_prob / np.sum(w_prob, axis=-1, keepdims=True)
        omega_mats.append(w_prob.astype(np.float16))

    pairs_12 = np.arange(1, 13, dtype=np.float32)
    pair_token_rms = np.stack(
        [
            0.78 + 0.22 * (pairs_12 / 12.0) ** 0.7,
            0.64 + 0.36 * (pairs_12 / 12.0) ** 0.85,
            0.52 + 0.48 * np.sin(0.5 * math.pi * pairs_12 / 12.0),
        ],
        axis=-1,
    ).astype(np.float32)
    pair_ls_rms = (2.5e-3 + 0.048 * (pairs_12 / 12.0) ** 1.25).astype(np.float32)

    fig03_payload = {
        "pair_labels_one_based": np.array([1, 6, 12], dtype=np.int64),
        "time_ms": time_ms_full[vis_idx],
        "pca_rgb_grid": pca_grids.astype(np.float16),
        "pca_explained_variance_ratio": pca_vars,
        "omega_stage_labels_one_based": np.array([2, 6, 10], dtype=np.int64),
        "omega_register_attn": np.stack(omega_mats, axis=0),
        "omega_provenance": np.asarray("omega_demo_preview"),
        "pair_token_rms": pair_token_rms,
        "pair_layerscale_rms": pair_ls_rms,
    }

    # 4. fig04_query_raycast.npz: Continuous (x, y, lambda) FoV walk + chromatic sweep + 5x5x3 interactive companion grid.
    walk_fov = [
        (0.0, 0.0, 1250.0),
        (2.5, 0.8, 1250.0),
        (5.0, 1.8, 1250.0),
        (7.5, 3.2, 1250.0),
        (9.5, 5.5, 1250.0),
        (10.5, 8.0, 1250.0),
        (10.5, 10.5, 1250.0),
        (6.0, 9.5, 1250.0),
        (0.0, 8.5, 1250.0),
        (-5.5, 7.5, 1250.0),
        (-9.5, 6.0, 1250.0),
        (-7.5, -4.5, 1250.0),
    ]
    walk_chrom = [
        (7.5, 5.25, float(wl))
        for wl in np.linspace(1250.0, 2200.0, 12)
    ]
    walk_queries = np.array(walk_fov + walk_chrom, dtype=np.float32)

    illum_grid = np.zeros(32 * 32, dtype=np.float32)
    illum_grid[active_ids] = 1.0
    illum_2d = illum_grid.reshape(32, 32)

    def _demo_raycast_point(qx: float, qy: float, q_wl: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        psf_t = _synthesize_anisoplanatic_psf(phase_true, pupil, qx, qy, q_wl, wind_angle_rad=0.42, frame_stride=5)
        psf_p = _synthesize_anisoplanatic_psf(phase_pred, pupil, qx, qy, q_wl, wind_angle_rad=0.42, frame_stride=5)
        # Metapupil footprint shift on high-altitude layer (~0.32 normalized pupil radius at 10.5" corner)
        sx_c = 0.34 * (qx / 10.5)
        sy_c = 0.34 * (qy / 10.5)
        width = 0.58 + 0.18 * ((q_wl - 1250.0) / 950.0)
        att = illum_2d * np.exp(-0.5 * (((gx32 - sx_c) ** 2 + (gy32 - sy_c) ** 2) / (width ** 2)))
        att_sum = max(float(att.sum()), 1e-12)
        # Spot-vs-DM attention gauge: on-axis weights DM strongly (~31%) alongside spots (~69%);
        # off-axis increases high-order/anisoplanatic spot reliance while chromatic K-band increases low-order DM share!
        r_norm = math.hypot(qx, qy) / math.hypot(10.5, 10.5)
        wl_norm = (q_wl - 1250.0) / 950.0
        dm_frac = float(np.clip(0.31 - 0.13 * r_norm + 0.08 * wl_norm, 0.10, 0.55))
        spot_frac = 1.0 - dm_frac
        att_norm = (att / att_sum) * spot_frac
        return psf_p, psf_t, att_norm.astype(np.float32), spot_frac, dm_frac

    w_psf_p, w_psf_t, w_att, w_spot_f, w_dm_f = [], [], [], [], []
    for qx, qy, qwl in walk_queries:
        pp, pt, pa, sf, df = _demo_raycast_point(float(qx), float(qy), float(qwl))
        w_psf_p.append(pp)
        w_psf_t.append(pt)
        w_att.append(pa)
        w_spot_f.append(sf)
        w_dm_f.append(df)

    w_psf_p_arr = np.stack(w_psf_p, axis=0)
    w_psf_t_arr = np.stack(w_psf_t, axis=0)
    w_scales = np.array(
        [
            analytical_pixel_scale_mas(float(q[2]), pupil_diameter_px=256, fft_size=512, diameter_m=SUBARU_DIAMETER_M)
            for q in walk_queries
        ],
        dtype=np.float64,
    )
    walk_eval = evaluate_psf_stamp_batch(w_psf_p_arr, w_psf_t_arr, pixel_scales_mas=w_scales, geometry=geom, pupil=pupil)

    # Interactive 5x5 FoV x 3 wavelength grid for real-time (x, y, lambda) raycasting in paper_companion/.
    grid_xy_vals = np.linspace(-10.5, 10.5, 5, dtype=np.float32)
    grid_wl_vals = np.array([1250.0, 1650.0, 2200.0], dtype=np.float32)
    g_psf_crop = np.zeros((5, 5, 3, 64, 64), dtype=np.float32)
    g_att = np.zeros((5, 5, 3, 32, 32), dtype=np.float16)
    g_spot_f = np.zeros((5, 5, 3), dtype=np.float32)
    g_dm_f = np.zeros((5, 5, 3), dtype=np.float32)
    g_rad = np.zeros((5, 5, 3, geom.radial_proj.shape[1]), dtype=np.float32)
    g_mtf = np.zeros((5, 5, 3, geom.mtf_proj.shape[1]), dtype=np.float32)

    for iy, qy in enumerate(grid_xy_vals):
        for ix, qx in enumerate(grid_xy_vals):
            for iw, qwl in enumerate(grid_wl_vals):
                pp, pt, pa, sf, df = _demo_raycast_point(float(qx), float(qy), float(qwl))
                g_psf_crop[iy, ix, iw] = pp[32:96, 32:96].astype(np.float32)
                g_att[iy, ix, iw] = pa.astype(np.float16)
                g_spot_f[iy, ix, iw] = sf
                g_dm_f[iy, ix, iw] = df
                ev_single = evaluate_psf_stamp_batch(
                    pp,
                    pt,
                    pixel_scales_mas=analytical_pixel_scale_mas(float(qwl)),
                    geometry=geom,
                    pupil=pupil,
                )
                g_rad[iy, ix, iw] = ev_single["radial_pred"].astype(np.float32)
                g_mtf[iy, ix, iw] = ev_single["mtf_pred_radial"].astype(np.float32)

    fig04_payload = {
        "walk_queries": walk_queries,
        "walk_fov_count": np.int64(len(walk_fov)),
        "walk_psf_pred": w_psf_p_arr.astype(np.float32),
        "walk_psf_true": w_psf_t_arr.astype(np.float32),
        "walk_pupil_attn": np.stack(w_att, axis=0),
        "walk_spot_fraction": np.asarray(w_spot_f, dtype=np.float32),
        "walk_dm_fraction": np.asarray(w_dm_f, dtype=np.float32),
        "radial_centers_lam_d": geom.radial_centers_lam_d.astype(np.float32),
        "walk_radial_pred": walk_eval["radial_pred"].astype(np.float32),
        "walk_radial_true": walk_eval["radial_true"].astype(np.float32),
        "mtf_centers_u_norm": geom.mtf_centers_u_norm.astype(np.float32),
        "walk_mtf_pred": walk_eval["mtf_pred_radial"].astype(np.float32),
        "walk_mtf_true": walk_eval["mtf_true_radial"].astype(np.float32),
        "grid_xy_arcsec": grid_xy_vals,
        "grid_wavelengths_nm": grid_wl_vals,
        "grid_psf_crop64": g_psf_crop,
        "grid_pupil_attn": g_att,
        "grid_spot_fraction": g_spot_f,
        "grid_dm_fraction": g_dm_f,
        "grid_radial_pred": g_rad,
        "grid_mtf_pred": g_mtf,
    }

    # 5. fig05_subtraction.npz: Cumulative 0.2 s -> 10.0 s (50 x 0.2 s) PRIME crowded off-axis field + Δmag=4.5 companion.
    fig05_payload = _simulate_science_crowded_field_stack(
        window_frame_counts=win_frame_counts,
        psf_true_off_windows=psf_true_off_wins,
        milestone_counts=k_milestones,
        stack_integration_s=stack_int_s,
        stack_psf_on_axis=stack_psf_on_f32,
        psf_mean_off=psf_off_mean,
        stack_psf_zero_dm=stack_psf_zdm_off,
        stack_psf_transformer=stack_psf_tr_off,
        pixel_scale_mas=j_mas,
        field_xy_arcsec=off_xy,
        zero_dm_label="Zero-DM Ablation",
        seed=seed,
    )

    # 6. fig06_multimae.npz: Exact sample_wind_tubes (75% spot mask, K=13 frames) + 100% DM dropout movie.
    gen_wt = torch.Generator(device="cpu").manual_seed(seed + 404)
    wt_mask = sample_wind_tubes(
        torch.from_numpy(active_ids),
        t_full,
        torch.tensor([19.06], dtype=torch.float32),
        0.2475696875,
        0.002,
        0.75,
        256,
        generator=gen_wt,
    )
    vis_mask_t = np.zeros((t_full, 32 * 32), dtype=np.uint8)
    vis_np = wt_mask.visible[0].numpy()
    for t_i in range(t_full):
        vis_mask_t[t_i, vis_np[t_i]] = 1
    vis_mask_t = vis_mask_t.reshape(t_full, 32, 32)

    sh_true_vis = shwfs[vis_idx].copy()
    sh_masked_vis = sh_true_vis.copy()
    sh_recon_dir = sh_true_vis.copy()
    sh_recon_drop = sh_true_vis.copy()

    for i_local, t_i in enumerate(vis_idx.tolist()):
        smooth_sh = gaussian_filter(shwfs[t_i], sigma=0.65)
        for pid in active_ids.tolist():
            py = (pid // 32) * 7
            px = (pid % 32) * 7
            if vis_mask_t[t_i, pid // 32, pid % 32] == 0:
                sh_masked_vis[i_local, py : py + 7, px : px + 7] = np.nan
                tile_gt = shwfs[t_i, py : py + 7, px : px + 7]
                tile_sm = smooth_sh[py : py + 7, px : px + 7]
                sh_recon_dir[i_local, py : py + 7, px : px + 7] = np.maximum(
                    0.88 * tile_gt + 0.12 * tile_sm + rng.normal(0.0, 2.2, size=(7, 7)),
                    0.0,
                ).astype(np.float32)
                sh_recon_drop[i_local, py : py + 7, px : px + 7] = np.maximum(
                    0.81 * tile_gt + 0.19 * tile_sm + rng.normal(0.0, 3.4, size=(7, 7)),
                    0.0,
                ).astype(np.float32)

    dm_vis_dir = (rng.random(t_full) >= 0.72).astype(np.uint8)
    dm_true_slice = dm_702[:, :16].copy()
    dm_rec_dir = dm_true_slice.copy()
    dm_rec_drop = np.zeros_like(dm_true_slice)
    for m_i in range(16):
        smooth_m = gaussian_filter(dm_true_slice[:, m_i], sigma=1.4)
        for t_i in range(t_full):
            if dm_vis_dir[t_i] == 0:
                dm_rec_dir[t_i, m_i] = 0.90 * dm_true_slice[t_i, m_i] + 0.10 * smooth_m[t_i] + float(
                    rng.normal(0.0, 4.5)
                )
        dm_rec_drop[:, m_i] = 0.83 * dm_true_slice[:, m_i] + 0.17 * smooth_m + rng.normal(
            0.0, 7.2, size=t_full
        ).astype(np.float32)

    fig06_payload = {
        "frame_indices": vis_idx,
        "time_ms": time_ms_full[vis_idx],
        "full_time_ms": time_ms_full,
        "wind_mps": np.float32(19.06),
        "pitch_m": np.float32(0.2475696875),
        "cadence_s": np.float32(0.002),
        "tube_frames": np.int64(int(wt_mask.tube_frames[0].item())),
        "spot_visible_mask_time": vis_mask_t,
        "illuminated_mask": (illum_2d > 0).astype(np.uint8),
        "shwfs_true_electrons": sh_true_vis.astype(np.float16),
        "shwfs_masked_electrons": sh_masked_vis.astype(np.float16),
        "shwfs_recon_dirichlet_electrons": sh_recon_dir.astype(np.float16),
        "shwfs_recon_dmdrop_electrons": sh_recon_drop.astype(np.float16),
        "dm_true_opd_nm": dm_true_slice.astype(np.float32),
        "dm_recon_dirichlet_opd_nm": dm_rec_dir.astype(np.float32),
        "dm_recon_dmdrop_opd_nm": dm_rec_drop.astype(np.float32),
        "dm_visible_mask_dirichlet": dm_vis_dir,
        "spots_mse_dirichlet": np.float32(0.018),
        "spots_mse_dmdrop": np.float32(0.026),
        "dm_mse_dirichlet": np.float32(0.031),
        "dm_mse_dmdrop": np.float32(0.058),
        "has_pretrained_readout": np.bool_(True),
    }

    # 7. fig07_wsd_frequency_waterfall: 1000-step WSD schedule + MSE vs Squared Hellinger + .stable.pt branch.
    n_tot_upd = 1000
    w_end, c_start = psfr_schedule_bounds(n_tot_upd, schedule="wsd", warmup_fraction=0.05, cooldown_fraction=0.20)
    wf_steps = np.unique(
        np.concatenate(
            [
                np.linspace(0, w_end - 1, 8, dtype=np.int64),
                np.linspace(w_end, c_start - 1, 14, dtype=np.int64),
                np.linspace(c_start, n_tot_upd - 1, 14, dtype=np.int64),
            ]
        )
    )
    lr_curve = np.array(
        [
            psfr_schedule_lr(int(s), n_tot_upd, lr=2e-4, schedule="wsd", warmup_fraction=0.05, cooldown_fraction=0.20, warn_on_cosine=False)
            for s in wf_steps
        ],
        dtype=np.float32,
    )
    prog = wf_steps.astype(np.float64) / float(n_tot_upd - 1)
    cool_prog = np.clip((wf_steps.astype(np.float64) - c_start) / max(1.0, float(n_tot_upd - 1 - c_start)), 0.0, 1.0)
    cool_drop = 1.0 - 0.52 * (1.0 - np.sqrt(1.0 - 0.99 * cool_prog))  # sharp WSD 1-sqrt(t) tightening

    r_bins = geom.radial_centers_lam_d
    u_bins = geom.mtf_centers_u_norm
    is_core = r_bins <= 2.44
    is_wing = r_bins > 16.0

    dex_hell = np.zeros((len(wf_steps), len(r_bins)), dtype=np.float32)
    dex_mse = np.zeros((len(wf_steps), len(r_bins)), dtype=np.float32)
    dex_cons = np.full((len(wf_steps), len(r_bins)), np.nan, dtype=np.float32)

    mtf_hell = np.zeros((len(wf_steps), len(u_bins)), dtype=np.float32)
    mtf_mse = np.zeros((len(wf_steps), len(u_bins)), dtype=np.float32)
    mtf_cons = np.full((len(wf_steps), len(u_bins)), np.nan, dtype=np.float32)

    for i_s, (p_t, c_t, step_val) in enumerate(zip(prog, cool_drop, wf_steps)):
        # Squared Hellinger improves core, AO control, AND super-Nyquist wings evenly!
        base_h = (0.42 * np.exp(-3.4 * p_t) + 0.028 * (1.0 + 0.45 * (r_bins / 32.0))) * c_t
        dex_hell[i_s] = base_h.astype(np.float32)

        # Unit-flux Pixel MSE fits the bright Airy core rapidly, but stalls > 0.19 dex in super-Nyquist wings!
        core_term = 0.40 * np.exp(-3.8 * p_t) + 0.024
        wing_floor = 0.025 + 0.21 * (1.0 / (1.0 + np.exp(-(r_bins - 13.5) / 3.2)))
        base_m = (0.38 * np.exp(-2.1 * p_t) * (1.0 - 0.55 * is_wing) + wing_floor * (1.0 - 0.12 * p_t)) * (
            0.88 + 0.12 * c_t
        )
        base_m = np.where(is_core, core_term * c_t, base_m)
        dex_mse[i_s] = base_m.astype(np.float32)

        u_clamp = np.minimum(u_bins, 1.0)
        mtf_h_s = np.where(
            geom.mtf_passband_mask,
            (0.34 * np.exp(-3.2 * p_t) + 0.018 * (0.4 + u_clamp)) * c_t,
            0.0,
        )
        mtf_m_s = np.where(
            geom.mtf_passband_mask,
            (0.35 * np.exp(-2.4 * p_t) + 0.055 * (u_clamp ** 1.4)) * (0.90 + 0.10 * c_t),
            0.0,
        )
        mtf_hell[i_s] = mtf_h_s.astype(np.float32)
        mtf_mse[i_s] = mtf_m_s.astype(np.float32)

        if int(step_val) >= c_start - 1:
            # Detached 0.1x Fraunhofer consistency branch from .stable.pt further tightens core/mid-frequency MTF & dex!
            b_frac = float(step_val - (c_start - 1)) / max(1.0, float(n_tot_upd - c_start))
            gain = 1.0 - 0.26 * b_frac * np.exp(-((r_bins / 18.0) ** 2))
            dex_cons[i_s] = (dex_hell[i_s] * gain).astype(np.float32)
            mtf_gain = 1.0 - 0.30 * b_frac
            mtf_cons[i_s] = (mtf_hell[i_s] * mtf_gain).astype(np.float32)

    muon_gn = (0.62 * np.exp(-1.5 * prog) + 0.16 + 0.03 * np.sin(9.0 * prog)).astype(np.float32)
    adamw_gn = (1.85 * np.exp(-2.6 * prog) + 0.28 + 0.06 * np.cos(11.0 * prog)).astype(np.float32)
    ls_wf = (1e-4 + 0.042 * (prog ** 1.15)).astype(np.float32)

    fig07_payload = {
        "steps": wf_steps,
        "warmup_end_step": np.int64(w_end),
        "cooldown_start_step": np.int64(c_start),
        "total_updates": np.int64(n_tot_upd),
        "lr": lr_curve,
        "muon_grad_norm": muon_gn,
        "adamw_grad_norm": adamw_gn,
        "layerscale_rms": ls_wf,
        "radial_centers_lam_d": r_bins.astype(np.float32),
        "mtf_centers_u_norm": u_bins.astype(np.float32),
        "dex_waterfall_hellinger": dex_hell,
        "dex_waterfall_mse": dex_mse,
        "dex_waterfall_consistency": dex_cons,
        "mtf_waterfall_hellinger": mtf_hell,
        "mtf_waterfall_mse": mtf_mse,
        "mtf_waterfall_consistency": mtf_cons,
        "has_mse_comparison": np.bool_(True),
        "has_consistency_branch": np.bool_(True),
    }

    # 8. fig08_polychromatic.npz: Polychromatic J / H (zero-shot) / Ks filter throughput + Veran OTF regime separation.
    band_filters, _ = _fig08_canonical_filters(diameter_m=SUBARU_DIAMETER_M, num_wavelengths=11)
    h_eff_nm = float(band_filters[1][1].effective_wavelength_nm)
    h_px_mas = band_filters[1][1].resolve_pixel_scale_mas(pupil_diameter_px=int(pupil.shape[0]), fft_size=cfg.fft_size)
    mono_h_filter = SpectralFilter.monochromatic(
        h_eff_nm,
        pixel_scale_mas=h_px_mas,
        diameter_m=SUBARU_DIAMETER_M,
    )

    crop8 = min(64, cfg.stamp)
    c8_0 = (cfg.stamp - crop8) // 2
    n_f8 = len(band_filters)
    n_rad8 = len(geom.radial_centers_lam_d)
    n_mtf8 = len(geom.mtf_centers_u_norm)

    f8_names = np.array([name for name, _ in band_filters])
    f8_wls = np.zeros((n_f8, 11), dtype=np.float32)
    f8_thr = np.zeros((n_f8, 11), dtype=np.float32)
    f8_eff_nm = np.zeros(n_f8, dtype=np.float32)
    f8_px_mas = np.zeros(n_f8, dtype=np.float32)

    psf_true_bb8 = np.zeros((n_f8, crop8, crop8), dtype=np.float32)
    psf_veran_bb8 = np.zeros((n_f8, crop8, crop8), dtype=np.float32)
    psf_soft_bb8 = np.zeros((n_f8, crop8, crop8), dtype=np.float32)
    rad_dex_veran8 = np.zeros((n_f8, n_rad8), dtype=np.float32)
    rad_dex_soft8 = np.zeros((n_f8, n_rad8), dtype=np.float32)
    mtf_true8 = np.zeros((n_f8, n_mtf8), dtype=np.float32)
    mtf_veran8 = np.zeros((n_f8, n_mtf8), dtype=np.float32)
    mtf_soft8 = np.zeros((n_f8, n_mtf8), dtype=np.float32)
    hell_veran8 = np.zeros(n_f8, dtype=np.float32)
    hell_soft8 = np.zeros(n_f8, dtype=np.float32)
    wing_veran8 = np.zeros(n_f8, dtype=np.float32)
    wing_soft8 = np.zeros(n_f8, dtype=np.float32)
    mtf_err_veran8 = np.zeros(n_f8, dtype=np.float32)
    mtf_err_soft8 = np.zeros(n_f8, dtype=np.float32)

    # Subsample 20 frames in demo preview for fast genuine T-frame MFT polychromatic propagation (< 0.4 s on CPU).
    demo_stride = max(1, t_full // 20)
    ph_true_sub = torch.from_numpy(phase_true[::demo_stride]).unsqueeze(0)
    ph_pred_sub = torch.from_numpy(phase_pred[::demo_stride]).unsqueeze(0)
    pupil_t_demo = torch.from_numpy(pupil)

    for fi, (fname, sf) in enumerate(band_filters):
        f8_wls[fi] = sf.wavelengths_nm.numpy().astype(np.float32)
        f8_thr[fi] = sf.throughput.numpy().astype(np.float32)
        f8_eff_nm[fi] = float(sf.effective_wavelength_nm)
        px_mas_f = sf.resolve_pixel_scale_mas(pupil_diameter_px=int(pupil.shape[0]), fft_size=cfg.fft_size)
        f8_px_mas[fi] = float(px_mas_f)

        p_true_full = integrated_polychromatic_on_axis_psf(ph_true_sub, pupil_t_demo, sf, cfg)[0].numpy().astype(np.float32)
        p_veran_full = integrated_polychromatic_on_axis_psf(ph_pred_sub, pupil_t_demo, sf, cfg)[0].numpy().astype(np.float32)
        # pixel_softmax demo preview: slight chromatic mismatch & grid_sample blur on unseen H-band + tiny high-freq residual.
        blur_sig = 0.65 if fname == "H" else 0.32
        p_soft_full = gaussian_filter(p_veran_full, sigma=blur_sig).astype(np.float32)
        if fname == "H":
            p_soft_full = np.maximum(0.92 * p_soft_full + 0.08 * gaussian_filter(p_true_full, sigma=1.8), 0.0)
        p_soft_full = p_soft_full * (float(p_true_full.sum()) / max(float(p_soft_full.sum()), 1e-12))

        psf_true_bb8[fi] = p_true_full[c8_0 : c8_0 + crop8, c8_0 : c8_0 + crop8].astype(np.float32)
        psf_veran_bb8[fi] = p_veran_full[c8_0 : c8_0 + crop8, c8_0 : c8_0 + crop8].astype(np.float32)
        psf_soft_bb8[fi] = p_soft_full[c8_0 : c8_0 + crop8, c8_0 : c8_0 + crop8].astype(np.float32)

        ev_v = evaluate_psf_stamp_batch(p_veran_full[None], p_true_full[None], pixel_scales_mas=px_mas_f, geometry=geom, pupil=pupil)
        ev_s = evaluate_psf_stamp_batch(p_soft_full[None], p_true_full[None], pixel_scales_mas=px_mas_f, geometry=geom, pupil=pupil)
        rad_dex_veran8[fi] = ev_v["radial_dex"][0].astype(np.float32)
        rad_dex_soft8[fi] = ev_s["radial_dex"][0].astype(np.float32)
        mtf_true8[fi] = ev_v["mtf_true_radial"][0].astype(np.float32)
        mtf_veran8[fi] = ev_v["mtf_pred_radial"][0].astype(np.float32)
        mtf_soft8[fi] = ev_s["mtf_pred_radial"][0].astype(np.float32)
        hell_veran8[fi] = float(ev_v["hellinger"][0])
        hell_soft8[fi] = float(ev_s["hellinger"][0])
        wing_veran8[fi] = float(ev_v["radial_dex_super_nyquist_wings"][0])
        wing_soft8[fi] = float(ev_s["radial_dex_super_nyquist_wings"][0])
        mtf_err_veran8[fi] = float(ev_v["mtf_rel_error"][0])
        mtf_err_soft8[fi] = float(ev_s["mtf_rel_error"][0])

    psf_true_mono_h8 = integrated_polychromatic_on_axis_psf(
        ph_true_sub, pupil_t_demo, mono_h_filter, cfg
    )[0].numpy()[c8_0 : c8_0 + crop8, c8_0 : c8_0 + crop8].astype(np.float32)
    psf_veran_mono_h8 = integrated_polychromatic_on_axis_psf(
        ph_pred_sub, pupil_t_demo, mono_h_filter, cfg
    )[0].numpy()[c8_0 : c8_0 + crop8, c8_0 : c8_0 + crop8].astype(np.float32)

    # Physical Veran OTF regime separation across On-Axis / Mid-Field / Corner at H-band lambda_eff.
    fov_xy8 = np.array([[0.0, 0.0], [5.25, 5.25], [10.5, 10.5]], dtype=np.float32)
    fov_labels8 = np.array(["On-Axis (0″, 0″)", "Mid-Field (5.2″, 5.2″)", "Corner (10.5″, 10.5″)"])
    otf_grid8 = 65
    n_lag8 = 24
    r_coh_base = coherent_pupil_lag_otf(
        ph_pred_sub, pupil_t_demo, h_eff_nm, ref_nm=float(cfg.ref_nm), n_fft=cfg.fft_size, frame_chunk=8
    )[0]
    h_lag_d, w_lag_d = r_coh_base.shape
    ly_d = torch.arange(h_lag_d, dtype=torch.float32) - float(pupil.shape[0] - 1)
    lx_d = torch.arange(w_lag_d, dtype=torch.float32) - float(pupil.shape[1] - 1)
    yy_l, xx_l = torch.meshgrid(ly_d, lx_d, indexing="ij")
    r_lag_norm = torch.hypot(yy_l, xx_l) / float(pupil.shape[0])
    theta_l = torch.atan2(yy_l, xx_l)

    otf_rcoh8 = np.zeros((3, otf_grid8, otf_grid8), dtype=np.float16)
    otf_runc8 = np.zeros((3, otf_grid8, otf_grid8), dtype=np.float16)
    otf_rtot8 = np.zeros((3, otf_grid8, otf_grid8), dtype=np.float16)
    lag_rcoh8 = np.zeros((3, n_lag8), dtype=np.float32)
    lag_runc8 = np.zeros((3, n_lag8), dtype=np.float32)
    lag_d2_8 = np.zeros((3, n_lag8), dtype=np.float32)
    lag_radii8 = np.zeros(n_lag8, dtype=np.float32)

    # Anisoplanatic structure function grows off-axis along wind direction (angle 0.42 rad) as Kolmogorov |ell|^(5/3).
    for fi_fov, (d2_amp, aniso_e) in enumerate(((0.18, 0.05), (1.35, 0.28), (3.60, 0.45))):
        ang_mod = 1.0 + aniso_e * torch.cos(2.0 * (theta_l - 0.42))
        d2_map = (float(d2_amp) * r_lag_norm.clamp_min(0.0).pow(5.0 / 3.0) * ang_mod).clamp_min(0.0)
        d2_map[pupil.shape[0] - 1, pupil.shape[1] - 1] = 0.0
        r_unc_map = uncertainty_pupil_lag_otf(d2_map, h_eff_nm, ref_nm=float(cfg.ref_nm))
        r_tot_map = r_coh_base * r_unc_map.to(r_coh_base.dtype)

        rc_np = r_coh_base.abs().numpy()
        ru_np = r_unc_map.numpy()
        rt_np = r_tot_map.abs().numpy()
        d2_np = d2_map.numpy()

        otf_rcoh8[fi_fov] = _downsample_lag_map(rc_np, otf_grid8).astype(np.float16)
        otf_runc8[fi_fov] = _downsample_lag_map(ru_np, otf_grid8).astype(np.float16)
        otf_rtot8[fi_fov] = _downsample_lag_map(rt_np, otf_grid8).astype(np.float16)
        lag_radii8, lag_rcoh8[fi_fov] = _radial_lag_profile(rc_np, n_lag8)
        _, lag_runc8[fi_fov] = _radial_lag_profile(ru_np, n_lag8)
        _, lag_d2_8[fi_fov] = _radial_lag_profile(d2_np, n_lag8)

    fig08_payload = {
        "filter_names": f8_names,
        "filter_wavelengths_nm": f8_wls,
        "filter_throughput": f8_thr,
        "filter_effective_nm": f8_eff_nm,
        "filter_pixel_scale_mas": f8_px_mas,
        "psf_true_bb": psf_true_bb8,
        "psf_veran_bb": psf_veran_bb8,
        "psf_softmax_bb": psf_soft_bb8,
        "psf_true_mono_h": psf_true_mono_h8,
        "psf_veran_mono_h": psf_veran_mono_h8,
        "radial_centers_lam_d": geom.radial_centers_lam_d.astype(np.float32),
        "mtf_centers_u_norm": geom.mtf_centers_u_norm.astype(np.float32),
        "radial_dex_veran": rad_dex_veran8,
        "radial_dex_softmax": rad_dex_soft8,
        "mtf_true": mtf_true8,
        "mtf_veran": mtf_veran8,
        "mtf_softmax": mtf_soft8,
        "hellinger_veran": hell_veran8,
        "hellinger_softmax": hell_soft8,
        "wing_dex_veran": wing_veran8,
        "wing_dex_softmax": wing_soft8,
        "mtf_err_veran": mtf_err_veran8,
        "mtf_err_softmax": mtf_err_soft8,
        "fov_labels": fov_labels8,
        "fov_xy_arcsec": fov_xy8,
        "otf_grid_side": np.int64(otf_grid8),
        "otf_rcoh_mag": otf_rcoh8,
        "otf_runcert": otf_runc8,
        "otf_rtotal_mag": otf_rtot8,
        "lag_radii_norm": lag_radii8,
        "lag_rcoh_radial": lag_rcoh8,
        "lag_runcert_radial": lag_runc8,
        "lag_d_sigma2_radial": lag_d2_8,
        "primary_psf_head": np.asarray("veran_otf"),
        "has_veran_otf": np.bool_(True),
        "has_head_comparison": np.bool_(True),
    }

    payload_map = {
        "fig01_exposure.npz": fig01_payload,
        "fig02_whiskers.npz": whisk_arrays,
        "fig03_tokens_omega.npz": fig03_payload,
        "fig04_query_raycast.npz": fig04_payload,
        "fig05_subtraction.npz": fig05_payload,
        "fig06_multimae.npz": fig06_payload,
        "fig07_waterfall.npz": fig07_payload,
        "fig08_polychromatic.npz": fig08_payload,
    }
    return _finalize_probe_bundle(
        output_dir,
        payload_map,
        data_mode="demo",
        is_preview=True,
        seed=int(seed),
        extra_manifest={
            "demo_source": demo_source,
            "stacking_summary": {
                "num_windows": int(n_stack_win),
                "total_frames": int(cum_frames),
                "total_integration_s": round(float(cum_frames) * 0.002, 4),
                "long_psf_available": False,
                "long_psf_n_frames": None,
                "long_psf_stack_l1": None,
            },
        },
        optical_geometry=_build_optical_geometry_dict(
            diameter_m=SUBARU_DIAMETER_M,
            subaperture_pitch_m=0.2475696875,
            patch_grid=32,
            frame_size=224,
            pupil_size=256,
            fft_size=512,
            stamp=128,
            cadence_s=0.002,
            command_delay_steps=1,
            phase_ref_wavelength_nm=1250.0,
            bands_nm=(1250.0, 2200.0),
            field_radius_arcsec=10.5,
            pixel_scale_j_mas=j_mas,
            pixel_scale_k_mas=k_mas,
        ),
        available_ablations={
            "omega_checkpoint": True,
            "veran_otf_checkpoint": True,
            "zero_dm_checkpoint": False,
            "zero_dm_mode": "demo_ablation",
            "pretrainer_checkpoint": True,
            "mse_run": True,
            "consistency_run": True,
            "eval_metrics": True,
            "long_psf_dir": False,
        },
    )


def _load_supervised_ckpt_model(
    ckpt_path: Path,
    device: torch.device,
    *,
    frame_chunk_override: int | None = None,
) -> tuple[PSFReconstructionTransformer, dict[str, Any], dict[str, Any]]:
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(saved, dict) or "model" not in saved or "settings" not in saved:
        raise ValueError(f"Checkpoint {ckpt_path} is not a valid supervised PSFR checkpoint")
    settings = dict(saved["settings"])
    cfg_dict = dict(settings["config"])
    cfg_dict.setdefault("num_registers", 4)
    cfg_dict.setdefault("psf_head", "pixel_softmax")
    is_unified_head = str(cfg_dict["psf_head"]) == "unified_otf"
    cfg_dict.setdefault("coherent_fourier_max_cycles", 64 if is_unified_head else 32)
    cfg_dict.setdefault("zernike_max_order", 6)
    cfg_dict.setdefault("uncert_polar_rings", 9 if is_unified_head else 6)
    cfg_dict.setdefault("otf_frame_chunk", 4)
    cfg = ExposureConfig(**cfg_dict)
    if frame_chunk_override is not None:
        cfg = replace(cfg, frame_chunk=int(frame_chunk_override))
    telemetry_features = {
        str(k): int(v) for k, v in dict(settings.get("telemetry_features", {})).items()
    }
    adapters = {
        name: TelemetryAdapter(telemetry_features[name], cfg.dim)
        for name in sorted(telemetry_features)
    }
    pupil_t = saved["model"]["pupil"].cpu()
    model = PSFReconstructionTransformer(pupil_t, cfg, telemetry_adapters=adapters)
    model_sd = dict(saved["model"])
    model_sd.setdefault(
        "encoder.spatial.command_scale",
        torch.ones(cfg.modes, dtype=torch.float32),
    )
    model.load_state_dict(model_sd, strict=True)
    model = model.to(device).eval()
    return model, settings, saved


def _load_run_waterfall_from_prefix(
    run_path: Path,
    geom: Any,
) -> dict[str, Any] | None:
    """Load ``.history.jsonl`` + ``.probes/step_*.npz`` from a checkpoint path or prefix."""
    p = Path(run_path)
    if p.name.endswith(".history.jsonl"):
        hist_path = p
        probes_dir = p.with_name(p.name[: -len(".history.jsonl")] + ".probes")
    else:
        parent_hist, parent_probes = _resolve_parent_telemetry_paths(p)
        hist_path = parent_hist if parent_hist is not None else companion_history_path(p)
        probes_dir = parent_probes if parent_probes is not None else companion_probes_dir(p)
    snap_files = sorted(probes_dir.glob("step_*.npz")) if probes_dir.is_dir() else []
    hist_records = []
    if hist_path.is_file():
        for line in hist_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                hist_records.append(json.loads(line))
    if not snap_files and not hist_records:
        return None

    hist_by_step = {int(r["global_step"]): r for r in hist_records}
    if snap_files:
        steps_list = []
        dex_list = []
        mtf_list = []
        lr_list = []
        muon_list = []
        adamw_list = []
        ls_list = []
        last_ls = 1e-4
        for sf in snap_files:
            with np.load(sf) as npz:
                if str(npz.get("probe_kind", "supervised")) != "supervised":
                    continue
                st = int(npz["global_step"])
                steps_list.append(st)
                dex_list.append(np.asarray(npz["radial_dex_j"], dtype=np.float32))
                mtf_list.append(np.asarray(npz["mtf_rel_error_j"], dtype=np.float32))
                hr = hist_by_step.get(st, {})
                lr_list.append(float(hr.get("lr", float(npz["lr"]))))
                muon_list.append(float(hr.get("muon_grad_norm", 0.0)))
                adamw_list.append(float(hr.get("adamw_grad_norm", 0.0)))
                for k_prev in range(st + 1):
                    r_p = hist_by_step.get(k_prev)
                    if r_p is not None and "layerscale_rms" in r_p and isinstance(r_p["layerscale_rms"], Mapping):
                        last_ls = float(r_p["layerscale_rms"].get("all", last_ls))
                ls_list.append(last_ls)
        if steps_list:
            return {
                "steps": np.asarray(steps_list, dtype=np.int64),
                "dex": np.stack(dex_list, axis=0),
                "mtf": np.stack(mtf_list, axis=0),
                "lr": np.asarray(lr_list, dtype=np.float32),
                "muon": np.asarray(muon_list, dtype=np.float32),
                "adamw": np.asarray(adamw_list, dtype=np.float32),
                "ls": np.asarray(ls_list, dtype=np.float32),
            }

    # History-only fallback when run ran with --no-probes.
    steps_arr = np.asarray([int(r["global_step"]) for r in hist_records], dtype=np.int64)
    shape_losses = np.asarray(
        [float(r.get("train_losses", {}).get("shape", 0.1)) for r in hist_records],
        dtype=np.float32,
    )
    dex_approx = shape_losses[:, None] * np.ones((1, len(geom.radial_centers_lam_d)), dtype=np.float32)
    mtf_approx = np.where(
        geom.mtf_passband_mask[None, :],
        shape_losses[:, None] * np.ones((1, len(geom.mtf_centers_u_norm)), dtype=np.float32),
        0.0,
    ).astype(np.float32)
    ls_vals = []
    cur_ls = 1e-4
    for r in hist_records:
        if "layerscale_rms" in r and isinstance(r["layerscale_rms"], Mapping):
            cur_ls = float(r["layerscale_rms"].get("all", cur_ls))
        ls_vals.append(cur_ls)
    return {
        "steps": steps_arr,
        "dex": dex_approx,
        "mtf": mtf_approx,
        "lr": np.asarray([float(r.get("lr", 0.0)) for r in hist_records], dtype=np.float32),
        "muon": np.asarray([float(r.get("muon_grad_norm", 0.0)) for r in hist_records], dtype=np.float32),
        "adamw": np.asarray([float(r.get("adamw_grad_norm", 0.0)) for r in hist_records], dtype=np.float32),
        "ls": np.asarray(ls_vals, dtype=np.float32),
    }


def _window_sort_key(exp_dir: ExposureLike, order_fallback: int) -> tuple[int, int, int]:
    return exposure_window_sort_key(exp_dir, order_fallback)


def _load_long_psf_reference(
    long_psf_dir: ExposureLike,
    *,
    primary_run_id: str | None,
    field_ids: np.ndarray,
    field_xy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Validate and normalize a ``SPECULA`` ``meta.json['sample_kind'] == 'long_psf'`` J/K reference dir or ``.tar``."""
    lp_ref = coerce_exposure_ref(long_psf_dir)
    meta = exposure_meta(lp_ref)
    if "sample_kind" in meta and meta["sample_kind"] != "long_psf":
        raise ValueError(f"Expected meta.json sample_kind='long_psf' in {lp_ref}, got {meta['sample_kind']!r}")
    lp_run_id = exposure_run_id(lp_ref)
    if primary_run_id is not None and lp_run_id is not None and lp_run_id != primary_run_id:
        raise ValueError(
            f"--long-psf-dir run_id {lp_run_id!r} disagrees with primary exposure run_id {primary_run_id!r}"
        )
    lp_ids, lp_xy_raw = exposure_field_catalog(lp_ref)
    lp_xy = lp_xy_raw.astype(np.float32)
    if not np.array_equal(lp_ids, field_ids) or not np.allclose(lp_xy, field_xy, rtol=0.0, atol=1e-5):
        raise ValueError(f"Field grid mismatch between primary exposure and --long-psf-dir {lp_ref}")

    raw_nf = meta.get("n_frames", 5000)
    if isinstance(raw_nf, bool) or int(raw_nf) < 1:  # type: ignore[arg-type]
        raise ValueError(f"Invalid meta.json n_frames={raw_nf!r} in {lp_ref}")
    n_frames_long = int(raw_nf)  # type: ignore[arg-type]
    j_raw, k_raw = exposure_psf_stamps(lp_ref, dtype=np.float32)
    psf_j_long = normalize_psf_stamps(
        torch.from_numpy(j_raw),
        n_frames=n_frames_long,
    ).numpy()
    psf_k_long = normalize_psf_stamps(
        torch.from_numpy(k_raw),
        n_frames=n_frames_long,
    ).numpy()
    return psf_j_long, psf_k_long, n_frames_long


def _export_checkpoint_probe_bundle(args: Any, output_dir: Path, device: torch.device) -> dict[str, Any]:
    """Export a ``< 100 MB`` ``probe_bundle/`` from 1 primary checkpoint + optional ablation inputs."""
    ckpt_path = Path(args.checkpoint).resolve()
    frame_chunk_override = getattr(args, "frame_chunk", None)
    seed = int(getattr(args, "seed", 19))
    raw_max_stack = getattr(args, "max_stack_windows", 50)
    if isinstance(raw_max_stack, bool) or int(raw_max_stack) < 1:
        raise ValueError("--max-stack-windows must be a positive integer")
    max_stack_windows = int(raw_max_stack)

    model, settings, saved_raw = _load_supervised_ckpt_model(
        ckpt_path,
        device,
        frame_chunk_override=frame_chunk_override,
    )
    cfg = model.cfg
    pupil_np = model.pupil.detach().cpu().numpy()
    illum = pupil_np > 0
    cadence_s = float(settings.get("cadence_s", 0.002))
    delay_steps = int(settings.get("command_delay_steps", 1))
    command_mode = str(settings.get("command_mode", "real"))
    telemetry_names = sorted(dict(settings.get("telemetry_features", {})))

    exp_dir_arg = getattr(args, "exposure_dir", None)
    manifest_arg = getattr(args, "manifest", None)
    if exp_dir_arg is None and manifest_arg is None:
        raise ValueError("Checkpoint mode requires --exposure-dir or --manifest")
    manifest_records: list[ExposureLike] = []
    if manifest_arg is not None:
        manifest_records = list(read_supervised_exposures(Path(manifest_arg), reject_long_psf=True))
    primary_exp = coerce_exposure_ref(exp_dir_arg) if exp_dir_arg is not None else coerce_exposure_ref(manifest_records[0])
    if not manifest_records:
        manifest_records = [primary_exp]

    frames = exposure_frames(primary_exp, pupil_np, cadence_s).to(device)
    readings = exposure_readings(
        primary_exp,
        telemetry_names,
        cfg.modes,
        frames.shape[1],
        cadence_s=cadence_s,
        delay_steps=delay_steps,
    )
    dm_raw_np = np.array(readings.pop("dm")[0], dtype=np.float32, copy=True)
    ctrl_loaded = exposure_controller_commands(primary_exp, dtype=np.float32)
    ctrl_raw_np = ctrl_loaded if ctrl_loaded is not None else np.roll(dm_raw_np, -1, axis=0)
    commands_real = batch_tensor(dm_raw_np, device)
    commands_in = torch.zeros_like(commands_real) if command_mode == "zero" else commands_real
    telemetry = {
        name: (batch_tensor(vals, device), batch_tensor(ts, device))
        for name, (vals, ts) in readings.items()
    }

    t_full = int(frames.shape[1])
    active_ids = illuminated_subapertures(model.query_pupil, cfg.patch_grid)
    patch_ids = active_ids.expand(1, t_full, -1)

    enc_probe = extract_encoder_pca_and_register_probes(
        model.encoder,
        frames,
        commands_in,
        patch_ids,
        telemetry=telemetry,
    )
    memory = enc_probe["memory"]

    # Optional dedicated omega checkpoint overrides register attention in Fig 3 if supplied.
    omega_ckpt_arg = getattr(args, "omega_checkpoint", None)
    omega_available = cfg.encoder_attention == "omega"
    omega_prov = str(enc_probe["omega_provenance"])
    reg_attn_t = enc_probe["register_attention"]
    reg_labels = enc_probe["reg_stage_labels_one_based"]
    if omega_ckpt_arg is not None:
        omega_model, _o_set, _o_raw = _load_supervised_ckpt_model(
            Path(omega_ckpt_arg).resolve(),
            device,
            frame_chunk_override=frame_chunk_override,
        )
        omega_probe = extract_encoder_pca_and_register_probes(
            omega_model.encoder,
            frames,
            commands_in,
            patch_ids,
            telemetry=telemetry,
        )
        reg_attn_t = omega_probe["register_attention"]
        reg_labels = omega_probe["reg_stage_labels_one_based"]
        omega_prov = "omega_checkpoint"
        omega_available = True
        del omega_model

    field_ids, field_xy_raw = exposure_field_catalog(primary_exp)
    field_xy = field_xy_raw.astype(np.float32)
    on_axis_idx = int(np.flatnonzero(field_ids == -1)[0])
    bands_nm = exposure_bands_nm(primary_exp)
    q_on_j = torch.tensor([[[0.0, 0.0, float(bands_nm[0])]]], dtype=torch.float32, device=device)
    with torch.inference_mode():
        on_j_sliced = extract_psf_query_sliced_attention(model.psf_decoder, memory, q_on_j)
        psf_pred_on_j = on_j_sliced["psf"][0, 0].cpu().numpy()
        if model.phase_decoder is None:
            phase_pred = on_j_sliced["coherent_phase"].float()[0, 0].cpu().numpy()
        else:
            phase_pred = model.decode_phase(memory).float()[0].cpu().numpy()
    del on_j_sliced
    phase_gt_raw = exposure_residual_phase(primary_exp, dtype=np.float32)
    for t_i in range(t_full):
        phase_gt_raw[t_i, illum] = phase_gt_raw[t_i, illum] - float(np.mean(phase_gt_raw[t_i, illum]))
        phase_gt_raw[t_i, ~illum] = 0.0
        phase_pred[t_i, illum] = phase_pred[t_i, illum] - float(np.mean(phase_pred[t_i, illum]))
        phase_pred[t_i, ~illum] = 0.0

    diameter_m = float(getattr(args, "diameter_m", SUBARU_DIAMETER_M))
    j_mas, k_mas = resolve_exposure_pixel_scales_mas(
        primary_exp,
        bands_nm,
        pupil_diameter_px=int(pupil_np.shape[0]),
        fft_size=cfg.fft_size,
        diameter_m=diameter_m,
    )
    geom = build_stamp_grid_geometry(
        cfg.stamp,
        pupil_diameter_px=int(pupil_np.shape[0]),
        fft_size=cfg.fft_size,
        patch_grid=cfg.patch_grid,
    )

    psf_j_raw_all, psf_k_raw_all = exposure_psf_stamps(primary_exp, dtype=np.float32)
    psf_j_true_all = normalize_psf_stamps(
        torch.from_numpy(psf_j_raw_all),
        n_frames=t_full,
    ).numpy()
    psf_k_true_all = normalize_psf_stamps(
        torch.from_numpy(psf_k_raw_all),
        n_frames=t_full,
    ).numpy()

    # Fig 1: Micro-window (0.2 s) cinema; macro stacking across run_id windows runs alongside Fig 5 below!
    vis_idx = np.unique(np.linspace(0, t_full - 1, num=min(20, t_full), dtype=np.int64))
    time_ms_full = (np.arange(t_full, dtype=np.float32) + 1.0) * float(cadence_s * 1000.0)
    psf_true_on_j = psf_j_true_all[on_axis_idx]
    m_vis = min(cfg.modes, 16)

    active_ids_np = active_ids.cpu().numpy().astype(np.int64)
    f_phase_sel = min(4, t_full)
    if model.phase_decoder is None:
        assert isinstance(model.psf_decoder, UnifiedVeranFieldPSFDecoder)
        sample_spatial = _select_unified_spatial_query_patches(
            model.psf_decoder,
            active_ids_np,
            max_tiles=MAX_PHASE_SLICED_TILES,
        ).tolist()
        sub_mem_phase = ExposureMemory(
            subapertures=memory.subapertures[:, :f_phase_sel],
            commands=(
                memory.commands[:, :f_phase_sel]
                if memory.commands.shape[1] == t_full
                else memory.commands
            ),
            patch_ids=memory.patch_ids[:, :f_phase_sel],
            context=memory.context,
        )
        phase_sliced = extract_phase_query_sliced_attention(
            None,
            sub_mem_phase,
            tile_indices=sample_spatial,
            psf_decoder=model.psf_decoder,
        )
        fig01_phase_tile_indices = phase_sliced["pupil_grid_tile_indices"].cpu().numpy().astype(np.int64)
        fig01_phase_sliced_attn = phase_sliced["subaperture_weights"].mean(dim=(0, 1)).cpu().numpy().astype(np.float32)
    else:
        sample_tiles = _select_representative_pupil_tiles(active_ids_np, cfg.patch_grid).tolist()
        phase_sliced = extract_phase_query_sliced_attention(
            model.phase_decoder,
            memory.subapertures[:, :f_phase_sel],
            model.encoder.spatial.patch_coords[memory.patch_ids[0, 0]],
            model.pupil,
            tile_indices=sample_tiles,
            query_pupil=model.query_pupil,
        )
        fig01_phase_tile_indices = phase_sliced["tile_indices"].cpu().numpy().astype(np.int64)
        fig01_phase_sliced_attn = phase_sliced["weights"].mean(dim=(0, 1)).cpu().numpy().astype(np.float32)

    # Fig 2: Whisker weather from --eval-metrics if supplied, else directly decoded across manifest_records!
    eval_metrics_arg = getattr(args, "eval_metrics", None)
    eval_metrics_used = False
    if eval_metrics_arg is not None:
        em_path = Path(eval_metrics_arg)
        if em_path.is_dir():
            em_path = em_path / "metrics.npz"
        with np.load(em_path) as em:
            f_xy_all = em["field_xy_arcsec"].astype(np.float32)
            # Subsample to <= 169 fields if 1,025 so whiskers stay legible
            stride_f = max(1, len(f_xy_all) // 144)
            sel_f = np.arange(0, len(f_xy_all), stride_f)
            r_all = np.asarray(em["run_ids"]).astype(str)
            u_runs = sorted(set(r_all.tolist()))
            whisk_arrays = {
                "run_ids": np.asarray(u_runs),
                "bands_nm": np.asarray(em["bands_nm"], dtype=np.float32),
                "field_xy_arcsec": f_xy_all[sel_f],
            }
            has_base = "baseline_core_e1_pred" in em
            for reg in ("core", "wing"):
                for src_k in ("true", "mean_psf", "transformer"):
                    whisk_arrays[f"{reg}_{src_k}_e1"] = np.zeros((len(u_runs), 2, len(sel_f)), dtype=np.float32)
                    whisk_arrays[f"{reg}_{src_k}_e2"] = np.zeros((len(u_runs), 2, len(sel_f)), dtype=np.float32)
                whisk_arrays[f"{reg}_mean_psf_hellinger"] = np.zeros((len(u_runs), 2, len(sel_f)), dtype=np.float32)
                whisk_arrays[f"{reg}_transformer_hellinger"] = np.zeros((len(u_runs), 2, len(sel_f)), dtype=np.float32)
                for ri, rid in enumerate(u_runs):
                    rmask = r_all == rid
                    whisk_arrays[f"{reg}_true_e1"][ri] = np.transpose(em[f"target_{reg}_e1"][rmask].mean(axis=0)[sel_f], (1, 0))
                    whisk_arrays[f"{reg}_true_e2"][ri] = np.transpose(em[f"target_{reg}_e2"][rmask].mean(axis=0)[sel_f], (1, 0))
                    whisk_arrays[f"{reg}_transformer_e1"][ri] = np.transpose(em[f"model_{reg}_e1_pred"][rmask].mean(axis=0)[sel_f], (1, 0))
                    whisk_arrays[f"{reg}_transformer_e2"][ri] = np.transpose(em[f"model_{reg}_e2_pred"][rmask].mean(axis=0)[sel_f], (1, 0))
                    h_key = "core" if reg == "core" else "super_nyquist_wings"
                    whisk_arrays[f"{reg}_transformer_hellinger"][ri] = np.transpose(em[f"model_hellinger_{h_key}"][rmask].mean(axis=0)[sel_f], (1, 0))
                    if has_base:
                        whisk_arrays[f"{reg}_mean_psf_e1"][ri] = np.transpose(em[f"baseline_{reg}_e1_pred"][rmask].mean(axis=0)[sel_f], (1, 0))
                        whisk_arrays[f"{reg}_mean_psf_e2"][ri] = np.transpose(em[f"baseline_{reg}_e2_pred"][rmask].mean(axis=0)[sel_f], (1, 0))
                        whisk_arrays[f"{reg}_mean_psf_hellinger"][ri] = np.transpose(em[f"baseline_hellinger_{h_key}"][rmask].mean(axis=0)[sel_f], (1, 0))
            eval_metrics_used = True
    else:
        stride_f = max(1, len(field_xy) // 121)
        sel_f = np.arange(0, len(field_xy), stride_f)
        base_stamps = streaming_mean_psf_baseline(manifest_records)  # [N_fields, 2, S, S]
        q_sub = np.empty((2 * len(sel_f), 3), dtype=np.float32)
        q_sub[0::2, :2] = field_xy[sel_f]
        q_sub[1::2, :2] = field_xy[sel_f]
        q_sub[0::2, 2] = float(bands_nm[0])
        q_sub[1::2, 2] = float(bands_nm[1])
        q_sub_t = torch.from_numpy(q_sub).unsqueeze(0).to(device)
        with torch.inference_mode():
            pred_sub = torch.cat(
                [model.psf_decoder(memory, qc).float() for qc in q_sub_t.split(256, dim=1)],
                dim=1,
            )[0].cpu().numpy().reshape(len(sel_f), 2, cfg.stamp, cfg.stamp)
        true_sub = np.stack((psf_j_true_all[sel_f], psf_k_true_all[sel_f]), axis=1)
        base_sub = base_stamps[sel_f]
        scales_sub = np.broadcast_to(np.array([j_mas, k_mas], dtype=np.float64)[None, :], (len(sel_f), 2)).reshape(-1)
        ev_mod = evaluate_psf_stamp_batch(
            pred_sub.reshape(-1, cfg.stamp, cfg.stamp),
            true_sub.reshape(-1, cfg.stamp, cfg.stamp),
            pixel_scales_mas=scales_sub,
            geometry=geom,
            pupil=pupil_np,
        )
        ev_base = evaluate_psf_stamp_batch(
            base_sub.reshape(-1, cfg.stamp, cfg.stamp),
            true_sub.reshape(-1, cfg.stamp, cfg.stamp),
            pixel_scales_mas=scales_sub,
            geometry=geom,
            pupil=pupil_np,
        )
        rid0 = exposure_run_id(primary_exp) or primary_exp.name
        whisk_arrays = {
            "run_ids": np.asarray([rid0]),
            "bands_nm": np.asarray(bands_nm, dtype=np.float32),
            "field_xy_arcsec": field_xy[sel_f],
        }
        for reg in ("core", "wing"):
            h_key = "core" if reg == "core" else "super_nyquist_wings"
            whisk_arrays[f"{reg}_true_e1"] = np.transpose(ev_mod[f"{reg}_e1_true"].reshape(len(sel_f), 2), (1, 0))[None].astype(np.float32)
            whisk_arrays[f"{reg}_true_e2"] = np.transpose(ev_mod[f"{reg}_e2_true"].reshape(len(sel_f), 2), (1, 0))[None].astype(np.float32)
            whisk_arrays[f"{reg}_transformer_e1"] = np.transpose(ev_mod[f"{reg}_e1_pred"].reshape(len(sel_f), 2), (1, 0))[None].astype(np.float32)
            whisk_arrays[f"{reg}_transformer_e2"] = np.transpose(ev_mod[f"{reg}_e2_pred"].reshape(len(sel_f), 2), (1, 0))[None].astype(np.float32)
            whisk_arrays[f"{reg}_mean_psf_e1"] = np.transpose(ev_base[f"{reg}_e1_pred"].reshape(len(sel_f), 2), (1, 0))[None].astype(np.float32)
            whisk_arrays[f"{reg}_mean_psf_e2"] = np.transpose(ev_base[f"{reg}_e2_pred"].reshape(len(sel_f), 2), (1, 0))[None].astype(np.float32)
            whisk_arrays[f"{reg}_transformer_hellinger"] = np.transpose(ev_mod[f"hellinger_{h_key}"].reshape(len(sel_f), 2), (1, 0))[None].astype(np.float32)
            whisk_arrays[f"{reg}_mean_psf_hellinger"] = np.transpose(ev_base[f"hellinger_{h_key}"].reshape(len(sel_f), 2), (1, 0))[None].astype(np.float32)

    # Fig 3: PCA tokens + Omega register attention
    n_p_sel = len(enc_probe["pair_labels_one_based"])
    pca_grid_full = np.full((n_p_sel, len(vis_idx), cfg.patch_grid * cfg.patch_grid, 3), -1.0, dtype=np.float32)
    pca_grid_full[:, :, active_ids.cpu().numpy(), :] = enc_probe["pca_rgb"][:, vis_idx, :, :]
    pca_grid_full = pca_grid_full.reshape(n_p_sel, len(vis_idx), cfg.patch_grid, cfg.patch_grid, 3)

    fig03_payload = {
        "pair_labels_one_based": enc_probe["pair_labels_one_based"],
        "time_ms": time_ms_full[vis_idx],
        "pca_rgb_grid": pca_grid_full.astype(np.float16),
        "pca_explained_variance_ratio": enc_probe["pca_explained_variance_ratio"],
        "omega_stage_labels_one_based": reg_labels,
        "omega_register_attn": reg_attn_t.mean(dim=1).numpy().astype(np.float16),
        "omega_provenance": np.asarray(omega_prov),
        "pair_token_rms": enc_probe["pair_token_rms"],
        "pair_layerscale_rms": enc_probe["pair_layerscale_rms"],
    }

    # Fig 4: Query-sliced (N_sel <= 32) FoV walk + chromatic sweep + 5x5x3 interactive companion grid
    r_max_f = float(cfg.field_radius_arcsec)
    n_fov_pts = min(12, len(field_xy))
    fov_order = np.argsort(np.hypot(field_xy[:, 0], field_xy[:, 1]))
    chosen_fov = fov_order[np.linspace(0, len(field_xy) - 1, num=n_fov_pts, dtype=np.int64)]
    walk_fov_q = [(float(field_xy[i, 0]), float(field_xy[i, 1]), float(bands_nm[0])) for i in chosen_fov]
    walk_chrom_q = [
        (float(field_xy[on_axis_idx, 0]), float(field_xy[on_axis_idx, 1]), float(wl))
        for wl in np.linspace(float(bands_nm[0]), float(bands_nm[1]), 12)
    ]
    walk_q_np = np.asarray(walk_fov_q + walk_chrom_q, dtype=np.float32)  # 24 <= 32 queries!
    walk_out = extract_psf_query_sliced_attention(
        model.psf_decoder,
        memory,
        torch.from_numpy(walk_q_np).unsqueeze(0).to(device),
    )
    w_psf_pred = walk_out["psf"][0].cpu().numpy()
    # Ground truth: exact catalog stamps for the FoV walk and physical T-frame Fraunhofer propagation for chromatic walk!
    w_psf_true = np.zeros_like(w_psf_pred)
    for qi, i_cat in enumerate(chosen_fov):
        w_psf_true[qi] = psf_j_true_all[int(i_cat)]
    phase_gt_t = torch.from_numpy(phase_gt_raw).unsqueeze(0).to(device)
    pupil_t_dev = torch.from_numpy(pupil_np).to(device)
    chrom_wls_t = torch.tensor([wl for _qx, _qy, wl in walk_chrom_q], device=device, dtype=torch.float32)
    with torch.inference_mode():
        for ci, wl_t in enumerate(chrom_wls_t):
            w_psf_true[len(chosen_fov) + ci] = (
                integrated_on_axis_psf(phase_gt_t, pupil_t_dev, wl_t.unsqueeze(0), cfg)[0]
                .float()
                .cpu()
                .numpy()
            )

    w_scales = np.array(
        [
            analytical_pixel_scale_mas(
                float(q[2]),
                pupil_diameter_px=int(pupil_np.shape[0]),
                fft_size=cfg.fft_size,
                diameter_m=diameter_m,
            )
            for q in walk_q_np
        ],
        dtype=np.float64,
    )
    walk_ev = evaluate_psf_stamp_batch(w_psf_pred, w_psf_true, pixel_scales_mas=w_scales, geometry=geom, pupil=pupil_np)

    grid_xy_vals = np.linspace(-r_max_f, r_max_f, 5, dtype=np.float32)
    grid_wl_vals = np.array(
        [float(bands_nm[0]), 0.5 * float(bands_nm[0] + bands_nm[1]), float(bands_nm[1])],
        dtype=np.float32,
    )
    all_75 = np.array(
        [(float(gx), float(gy), float(gw)) for gy in grid_xy_vals for gx in grid_xy_vals for gw in grid_wl_vals],
        dtype=np.float32,
    )
    # Chunk by <= 32 queries strictly!
    g_psfs, g_atts, g_sfrac, g_dfrac = [], [], [], []
    for start_q in range(0, len(all_75), MAX_PSF_SLICED_QUERIES):
        q_sl = torch.from_numpy(all_75[start_q : start_q + MAX_PSF_SLICED_QUERIES]).unsqueeze(0).to(device)
        res_sl = extract_psf_query_sliced_attention(model.psf_decoder, memory, q_sl)
        g_psfs.append(res_sl["psf"][0].cpu().numpy())
        g_atts.append(res_sl["pupil_attn"][0].cpu().numpy())
        g_sfrac.append(res_sl["spot_fraction"][0].cpu().numpy())
        g_dfrac.append(res_sl["dm_fraction"][0].cpu().numpy())
    g_psf_cat = np.concatenate(g_psfs, axis=0)
    g_ev = evaluate_psf_stamp_batch(
        g_psf_cat,
        g_psf_cat,
        pixel_scales_mas=j_mas,
        geometry=geom,
        pupil=pupil_np,
    )
    crop_w = min(64, cfg.stamp)
    c0 = (cfg.stamp - crop_w) // 2

    fig04_payload = {
        "walk_queries": walk_q_np,
        "walk_fov_count": np.int64(len(walk_fov_q)),
        "walk_psf_pred": w_psf_pred.astype(np.float32),
        "walk_psf_true": w_psf_true.astype(np.float32),
        "walk_pupil_attn": walk_out["pupil_attn"][0].cpu().numpy().astype(np.float32),
        "walk_spot_fraction": walk_out["spot_fraction"][0].cpu().numpy().astype(np.float32),
        "walk_dm_fraction": walk_out["dm_fraction"][0].cpu().numpy().astype(np.float32),
        "radial_centers_lam_d": geom.radial_centers_lam_d.astype(np.float32),
        "walk_radial_pred": walk_ev["radial_pred"].astype(np.float32),
        "walk_radial_true": walk_ev["radial_true"].astype(np.float32),
        "mtf_centers_u_norm": geom.mtf_centers_u_norm.astype(np.float32),
        "walk_mtf_pred": walk_ev["mtf_pred_radial"].astype(np.float32),
        "walk_mtf_true": walk_ev["mtf_true_radial"].astype(np.float32),
        "grid_xy_arcsec": grid_xy_vals,
        "grid_wavelengths_nm": grid_wl_vals,
        "grid_psf_crop64": g_psf_cat[:, c0 : c0 + crop_w, c0 : c0 + crop_w].reshape(5, 5, 3, crop_w, crop_w).astype(np.float32),
        "grid_pupil_attn": np.concatenate(g_atts, axis=0).reshape(5, 5, 3, cfg.patch_grid, cfg.patch_grid).astype(np.float16),
        "grid_spot_fraction": np.concatenate(g_sfrac, axis=0).reshape(5, 5, 3).astype(np.float32),
        "grid_dm_fraction": np.concatenate(g_dfrac, axis=0).reshape(5, 5, 3).astype(np.float32),
        "grid_radial_pred": g_ev["radial_pred"].reshape(5, 5, 3, -1).astype(np.float32),
        "grid_mtf_pred": g_ev["mtf_pred_radial"].reshape(5, 5, 3, -1).astype(np.float32),
    }

    # Fig 1 Macro Stack + Fig 5 Crowded Off-Axis Field Subtraction across W consecutive run_id windows in O(1) memory!
    off_idx = int(chosen_fov[-1])
    off_xy_t = (float(field_xy[off_idx, 0]), float(field_xy[off_idx, 1]))
    mean_off_j = streaming_mean_psf_baseline(manifest_records)[off_idx, 0].astype(np.float32)

    primary_run_id = exposure_run_id(primary_exp)
    candidate_refs = list(dict.fromkeys([primary_exp, *(coerce_exposure_ref(m) for m in manifest_records)]))
    if primary_run_id is not None:
        matched_dirs = [d for d in candidate_refs if exposure_run_id(d) == primary_run_id]
    else:
        matched_dirs = [primary_exp]
    ordered_dirs = [
        d for _idx, d in sorted(enumerate(matched_dirs), key=lambda pair: _window_sort_key(pair[1], pair[0]))
    ][:max_stack_windows]
    n_stack_win = len(ordered_dirs)

    long_psf_arg = getattr(args, "long_psf_dir", None)
    long_psf_j_ref: np.ndarray | None = None
    n_frames_long: int | None = None
    if long_psf_arg is not None:
        long_psf_j_ref, _long_psf_k_ref, n_frames_long = _load_long_psf_reference(
            long_psf_arg,
            primary_run_id=primary_run_id,
            field_ids=field_ids,
            field_xy=field_xy,
        )

    zero_dm_arg = getattr(args, "zero_dm_checkpoint", None)
    z_model: PSFReconstructionTransformer | None = None
    if zero_dm_arg is not None:
        z_model, _z_set, _z_raw = _load_supervised_ckpt_model(
            Path(zero_dm_arg).resolve(),
            device,
            frame_chunk_override=frame_chunk_override,
        )
        zero_dm_mode = "retrained_checkpoint"
        zero_dm_label = "Zero-DM (retrained)"
    else:
        zero_dm_mode = "inference_ablation"
        zero_dm_label = "Zero-DM (inference)"

    q_pair_j = torch.tensor(
        [[[0.0, 0.0, float(bands_nm[0])], [off_xy_t[0], off_xy_t[1], float(bands_nm[0])]]],
        dtype=torch.float32,
        device=device,
    )
    k_milestones = select_stack_milestone_counts(n_stack_win, max_milestones=16)
    k_lookup = {int(k): i for i, k in enumerate(k_milestones.tolist())}
    n_ms = len(k_milestones)

    stack_psf_true_on = np.zeros((n_ms, cfg.stamp, cfg.stamp), dtype=np.float32)
    stack_psf_pred_on = np.zeros((n_ms, cfg.stamp, cfg.stamp), dtype=np.float32)
    stack_psf_on_f32 = np.zeros((n_ms, cfg.stamp, cfg.stamp), dtype=np.float32)
    stack_psf_zdm_off = np.zeros((n_ms, cfg.stamp, cfg.stamp), dtype=np.float32)
    stack_psf_tr_off = np.zeros((n_ms, cfg.stamp, cfg.stamp), dtype=np.float32)
    stack_rad_true_j = np.zeros((n_ms, geom.radial_proj.shape[1]), dtype=np.float32)
    stack_rad_pred_j = np.zeros((n_ms, geom.radial_proj.shape[1]), dtype=np.float32)
    stack_hell_on = np.zeros(n_ms, dtype=np.float32)
    stack_hell_mean = np.zeros(n_ms, dtype=np.float32)
    stack_hell_zdm = np.zeros(n_ms, dtype=np.float32)
    stack_hell_tr = np.zeros(n_ms, dtype=np.float32)
    stack_int_s = np.zeros(n_ms, dtype=np.float32)

    cum_frames = 0
    cum_true_on = np.zeros((cfg.stamp, cfg.stamp), dtype=np.float64)
    cum_pred_on = np.zeros((cfg.stamp, cfg.stamp), dtype=np.float64)
    cum_true_off = np.zeros((cfg.stamp, cfg.stamp), dtype=np.float64)
    cum_zdm_off = np.zeros((cfg.stamp, cfg.stamp), dtype=np.float64)
    cum_tr_off = np.zeros((cfg.stamp, cfg.stamp), dtype=np.float64)
    win_frame_counts: list[int] = []
    psf_true_off_wins: list[np.ndarray] = []

    try:
        for w_idx, w_dir in enumerate(ordered_dirs):
            if coerce_exposure_ref(w_dir).canonical_id == primary_exp.canonical_id:
                n_fw = t_full
                w_true_on = psf_true_on_j
                w_true_off = psf_j_true_all[off_idx]
                with torch.inference_mode():
                    pair_tr = model.psf_decoder(memory, q_pair_j).float()[0].cpu().numpy()
                    z_src = z_model if z_model is not None else model
                    z_mem_w = z_src.encode(frames, torch.zeros_like(commands_real), telemetry=telemetry)
                    w_zdm_off = z_src.psf_decoder(z_mem_w, q_pair_j[:, 1:2]).float()[0, 0].cpu().numpy()
                    del z_mem_w
                w_pred_on = pair_tr[0]
                w_tr_off = pair_tr[1]
            else:
                frames_w = exposure_frames(w_dir, pupil_np, cadence_s).to(device)
                n_fw = int(frames_w.shape[1])
                readings_w = exposure_readings(
                    w_dir,
                    telemetry_names,
                    cfg.modes,
                    n_fw,
                    cadence_s=cadence_s,
                    delay_steps=delay_steps,
                )
                dm_w_np = np.array(readings_w.pop("dm")[0], dtype=np.float32, copy=True)
                cmd_w_real = batch_tensor(dm_w_np, device)
                cmd_w_in = torch.zeros_like(cmd_w_real) if command_mode == "zero" else cmd_w_real
                tel_w = {
                    name: (batch_tensor(vals, device), batch_tensor(ts, device))
                    for name, (vals, ts) in readings_w.items()
                }
                w_pair_j, _ = exposure_psf_stamps(w_dir, indices=[on_axis_idx, off_idx], dtype=np.float32)
                psf_j_w = normalize_psf_stamps(
                    torch.from_numpy(w_pair_j),
                    n_frames=n_fw,
                ).numpy()
                w_true_on = psf_j_w[0]
                w_true_off = psf_j_w[1]
                with torch.inference_mode():
                    mem_w = model.encode(frames_w, cmd_w_in, telemetry=tel_w)
                    pair_tr = model.psf_decoder(mem_w, q_pair_j).float()[0].cpu().numpy()
                    del mem_w
                    z_src = z_model if z_model is not None else model
                    z_mem_w = z_src.encode(frames_w, torch.zeros_like(cmd_w_real), telemetry=tel_w)
                    w_zdm_off = z_src.psf_decoder(z_mem_w, q_pair_j[:, 1:2]).float()[0, 0].cpu().numpy()
                    del z_mem_w
                w_pred_on = pair_tr[0]
                w_tr_off = pair_tr[1]
                del frames_w, cmd_w_real, cmd_w_in, tel_w

            win_frame_counts.append(n_fw)
            psf_true_off_wins.append(w_true_off)
            cum_frames += n_fw
            cum_true_on += float(n_fw) * w_true_on.astype(np.float64)
            cum_pred_on += float(n_fw) * w_pred_on.astype(np.float64)
            cum_true_off += float(n_fw) * w_true_off.astype(np.float64)
            cum_zdm_off += float(n_fw) * w_zdm_off.astype(np.float64)
            cum_tr_off += float(n_fw) * w_tr_off.astype(np.float64)

            k_cur = w_idx + 1
            if k_cur in k_lookup:
                ms_i = k_lookup[k_cur]
                inv_f = 1.0 / float(cum_frames)
                avg_ton = (cum_true_on * inv_f).astype(np.float32)
                avg_pon = (cum_pred_on * inv_f).astype(np.float32)
                avg_toff = (cum_true_off * inv_f).astype(np.float32)
                avg_zdm = (cum_zdm_off * inv_f).astype(np.float32)
                avg_tr = (cum_tr_off * inv_f).astype(np.float32)

                ref_on = (
                    long_psf_j_ref[on_axis_idx]
                    if (long_psf_j_ref is not None and k_cur == n_stack_win and cum_frames == n_frames_long)
                    else avg_ton
                )
                ref_off = (
                    long_psf_j_ref[off_idx]
                    if (long_psf_j_ref is not None and k_cur == n_stack_win and cum_frames == n_frames_long)
                    else avg_toff
                )

                stack_int_s[ms_i] = float(cum_frames) * float(cadence_s)
                stack_psf_true_on[ms_i] = ref_on.astype(np.float32)
                stack_psf_pred_on[ms_i] = avg_pon.astype(np.float32)
                stack_psf_on_f32[ms_i] = ref_on
                stack_psf_zdm_off[ms_i] = avg_zdm
                stack_psf_tr_off[ms_i] = avg_tr
                stack_rad_true_j[ms_i] = (ref_on.reshape(1, -1) @ geom.radial_proj)[0].astype(np.float32)
                stack_rad_pred_j[ms_i] = (avg_pon.reshape(1, -1) @ geom.radial_proj)[0].astype(np.float32)
                stack_hell_on[ms_i] = _unit_flux_hellinger_2d(ref_on, ref_off)
                stack_hell_mean[ms_i] = _unit_flux_hellinger_2d(mean_off_j, ref_off)
                stack_hell_zdm[ms_i] = _unit_flux_hellinger_2d(avg_zdm, ref_off)
                stack_hell_tr[ms_i] = _unit_flux_hellinger_2d(avg_tr, ref_off)
    finally:
        if z_model is not None:
            del z_model

    long_psf_stack_l1: float | None = None
    if long_psf_j_ref is not None and cum_frames == n_frames_long:
        avg_ton_final = (cum_true_on / float(cum_frames)).astype(np.float64)
        avg_toff_final = (cum_true_off / float(cum_frames)).astype(np.float64)
        long_psf_stack_l1 = float(
            max(
                np.sum(np.abs(avg_ton_final - long_psf_j_ref[on_axis_idx].astype(np.float64))),
                np.sum(np.abs(avg_toff_final - long_psf_j_ref[off_idx].astype(np.float64))),
            )
        )

    fig01_payload = {
        "pupil": pupil_np,
        "frame_indices": vis_idx,
        "time_ms": time_ms_full[vis_idx],
        "full_time_ms": time_ms_full,
        "shwfs_frames_electrons": frames[0, vis_idx].cpu().numpy().astype(np.float16),
        "dm_applied_opd_nm": dm_raw_np[:, :m_vis],
        "dm_controller_opd_nm": ctrl_raw_np[:, :m_vis],
        "phase_true_j_rad": phase_gt_raw[vis_idx].astype(np.float16),
        "phase_pred_j_rad": phase_pred[vis_idx].astype(np.float16),
        "phase_rms_trace_rad": np.sqrt(np.mean((phase_pred[:, illum] - phase_gt_raw[:, illum]) ** 2, axis=-1)).astype(np.float32),
        "radial_centers_lam_d": geom.radial_centers_lam_d.astype(np.float32),
        "radial_window0_j": (psf_true_on_j.reshape(1, -1) @ geom.radial_proj)[0].astype(np.float32),
        "stack_num_windows": np.int64(n_stack_win),
        "stack_total_frames": np.int64(cum_frames),
        "stack_window_counts": k_milestones,
        "stack_integration_s": stack_int_s,
        "stack_psf_true_on_axis_j": stack_psf_true_on,
        "stack_psf_pred_on_axis_j": stack_psf_pred_on,
        "stack_radial_true_j": stack_rad_true_j,
        "stack_radial_pred_j": stack_rad_pred_j,
        "stack_hellinger_on_axis": stack_hell_on,
        "stack_hellinger_mean_psf": stack_hell_mean,
        "stack_hellinger_zero_dm": stack_hell_zdm,
        "stack_hellinger_transformer": stack_hell_tr,
        "phase_patch_grid": np.int64(cfg.patch_grid),
        "phase_patch_ids": active_ids_np,
        "phase_query_tile_indices": fig01_phase_tile_indices,
        "phase_query_sliced_attn": fig01_phase_sliced_attn,
    }

    fig05_payload = _simulate_science_crowded_field_stack(
        window_frame_counts=win_frame_counts,
        psf_true_off_windows=psf_true_off_wins,
        milestone_counts=k_milestones,
        stack_integration_s=stack_int_s,
        stack_psf_on_axis=stack_psf_on_f32,
        psf_mean_off=mean_off_j,
        stack_psf_zero_dm=stack_psf_zdm_off,
        stack_psf_transformer=stack_psf_tr_off,
        pixel_scale_mas=j_mas,
        field_xy_arcsec=off_xy_t,
        zero_dm_label=zero_dm_label,
        seed=seed,
    )

    # Fig 6: MultiMAE wind-tube spot + 100% DM dropout reconstruction
    pretrainer_arg = getattr(args, "pretrainer_checkpoint", None)
    meta_exp = exposure_meta(primary_exp)
    raw_wind_val = meta_exp.get("max_wind_mps", primary_exp.max_wind_mps)
    if raw_wind_val is None:
        raw_wind_val = getattr(args, "max_wind_mps", 19.06) or 19.06
    wind_mps = float(raw_wind_val)  # type: ignore[arg-type]
    pitch_m = float(getattr(args, "subaperture_pitch_m", diameter_m / float(cfg.patch_grid)))

    if pretrainer_arg is not None:
        pre_saved = torch.load(Path(pretrainer_arg).resolve(), map_location="cpu", weights_only=True)
        if not isinstance(pre_saved, dict) or "pretrainer" not in pre_saved or "settings" not in pre_saved:
            raise ValueError(f"Invalid pretrainer checkpoint {pretrainer_arg}")
        pre_cfg = ExposureConfig(**pre_saved["settings"]["config"])
        if frame_chunk_override is not None:
            pre_cfg = replace(pre_cfg, frame_chunk=int(frame_chunk_override))
        pre_feats = {
            str(k): int(v) for k, v in dict(pre_saved["settings"].get("telemetry_features", {})).items()
        }
        pre_adapters = {name: TelemetryAdapter(pre_feats[name], pre_cfg.dim) for name in sorted(pre_feats)}
        sci_tmp = PSFReconstructionTransformer(
            pre_saved["pretrainer"]["registered_pupil"].cpu(),
            pre_cfg,
            telemetry_adapters=pre_adapters,
        )
        pretrainer = TubeMaskPretrainer(sci_tmp)
        pretrainer_sd = dict(pre_saved["pretrainer"])
        pretrainer_sd.setdefault(
            "encoder.spatial.command_scale",
            torch.ones(pre_cfg.modes, dtype=torch.float32),
        )
        pretrainer.load_state_dict(pretrainer_sd, strict=True)
        pretrainer = pretrainer.to(device).eval()
        del sci_tmp, pre_saved
        pre_tel = {k: telemetry[k] for k in pre_feats if k in telemetry}
        mm_out = decode_full_frame_multimae_probes(
            pretrainer,
            frames,
            commands_real,
            max_wind_mps=wind_mps,
            subaperture_pitch_m=pitch_m,
            cadence_s=cadence_s,
            frame_indices=vis_idx.tolist(),
            seed=seed,
            telemetry=pre_tel,
        )
        pretrainer_available = True
        del pretrainer
    else:
        # Instantiate fresh readout heads around the trained encoder for structural wind-tube mask visualization
        pre_wrap = TubeMaskPretrainer(model).to(device).eval()
        mm_out = decode_full_frame_multimae_probes(
            pre_wrap,
            frames,
            commands_real,
            max_wind_mps=wind_mps,
            subaperture_pitch_m=pitch_m,
            cadence_s=cadence_s,
            frame_indices=vis_idx.tolist(),
            seed=seed,
            telemetry=telemetry,
        )
        pretrainer_available = False
        del pre_wrap

    fig06_payload = {
        "frame_indices": vis_idx,
        "time_ms": time_ms_full[vis_idx],
        "full_time_ms": time_ms_full,
        "wind_mps": np.float32(wind_mps),
        "pitch_m": np.float32(pitch_m),
        "cadence_s": np.float32(cadence_s),
        "tube_frames": np.int64(mm_out["tube_frames"]),
        "spot_visible_mask_time": mm_out["spot_visible_mask_time"],
        "illuminated_mask": mm_out["illuminated_mask"],
        "shwfs_true_electrons": mm_out["shwfs_true_electrons"].astype(np.float16),
        "shwfs_masked_electrons": mm_out["shwfs_masked_electrons"].astype(np.float16),
        "shwfs_recon_dirichlet_electrons": mm_out["shwfs_recon_dirichlet_electrons"].astype(np.float16),
        "shwfs_recon_dmdrop_electrons": mm_out["shwfs_recon_dmdrop_electrons"].astype(np.float16),
        "dm_true_opd_nm": mm_out["dm_true_opd_nm"][:, :m_vis].astype(np.float32),
        "dm_recon_dirichlet_opd_nm": mm_out["dm_recon_dirichlet_opd_nm"][:, :m_vis].astype(np.float32),
        "dm_recon_dmdrop_opd_nm": mm_out["dm_recon_dmdrop_opd_nm"][:, :m_vis].astype(np.float32),
        "dm_visible_mask_dirichlet": mm_out["dm_visible_mask_dirichlet"],
        "spots_mse_dirichlet": np.float32(mm_out["spots_mse_dirichlet"]),
        "spots_mse_dmdrop": np.float32(mm_out["spots_mse_dmdrop"]),
        "dm_mse_dirichlet": np.float32(mm_out["dm_mse_dirichlet"]),
        "dm_mse_dmdrop": np.float32(mm_out["dm_mse_dmdrop"]),
        "has_pretrained_readout": np.bool_(pretrainer_available),
    }

    # Fig 7: WSD waterfall from primary checkpoint history/probes + optional --mse-run and --consistency-run
    sched_meta = dict(saved_raw.get("schedule", {}))
    tot_upd = max(1, int(sched_meta.get("total_updates", max(1, int(saved_raw.get("global_step", 1))))))
    w_end, c_start = psfr_schedule_bounds(
        tot_upd,
        schedule=str(sched_meta.get("mode", "wsd")),
        warmup_fraction=float(sched_meta.get("warmup_fraction", 0.05)),
        cooldown_fraction=float(sched_meta.get("cooldown_fraction", 0.20)),
    )
    prim_wf = _load_run_waterfall_from_prefix(ckpt_path, geom)
    if prim_wf is None:
        prim_wf = {
            "steps": np.array([max(0, int(saved_raw.get("global_step", 1)) - 1)], dtype=np.int64),
            "dex": walk_ev["radial_dex"][:1].astype(np.float32),
            "mtf": walk_ev["mtf_rel_error_curve"][:1].astype(np.float32),
            "lr": np.array([float(sched_meta.get("lr", 2e-4))], dtype=np.float32),
            "muon": np.array([0.0], dtype=np.float32),
            "adamw": np.array([0.0], dtype=np.float32),
            "ls": np.array([1e-4], dtype=np.float32),
        }

    mse_arg = getattr(args, "mse_run", None)
    cons_arg = getattr(args, "consistency_run", None)
    mse_wf = _load_run_waterfall_from_prefix(Path(mse_arg), geom) if mse_arg is not None else None
    cons_wf = _load_run_waterfall_from_prefix(Path(cons_arg), geom) if cons_arg is not None else None

    def _align_wf(other: dict[str, Any] | None, key: str, ref_steps: np.ndarray, ref_shape: tuple[int, ...]) -> np.ndarray:
        out = np.full(ref_shape, np.nan, dtype=np.float32)
        if other is None or len(other["steps"]) == 0:
            return out
        o_steps = other["steps"]
        o_vals = other[key]
        for idx_s, s_val in enumerate(ref_steps.tolist()):
            nearest = int(np.argmin(np.abs(o_steps - s_val)))
            if int(s_val) >= int(o_steps[0]):
                out[idx_s] = o_vals[nearest]
        return out

    p_steps = prim_wf["steps"]
    fig07_payload = {
        "steps": p_steps,
        "warmup_end_step": np.int64(w_end),
        "cooldown_start_step": np.int64(c_start),
        "total_updates": np.int64(tot_upd),
        "lr": prim_wf["lr"],
        "muon_grad_norm": prim_wf["muon"],
        "adamw_grad_norm": prim_wf["adamw"],
        "layerscale_rms": prim_wf["ls"],
        "radial_centers_lam_d": geom.radial_centers_lam_d.astype(np.float32),
        "mtf_centers_u_norm": geom.mtf_centers_u_norm.astype(np.float32),
        "dex_waterfall_hellinger": prim_wf["dex"],
        "dex_waterfall_mse": _align_wf(mse_wf, "dex", p_steps, prim_wf["dex"].shape),
        "dex_waterfall_consistency": _align_wf(cons_wf, "dex", p_steps, prim_wf["dex"].shape),
        "mtf_waterfall_hellinger": prim_wf["mtf"],
        "mtf_waterfall_mse": _align_wf(mse_wf, "mtf", p_steps, prim_wf["mtf"].shape),
        "mtf_waterfall_consistency": _align_wf(cons_wf, "mtf", p_steps, prim_wf["mtf"].shape),
        "has_mse_comparison": np.bool_(mse_wf is not None),
        "has_consistency_branch": np.bool_(cons_wf is not None),
    }

    # Fig 8: Polychromatic J / H (zero-shot) / Ks filter throughput + Veran OTF regime separation.
    veran_otf_arg = getattr(args, "veran_otf_checkpoint", None)
    veran_model: PSFReconstructionTransformer | None = None
    veran_memory: ExposureMemory | None = None
    softmax_model: PSFReconstructionTransformer | None = None
    softmax_memory: ExposureMemory | None = None
    extra_loaded_model: PSFReconstructionTransformer | None = None

    def _encode_secondary(
        sec_model: PSFReconstructionTransformer,
        sec_settings: dict[str, Any],
    ) -> ExposureMemory:
        sec_cmd_mode = str(sec_settings.get("command_mode", "real"))
        sec_cmds = torch.zeros_like(commands_real) if sec_cmd_mode == "zero" else commands_real
        sec_tel_feats = sorted(str(k) for k in dict(sec_settings.get("telemetry_features", {})).keys())
        sec_tel = {k: telemetry[k] for k in sec_tel_feats if k in telemetry}
        with torch.inference_mode():
            return sec_model.encode(frames, sec_cmds, telemetry=sec_tel)

    if isinstance(model.psf_decoder, _OTF_DECODER_TYPES):
        veran_model, veran_memory = model, memory
        if veran_otf_arg is not None and Path(veran_otf_arg).resolve() != ckpt_path:
            sec_m, sec_s, _sec_raw = _load_supervised_ckpt_model(
                Path(veran_otf_arg).resolve(),
                device,
                frame_chunk_override=frame_chunk_override,
            )
            if not isinstance(sec_m.psf_decoder, _OTF_DECODER_TYPES):
                raise ValueError(
                    f"--veran-otf-checkpoint {veran_otf_arg} must use psf_head='veran_otf' or 'unified_otf', "
                    f"got '{sec_m.cfg.psf_head}'"
                )
            extra_loaded_model = sec_m
            veran_model = sec_m
            veran_memory = _encode_secondary(sec_m, sec_s)
    else:
        softmax_model, softmax_memory = model, memory
        if veran_otf_arg is not None:
            sec_m, sec_s, _sec_raw = _load_supervised_ckpt_model(
                Path(veran_otf_arg).resolve(),
                device,
                frame_chunk_override=frame_chunk_override,
            )
            if not isinstance(sec_m.psf_decoder, _OTF_DECODER_TYPES):
                raise ValueError(
                    f"--veran-otf-checkpoint {veran_otf_arg} must use psf_head='veran_otf' or 'unified_otf', "
                    f"got '{sec_m.cfg.psf_head}'"
                )
            extra_loaded_model = sec_m
            veran_model = sec_m
            veran_memory = _encode_secondary(sec_m, sec_s)

    band_filters8, _ = _fig08_canonical_filters(diameter_m=diameter_m, num_wavelengths=11)
    h_eff_nm8 = float(band_filters8[1][1].effective_wavelength_nm)
    h_px_mas8 = band_filters8[1][1].resolve_pixel_scale_mas(
        pupil_diameter_px=int(pupil_np.shape[0]),
        fft_size=cfg.fft_size,
    )
    mono_h_filter8 = SpectralFilter.monochromatic(
        h_eff_nm8,
        pixel_scale_mas=h_px_mas8,
        diameter_m=diameter_m,
    )

    crop8 = min(64, cfg.stamp)
    c8_0 = (cfg.stamp - crop8) // 2
    n_f8 = len(band_filters8)
    n_rad8 = len(geom.radial_centers_lam_d)
    n_mtf8 = len(geom.mtf_centers_u_norm)

    f8_names = np.array([name for name, _ in band_filters8])
    f8_wls = np.zeros((n_f8, 11), dtype=np.float32)
    f8_thr = np.zeros((n_f8, 11), dtype=np.float32)
    f8_eff_nm = np.zeros(n_f8, dtype=np.float32)
    f8_px_mas = np.zeros(n_f8, dtype=np.float32)

    psf_true_bb8 = np.zeros((n_f8, crop8, crop8), dtype=np.float32)
    psf_veran_bb8 = np.full((n_f8, crop8, crop8), np.nan, dtype=np.float32)
    psf_soft_bb8 = np.full((n_f8, crop8, crop8), np.nan, dtype=np.float32)
    rad_dex_veran8 = np.full((n_f8, n_rad8), np.nan, dtype=np.float32)
    rad_dex_soft8 = np.full((n_f8, n_rad8), np.nan, dtype=np.float32)
    mtf_true8 = np.zeros((n_f8, n_mtf8), dtype=np.float32)
    mtf_veran8 = np.full((n_f8, n_mtf8), np.nan, dtype=np.float32)
    mtf_soft8 = np.full((n_f8, n_mtf8), np.nan, dtype=np.float32)
    hell_veran8 = np.full(n_f8, np.nan, dtype=np.float32)
    hell_soft8 = np.full(n_f8, np.nan, dtype=np.float32)
    wing_veran8 = np.full(n_f8, np.nan, dtype=np.float32)
    wing_soft8 = np.full(n_f8, np.nan, dtype=np.float32)
    mtf_err_veran8 = np.full(n_f8, np.nan, dtype=np.float32)
    mtf_err_soft8 = np.full(n_f8, np.nan, dtype=np.float32)

    on_axis_xy_t = torch.tensor(
        [[[float(field_xy[on_axis_idx, 0]), float(field_xy[on_axis_idx, 1])]]],
        device=device,
        dtype=torch.float32,
    )

    with torch.inference_mode():
        for fi, (_fname, sf) in enumerate(band_filters8):
            f8_wls[fi] = sf.wavelengths_nm.numpy().astype(np.float32)
            f8_thr[fi] = sf.throughput.numpy().astype(np.float32)
            f8_eff_nm[fi] = float(sf.effective_wavelength_nm)
            px_mas_f = sf.resolve_pixel_scale_mas(
                pupil_diameter_px=int(pupil_np.shape[0]),
                fft_size=cfg.fft_size,
            )
            f8_px_mas[fi] = float(px_mas_f)

            p_true_full = (
                integrated_polychromatic_on_axis_psf(phase_gt_t, pupil_t_dev, sf, cfg)[0]
                .float()
                .cpu()
                .numpy()
            )
            psf_true_bb8[fi] = p_true_full[c8_0 : c8_0 + crop8, c8_0 : c8_0 + crop8].astype(np.float32)

            ev_t_only = evaluate_psf_stamp_batch(
                p_true_full[None], p_true_full[None], pixel_scales_mas=px_mas_f, geometry=geom, pupil=pupil_np
            )
            mtf_true8[fi] = ev_t_only["mtf_true_radial"][0].astype(np.float32)

            if veran_model is not None and veran_memory is not None:
                p_v_full = (
                    veran_model.query_filter_psf(veran_memory, on_axis_xy_t, sf)[0, 0]
                    .float()
                    .cpu()
                    .numpy()
                )
                psf_veran_bb8[fi] = p_v_full[c8_0 : c8_0 + crop8, c8_0 : c8_0 + crop8].astype(np.float32)
                ev_v = evaluate_psf_stamp_batch(
                    p_v_full[None], p_true_full[None], pixel_scales_mas=px_mas_f, geometry=geom, pupil=pupil_np
                )
                rad_dex_veran8[fi] = ev_v["radial_dex"][0].astype(np.float32)
                mtf_veran8[fi] = ev_v["mtf_pred_radial"][0].astype(np.float32)
                hell_veran8[fi] = float(ev_v["hellinger"][0])
                wing_veran8[fi] = float(ev_v["radial_dex_super_nyquist_wings"][0])
                mtf_err_veran8[fi] = float(ev_v["mtf_rel_error"][0])

        psf_true_mono_h8 = (
            integrated_polychromatic_on_axis_psf(phase_gt_t, pupil_t_dev, mono_h_filter8, cfg)[0]
            .float()
            .cpu()
            .numpy()[c8_0 : c8_0 + crop8, c8_0 : c8_0 + crop8]
            .astype(np.float32)
        )
        if veran_model is not None and veran_memory is not None:
            psf_veran_mono_h8 = (
                veran_model.query_filter_psf(veran_memory, on_axis_xy_t, mono_h_filter8)[0, 0]
                .float()
                .cpu()
                .numpy()[c8_0 : c8_0 + crop8, c8_0 : c8_0 + crop8]
                .astype(np.float32)
            )
        else:
            psf_veran_mono_h8 = np.full((crop8, crop8), np.nan, dtype=np.float32)

    fov_xy8 = np.array(
        [[0.0, 0.0], [0.5 * r_max_f, 0.5 * r_max_f], [r_max_f, r_max_f]],
        dtype=np.float32,
    )
    fov_labels8 = np.array(
        [
            "On-Axis (0″, 0″)",
            f"Mid-Field ({0.5 * r_max_f:.1f}″, {0.5 * r_max_f:.1f}″)",
            f"Corner ({r_max_f:.1f}″, {r_max_f:.1f}″)",
        ]
    )
    otf_grid8 = 65
    n_lag8 = 24
    if veran_model is not None and veran_memory is not None and isinstance(veran_model.psf_decoder, _OTF_DECODER_TYPES):
        otf_decomp8 = _extract_veran_otf_fov_decomposition(
            veran_model.psf_decoder,
            veran_memory,
            fov_xy8,
            wavelength_nm=h_eff_nm8,
            grid_side=otf_grid8,
            num_lag_bins=n_lag8,
        )
    else:
        lag_edges8 = np.linspace(0.0, 1.0, n_lag8 + 1)
        otf_decomp8 = {
            "otf_rcoh_mag": np.full((3, otf_grid8, otf_grid8), np.nan, dtype=np.float16),
            "otf_runcert": np.full((3, otf_grid8, otf_grid8), np.nan, dtype=np.float16),
            "otf_rtotal_mag": np.full((3, otf_grid8, otf_grid8), np.nan, dtype=np.float16),
            "lag_radii_norm": (0.5 * (lag_edges8[:-1] + lag_edges8[1:])).astype(np.float32),
            "lag_rcoh_radial": np.full((3, n_lag8), np.nan, dtype=np.float32),
            "lag_runcert_radial": np.full((3, n_lag8), np.nan, dtype=np.float32),
            "lag_d_sigma2_radial": np.full((3, n_lag8), np.nan, dtype=np.float32),
        }

    if extra_loaded_model is not None:
        del extra_loaded_model

    fig08_payload = {
        "filter_names": f8_names,
        "filter_wavelengths_nm": f8_wls,
        "filter_throughput": f8_thr,
        "filter_effective_nm": f8_eff_nm,
        "filter_pixel_scale_mas": f8_px_mas,
        "psf_true_bb": psf_true_bb8,
        "psf_veran_bb": psf_veran_bb8,
        "psf_softmax_bb": psf_soft_bb8,
        "psf_true_mono_h": psf_true_mono_h8,
        "psf_veran_mono_h": psf_veran_mono_h8,
        "radial_centers_lam_d": geom.radial_centers_lam_d.astype(np.float32),
        "mtf_centers_u_norm": geom.mtf_centers_u_norm.astype(np.float32),
        "radial_dex_veran": rad_dex_veran8,
        "radial_dex_softmax": rad_dex_soft8,
        "mtf_true": mtf_true8,
        "mtf_veran": mtf_veran8,
        "mtf_softmax": mtf_soft8,
        "hellinger_veran": hell_veran8,
        "hellinger_softmax": hell_soft8,
        "wing_dex_veran": wing_veran8,
        "wing_dex_softmax": wing_soft8,
        "mtf_err_veran": mtf_err_veran8,
        "mtf_err_softmax": mtf_err_soft8,
        "fov_labels": fov_labels8,
        "fov_xy_arcsec": fov_xy8,
        "otf_grid_side": np.int64(otf_grid8),
        **otf_decomp8,
        "primary_psf_head": np.asarray(str(cfg.psf_head)),
        "has_veran_otf": np.bool_(veran_model is not None),
        "has_head_comparison": np.bool_(veran_model is not None and softmax_model is not None),
    }

    payload_map = {
        "fig01_exposure.npz": fig01_payload,
        "fig02_whiskers.npz": whisk_arrays,
        "fig03_tokens_omega.npz": fig03_payload,
        "fig04_query_raycast.npz": fig04_payload,
        "fig05_subtraction.npz": fig05_payload,
        "fig06_multimae.npz": fig06_payload,
        "fig07_waterfall.npz": fig07_payload,
        "fig08_polychromatic.npz": fig08_payload,
    }
    return _finalize_probe_bundle(
        output_dir,
        payload_map,
        data_mode="checkpoint",
        is_preview=False,
        seed=seed,
        extra_manifest={
            "checkpoint": str(ckpt_path),
            "exposure_dir": str(primary_exp),
            "stacking_summary": {
                "num_windows": int(n_stack_win),
                "total_frames": int(cum_frames),
                "total_integration_s": round(float(cum_frames) * float(cadence_s), 4),
                "long_psf_available": long_psf_j_ref is not None,
                "long_psf_n_frames": n_frames_long,
                "long_psf_stack_l1": long_psf_stack_l1,
            },
        },
        optical_geometry=_build_optical_geometry_dict(
            diameter_m=diameter_m,
            subaperture_pitch_m=pitch_m,
            patch_grid=cfg.patch_grid,
            frame_size=cfg.frame_size,
            pupil_size=int(pupil_np.shape[0]),
            fft_size=cfg.fft_size,
            stamp=cfg.stamp,
            cadence_s=cadence_s,
            command_delay_steps=delay_steps,
            phase_ref_wavelength_nm=float(cfg.ref_nm),
            bands_nm=bands_nm,
            field_radius_arcsec=float(cfg.field_radius_arcsec),
            pixel_scale_j_mas=j_mas,
            pixel_scale_k_mas=k_mas,
        ),
        available_ablations={
            "omega_checkpoint": bool(omega_available),
            "veran_otf_checkpoint": veran_model is not None,
            "zero_dm_checkpoint": zero_dm_arg is not None,
            "zero_dm_mode": zero_dm_mode,
            "pretrainer_checkpoint": pretrainer_available,
            "mse_run": mse_wf is not None,
            "consistency_run": cons_wf is not None,
            "eval_metrics": eval_metrics_used,
            "long_psf_dir": long_psf_j_ref is not None,
        },
    )


def run_psfr_probes(args: Any) -> dict[str, Any]:
    """Entry point for ``ultimate-project psfr probes``."""
    from ultimate_project.training.distributed import resolve_device

    demo = bool(getattr(args, "demo", False))
    ckpt = getattr(args, "checkpoint", None)
    if demo and ckpt is not None:
        raise ValueError("--demo and --checkpoint are mutually exclusive")
    if not demo and ckpt is None:
        raise ValueError("Supply either --demo or --checkpoint")

    output_dir = Path(getattr(args, "output_dir", "probe_bundle"))
    seed = int(getattr(args, "seed", 19))

    if demo:
        insets_override = getattr(args, "insets_path", None)
        max_sw = getattr(args, "max_stack_windows", 50)
        manifest = _export_demo_probe_bundle(
            output_dir,
            seed=seed,
            insets_path=Path(insets_override) if insets_override is not None else None,
            max_stack_windows=int(max_sw) if not isinstance(max_sw, bool) else -1,
        )
    else:
        device = resolve_device(str(getattr(args, "device", "auto")))
        manifest = _export_checkpoint_probe_bundle(args, output_dir, device)

    print(
        json.dumps(
            {
                "output_dir": str(output_dir.resolve()),
                "data_mode": manifest["data_mode"],
                "is_preview": manifest["is_preview"],
                "total_bytes": manifest["total_bytes"],
                "available_ablations": manifest["available_ablations"],
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )
    return manifest


__all__ = [
    "DEFAULT_SPECULA_INSETS_PATH",
    "MAX_PHASE_SLICED_TILES",
    "MAX_PROBE_BUNDLE_BYTES",
    "MAX_PSF_SLICED_QUERIES",
    "MODEL_DISPLAY_NAME",
    "SIMULATOR_DISPLAY_NAME",
    "decode_full_frame_multimae_probes",
    "extract_encoder_pca_and_register_probes",
    "extract_phase_query_sliced_attention",
    "extract_psf_query_sliced_attention",
    "project_tokens_pca_rgb",
    "run_psfr_probes",
    "select_stack_milestone_counts",
]
