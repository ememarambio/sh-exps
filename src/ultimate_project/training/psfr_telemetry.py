"""Default-on training history JSONL and WSD probe snapshot telemetry for PSFR runners."""

from __future__ import annotations

from contextlib import AbstractContextManager
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F

from ultimate_project.data.specula import (
    ExposureLike,
    batch_tensor,
    exposure_bands_nm,
    exposure_field_catalog,
    exposure_frames,
    exposure_phase_and_psf_queries,
    exposure_readings,
    select_stratified_field_indices,
)
from ultimate_project.evaluation.psfr_eval import (
    build_stamp_grid_geometry,
    evaluate_phase_window,
    evaluate_psf_stamp_batch,
    resolve_exposure_pixel_scales_mas,
)
from ultimate_project.models import PSFReconstructionTransformer, TubeMaskPretrainer
from ultimate_project.models.densevit import LayerScale
from ultimate_project.models.psfr import (
    UnifiedVeranFieldPSFDecoder,
    VeranFieldPSFDecoder,
    illuminated_subapertures,
    select_rows,
)
from ultimate_project.optics.pupil import SUBARU_DIAMETER_M

LAYERSCALE_LOG_INTERVAL: int = 50
MAX_PROBE_SNAPSHOT_BYTES: int = 1 * 1024 * 1024
MAX_PROBES_DIR_BYTES: int = 25 * 1024 * 1024
PSFR_TB_FIGURE_DPI: int = 110
PSFR_TB_LOG10_EPS: float = 1e-12
SUPERVISED_PROBE_FIGURE_TAG: str = "probes/phase_psf_mtf"
PRETRAIN_PROBE_FIGURE_TAG: str = "probes/multimae_spots_and_dm"
PRETRAIN_EVAL_MODAL_FIGURE_TAG: str = "eval/dm_mode_rmse_nm"
EVAL_WIDEFIELD_FIGURE_TAG: str = "eval/widefield_wing_and_mtf"
EVAL_WIDEFIELD_10S_FIGURE_TAG: str = "eval/widefield_wing_and_mtf_10s"
EVAL_PROBE_10S_FIGURE_TAG: str = "eval/probe_10s_phase_psf_mtf"
EVAL_POLYCHROMATIC_IRCS_10S_FIGURE_TAG: str = "eval/polychromatic_ircs_10s"

_SUPERVISED_PROBE_SCALAR_KEYS: tuple[tuple[str, str], ...] = (
    ("probe/phase_rms_rad", "phase_rms_rad"),
    ("probe/veran_phase_rms_rad", "veran_phase_rms_rad"),
    ("probe/signed_piston_rad", "signed_piston_rad"),
    ("probe/hellinger_j", "hellinger_j"),
    ("probe/hellinger_k", "hellinger_k"),
    ("probe/flux_abs_error_j", "flux_abs_error_j"),
    ("probe/flux_abs_error_k", "flux_abs_error_k"),
    ("probe/radial_dex_core_j", "radial_dex_core_j"),
    ("probe/radial_dex_ao_control_j", "radial_dex_ao_control_j"),
    ("probe/radial_dex_super_nyquist_wings_j", "radial_dex_super_nyquist_wings_j"),
    ("probe/mtf_rel_error_passband_j", "mtf_rel_error_passband_j"),
)

_PRETRAIN_PROBE_SCALAR_KEYS: tuple[tuple[str, str], ...] = (
    ("probe/spots_mse", "spots_mse"),
    ("probe/dm_mse", "dm_mse"),
    ("probe/dm_dropout_mse", "dm_dropout_mse"),
    ("probe/tube_frames", "tube_frames"),
)


def companion_history_path(checkpoint_path: Path) -> Path:
    """Return sibling ``<stem>.history.jsonl`` path for ``checkpoint_path``."""
    stem = checkpoint_path.stem if checkpoint_path.suffix else checkpoint_path.name
    return checkpoint_path.with_name(f"{stem}.history.jsonl")


def companion_probes_dir(checkpoint_path: Path) -> Path:
    """Return sibling ``<stem>.probes`` directory path for ``checkpoint_path``."""
    stem = checkpoint_path.stem if checkpoint_path.suffix else checkpoint_path.name
    return checkpoint_path.with_name(f"{stem}.probes")


def _resolve_parent_telemetry_paths(branch_path: Path) -> tuple[Path | None, Path | None]:
    """Locate read-only parent ``(.history.jsonl, .probes)`` across ``.stable.pt`` / ``.best.pt`` companions."""
    candidates = [branch_path]
    stem = branch_path.stem if branch_path.suffix else branch_path.name
    for role_suffix in (".stable", ".best"):
        if stem.endswith(role_suffix) and len(stem) > len(role_suffix):
            base_stem = stem[: -len(role_suffix)]
            suffix = branch_path.suffix or ".pt"
            candidates.append(branch_path.with_name(f"{base_stem}{suffix}"))

    hist_found: Path | None = None
    probes_found: Path | None = None
    for cand in candidates:
        h_path = companion_history_path(cand)
        if hist_found is None and h_path.is_file():
            hist_found = h_path
        p_dir = companion_probes_dir(cand)
        if probes_found is None and p_dir.is_dir():
            probes_found = p_dir
    return hist_found, probes_found


def _parse_probe_step(path: Path) -> int | None:
    name = path.name
    if not (name.startswith("step_") and name.endswith(".npz")):
        return None
    token = name[len("step_") : -len(".npz")]
    if not token.isdigit():
        return None
    return int(token)


def _read_history_prefix(path: Path | None, start_global_step: int) -> list[dict[str, Any]]:
    if path is None or not path.is_file() or start_global_step <= 0:
        return []
    by_step: dict[int, dict[str, Any]] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        rec = json.loads(line)
        step = int(rec["global_step"])
        if step < start_global_step:
            by_step[step] = rec
    return [by_step[s] for s in sorted(by_step)]


def _atomic_write_history_lines(history_path: Path, records: list[dict[str, Any]]) -> None:
    history_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = history_path.with_name(f"{history_path.name}.{os.getpid()}.tmp")
    body = "".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in records)
    tmp.write_text(body, encoding="utf-8")
    os.replace(tmp, history_path)


def _append_history_line(history_path: Path, record: Mapping[str, Any]) -> None:
    history_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(dict(record), sort_keys=True, allow_nan=False) + "\n"
    with history_path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()


def _prepare_history_and_probes(
    checkpoint_path: Path,
    *,
    start_global_step: int,
    resume: bool,
    branch_path: Path | None,
    probes_active: bool,
    incomplete_epoch_one_based: int | None = None,
) -> tuple[Path, Path]:
    """Initialize or truncate ``<stem>.history.jsonl`` and ``<stem>.probes/`` strictly to ``< start_global_step``."""
    history_path = companion_history_path(checkpoint_path)
    probes_dir = companion_probes_dir(checkpoint_path)

    def _sanitize_incomplete_epoch(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if incomplete_epoch_one_based is None:
            return records
        cleaned: list[dict[str, Any]] = []
        for rec in records:
            if int(rec.get("epoch", -1)) == int(incomplete_epoch_one_based):
                rec_copy = dict(rec)
                for stale_key in ("epoch_end", "horizon_end", "train_epoch_losses", "val_metrics"):
                    rec_copy.pop(stale_key, None)
                cleaned.append(rec_copy)
            else:
                cleaned.append(rec)
        return cleaned

    if resume:
        prefix = _sanitize_incomplete_epoch(_read_history_prefix(history_path, start_global_step))
        _atomic_write_history_lines(history_path, prefix)
        if probes_dir.is_dir():
            for p_file in list(probes_dir.glob("step_*.npz")):
                p_step = _parse_probe_step(p_file)
                if p_step is not None and p_step >= start_global_step:
                    p_file.unlink()
        if probes_active:
            probes_dir.mkdir(parents=True, exist_ok=True)
    elif branch_path is not None:
        parent_hist, parent_probes = _resolve_parent_telemetry_paths(branch_path)
        prefix = _sanitize_incomplete_epoch(_read_history_prefix(parent_hist, start_global_step))
        _atomic_write_history_lines(history_path, prefix)
        if probes_dir.is_dir():
            for p_file in list(probes_dir.glob("step_*.npz")):
                p_file.unlink()
        if probes_active:
            probes_dir.mkdir(parents=True, exist_ok=True)
            if parent_probes is not None and start_global_step > 0:
                for src_file in sorted(parent_probes.glob("step_*.npz")):
                    p_step = _parse_probe_step(src_file)
                    if p_step is not None and p_step < start_global_step:
                        shutil.copy2(src_file, probes_dir / src_file.name)
        elif probes_dir.is_dir() and not any(probes_dir.iterdir()):
            probes_dir.rmdir()
    else:
        _atomic_write_history_lines(history_path, [])
        if probes_dir.is_dir():
            for p_file in list(probes_dir.glob("step_*.npz")):
                p_file.unlink()
        if probes_active:
            probes_dir.mkdir(parents=True, exist_ok=True)
        elif probes_dir.is_dir() and not any(probes_dir.iterdir()):
            probes_dir.rmdir()

    return history_path, probes_dir


def build_probe_step_schedule(
    total_updates: int,
    warmup_steps: int,
    cooldown_start: int,
    *,
    max_warmup: int = 8,
    max_plateau: int = 6,
    max_cooldown: int = 10,
) -> tuple[int, ...]:
    """Select ``<= 24`` 0-based update steps: log-spaced warmup, sparse plateau, dense WSD cooldown."""
    if total_updates < 1:
        raise ValueError("total_updates must be positive")
    w_end = min(max(int(warmup_steps), 0), total_updates)
    c_start = min(max(int(cooldown_start), w_end), total_updates)

    chosen: set[int] = {0, total_updates - 1}
    if w_end > 0 and max_warmup > 0:
        n_w = min(max_warmup, w_end)
        geom = np.geomspace(1.0, float(w_end), num=n_w) - 1.0
        for val in geom:
            chosen.add(min(w_end - 1, max(0, int(round(float(val))))))
        chosen.add(0)
        chosen.add(w_end - 1)

    n_plat = c_start - w_end
    if n_plat > 0 and max_plateau > 0:
        n_p = min(max_plateau, n_plat)
        lin_p = np.linspace(float(w_end), float(c_start - 1), num=n_p)
        for val in lin_p:
            chosen.add(min(c_start - 1, max(w_end, int(round(float(val))))))
        chosen.add(c_start - 1)

    n_cool = total_updates - c_start
    if n_cool > 0 and max_cooldown > 0:
        n_c = min(max_cooldown, n_cool)
        lin_c = np.linspace(float(c_start), float(total_updates - 1), num=n_c)
        for val in lin_c:
            chosen.add(min(total_updates - 1, max(c_start, int(round(float(val))))))
        chosen.add(c_start)
        chosen.add(total_updates - 1)

    return tuple(sorted(chosen))


def _step_schedule_phase(
    step_idx: int,
    warmup_steps: int,
    cooldown_start: int,
    schedule: str = "wsd",
) -> str:
    if step_idx < warmup_steps:
        return "warmup"
    if schedule == "wsd":
        return "cooldown" if step_idx >= cooldown_start else "stable"
    return "cosine"


def compute_layerscale_rms(model: torch.nn.Module) -> dict[str, float]:
    """Compute float32 RMS of ``LayerScale.gamma`` gates overall and per architectural stage."""
    buckets: dict[str, list[torch.Tensor]] = {"all": []}
    for name, module in model.named_modules():
        if isinstance(module, LayerScale):
            g = module.gamma.detach().float().reshape(-1)
            buckets["all"].append(g)
            if name.startswith("encoder.") or ".encoder." in name:
                buckets.setdefault("encoder", []).append(g)
            elif name.startswith("phase_decoder.") or ".phase_decoder." in name:
                buckets.setdefault("phase_decoder", []).append(g)
            elif name.startswith("psf_decoder.") or ".psf_decoder." in name:
                buckets.setdefault("psf_decoder", []).append(g)
            else:
                buckets.setdefault("decoder", []).append(g)
    out: dict[str, float] = {}
    for key, tensors in sorted(buckets.items()):
        if tensors:
            cat = torch.cat(tensors)
            out[key] = float(torch.sqrt(torch.mean(cat * cat)).item())
    return out


def _atomic_save_probe_npz(probes_dir: Path, step_idx: int, payload: Mapping[str, Any]) -> Path:
    probes_dir.mkdir(parents=True, exist_ok=True)
    out_path = probes_dir / f"step_{step_idx:06d}.npz"
    tmp_path = probes_dir / f"step_{step_idx:06d}.{os.getpid()}.tmp.npz"
    np.savez_compressed(tmp_path, **payload)
    snap_bytes = tmp_path.stat().st_size
    if snap_bytes > MAX_PROBE_SNAPSHOT_BYTES:
        tmp_path.unlink(missing_ok=True)
        raise ValueError(
            f"Probe snapshot step_{step_idx:06d}.npz is {snap_bytes} bytes, exceeding 1 MB limit"
        )
    existing_other = sum(
        p.stat().st_size for p in probes_dir.glob("step_*.npz") if p.name != out_path.name
    )
    if existing_other + snap_bytes >= MAX_PROBES_DIR_BYTES:
        tmp_path.unlink(missing_ok=True)
        raise ValueError(
            f"Probe directory {probes_dir} would reach {existing_other + snap_bytes} bytes (>= 25 MB cap)"
        )
    os.replace(tmp_path, out_path)
    return out_path


def _load_exposure_inputs(
    path: ExposureLike,
    pupil: np.ndarray,
    names: list[str],
    modes: int,
    cadence_s: float,
    delay_steps: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    frames = exposure_frames(path, pupil, cadence_s).to(device)
    readings = exposure_readings(
        path,
        names,
        modes,
        frames.shape[1],
        cadence_s=cadence_s,
        delay_steps=delay_steps,
    )
    commands = batch_tensor(readings.pop("dm")[0], device)
    telemetry = {
        name: (batch_tensor(values, device), batch_tensor(times, device))
        for name, (values, times) in readings.items()
    }
    return frames, commands, telemetry


def _sdpa_backend_context(device: torch.device) -> AbstractContextManager[Any]:
    from ultimate_project.training import psfr_runners

    return psfr_runners._sdpa_backend_context(device)


@torch.inference_mode()
def _capture_supervised_probe(
    base_model: PSFReconstructionTransformer,
    probe_dir: ExposureLike,
    pupil: np.ndarray,
    names: list[str],
    modes: int,
    *,
    cadence_s: float,
    command_delay_steps: int,
    command_mode: str,
    step_idx: int,
    epoch_one_based: int,
    lr: float,
    schedule_phase: str,
    device: torch.device,
    use_bf16: bool | None = None,
    query_chunk: int = 256,
) -> dict[str, Any]:
    """Capture compact float16/float32 supervised phase, PSF, radial dex, and MTF probe arrays."""
    if use_bf16 is None:
        use_bf16 = device.type == "mps" or (
            device.type == "cuda" and torch.cuda.is_bf16_supported()
        )
    was_training = base_model.training
    base_model.eval()
    try:
        with torch.random.fork_rng(devices=[]):
            frames, commands, telemetry = _load_exposure_inputs(
                probe_dir,
                pupil,
                names,
                modes,
                cadence_s,
                command_delay_steps,
                device,
            )
            if command_mode == "zero":
                commands = torch.zeros_like(commands)
            field_ids, field_xy = exposure_field_catalog(probe_dir)
            n_panel = min(16, len(field_ids))
            target_phase, queries, target_stamps = exposure_phase_and_psf_queries(
                probe_dir,
                pupil,
                mode="val",
                num_fields=n_panel,
                device=device,
                frames_expected=frames.shape[1],
            )
            sel_indices = select_stratified_field_indices(field_ids, field_xy, n_panel)
            is_veran_decoder = isinstance(base_model.psf_decoder, VeranFieldPSFDecoder)
            is_unified_decoder = isinstance(base_model.psf_decoder, UnifiedVeranFieldPSFDecoder)
            oa_phase: torch.Tensor | None = None
            with _sdpa_backend_context(device), torch.autocast(
                device.type,
                dtype=torch.bfloat16,
                enabled=use_bf16,
            ):
                memory = base_model.encode(frames, commands, telemetry=telemetry)
                psf_parts: list[torch.Tensor] = []
                if is_unified_decoder:
                    phase_pred_opt: torch.Tensor | None = None
                    for q_chunk in queries.split(query_chunk, dim=1):
                        if phase_pred_opt is None and bool(
                            (q_chunk[..., :2].detach().abs() <= 1e-6).all(dim=-1).any(dim=1).all()
                        ):
                            psf_chunk, oa_chunk = base_model.psf_decoder(
                                memory, q_chunk, return_on_axis_phase=True
                            )
                            psf_parts.append(psf_chunk.float())
                            phase_pred_opt = oa_chunk.float()
                        else:
                            psf_parts.append(base_model.psf_decoder(memory, q_chunk).float())
                    phase_pred = (
                        base_model.decode_phase(memory).float()
                        if phase_pred_opt is None
                        else phase_pred_opt
                    )
                else:
                    phase_pred = base_model.decode_phase(memory).float()
                    for q_chunk in queries.split(query_chunk, dim=1):
                        if is_veran_decoder and oa_phase is None:
                            psf_chunk, parity_aux = base_model.psf_decoder(
                                memory, q_chunk, return_parity_aux=True
                            )
                            psf_parts.append(psf_chunk.float())
                            cand_oa = (
                                parity_aux.get("on_axis_phase")
                                if isinstance(parity_aux, Mapping)
                                else None
                            )
                            if cand_oa is not None and cand_oa.numel() > 0:
                                oa_phase = cand_oa.float()
                        else:
                            psf_parts.append(base_model.psf_decoder(memory, q_chunk).float())
            psf_pred = torch.cat(psf_parts, dim=1).float()
            phase_pred = phase_pred.float()

            bands_nm = exposure_bands_nm(probe_dir)
            cfg = base_model.cfg

            phase_pred_np = phase_pred[0].cpu().numpy()
            phase_true_np = target_phase[0].cpu().numpy()
            phase_stats = evaluate_phase_window(phase_pred_np, phase_true_np, pupil)
            veran_phase_rms_rad: float | None = None
            if is_unified_decoder:
                unified_rms_val = float(phase_stats["phase_rms_rad"])
                if math.isfinite(unified_rms_val):
                    veran_phase_rms_rad = unified_rms_val
            elif oa_phase is not None and oa_phase.numel() > 0:
                oa_eval = oa_phase.float()
                if tuple(oa_eval.shape[-2:]) != tuple(pupil.shape):
                    oa_eval = F.interpolate(
                        oa_eval, size=tuple(pupil.shape), mode="bilinear", align_corners=False
                    )
                veran_rms_val = float(
                    evaluate_phase_window(oa_eval[0].float().cpu().numpy(), phase_true_np, pupil)[
                        "phase_rms_rad"
                    ]
                )
                if math.isfinite(veran_rms_val):
                    veran_phase_rms_rad = veran_rms_val

            psf_pred_np = psf_pred[0].cpu().numpy().reshape(len(sel_indices), 2, cfg.stamp, cfg.stamp)
            psf_true_np = target_stamps[0].cpu().numpy().reshape(len(sel_indices), 2, cfg.stamp, cfg.stamp)
            j_mas, k_mas = resolve_exposure_pixel_scales_mas(
                probe_dir,
                bands_nm,
                pupil_diameter_px=int(pupil.shape[0]),
                fft_size=cfg.fft_size,
            )
            scales_pair = np.broadcast_to(
                np.array([j_mas, k_mas], dtype=np.float64)[None, :],
                (len(sel_indices), 2),
            ).reshape(-1)
            geom = build_stamp_grid_geometry(
                cfg.stamp,
                pupil_diameter_px=int(pupil.shape[0]),
                fft_size=cfg.fft_size,
                patch_grid=cfg.patch_grid,
            )
            batch_metrics = evaluate_psf_stamp_batch(
                psf_pred_np.reshape(-1, cfg.stamp, cfg.stamp),
                psf_true_np.reshape(-1, cfg.stamp, cfg.stamp),
                pixel_scales_mas=scales_pair,
                geometry=geom,
                pupil=pupil,
            )

            rad_dex = batch_metrics["radial_dex"].reshape(len(sel_indices), 2, -1)
            rad_pred = batch_metrics["radial_pred"].reshape(len(sel_indices), 2, -1)
            rad_true = batch_metrics["radial_true"].reshape(len(sel_indices), 2, -1)
            mtf_rel = batch_metrics["mtf_rel_error_curve"].reshape(len(sel_indices), 2, -1)
            mtf_pred = batch_metrics["mtf_pred_radial"].reshape(len(sel_indices), 2, -1)
            mtf_true = batch_metrics["mtf_true_radial"].reshape(len(sel_indices), 2, -1)
            hell_arr = np.asarray(batch_metrics["hellinger"]).reshape(len(sel_indices), 2)
            flux_err_arr = np.asarray(batch_metrics["flux_abs_error"]).reshape(len(sel_indices), 2)
            dex_core_arr = np.asarray(batch_metrics["radial_dex_core"]).reshape(len(sel_indices), 2)
            dex_ao_arr = np.asarray(batch_metrics["radial_dex_ao_control"]).reshape(len(sel_indices), 2)
            dex_wings_arr = np.asarray(batch_metrics["radial_dex_super_nyquist_wings"]).reshape(len(sel_indices), 2)
            mtf_err_arr = np.asarray(batch_metrics["mtf_rel_error"]).reshape(len(sel_indices), 2)

            from ultimate_project.optics.pupil import PUPIL_SUPPORT_EPS

            t_mid = phase_pred_np.shape[0] // 2
            illum = pupil > PUPIL_SUPPORT_EPS
            p_mid = phase_pred_np[t_mid].copy()
            t_mid_arr = phase_true_np[t_mid].copy()
            p_mid[illum] = p_mid[illum] - float(np.mean(p_mid[illum]))
            t_mid_arr[illum] = t_mid_arr[illum] - float(np.mean(t_mid_arr[illum]))
            p_mid[~illum] = 0.0
            t_mid_arr[~illum] = 0.0

            outer_slot = len(sel_indices) - 1
            panel_slots = [0, outer_slot] if len(sel_indices) > 1 else [0]
            payload: dict[str, Any] = {
                "probe_kind": np.asarray("supervised"),
                "global_step": np.int64(step_idx),
                "epoch": np.int64(epoch_one_based),
                "lr": np.float32(lr),
                "schedule_phase": np.asarray(schedule_phase),
                "bands_nm": np.asarray(bands_nm, dtype=np.float32),
                "panel_field_xy_arcsec": np.asarray(field_xy[sel_indices[panel_slots]], dtype=np.float32),
                "phase_rms_rad": np.float32(phase_stats["phase_rms_rad"]),
                "signed_piston_rad": np.float32(phase_stats["signed_piston_rad"]),
                "hellinger_j": np.float32(np.mean(hell_arr[:, 0])),
                "hellinger_k": np.float32(np.mean(hell_arr[:, 1])),
                "flux_abs_error_j": np.float32(np.mean(flux_err_arr[:, 0])),
                "flux_abs_error_k": np.float32(np.mean(flux_err_arr[:, 1])),
                "radial_dex_core_j": np.float32(np.mean(dex_core_arr[:, 0])),
                "radial_dex_ao_control_j": np.float32(np.mean(dex_ao_arr[:, 0])),
                "radial_dex_super_nyquist_wings_j": np.float32(np.mean(dex_wings_arr[:, 0])),
                "mtf_rel_error_passband_j": np.float32(np.mean(mtf_err_arr[:, 0])),
                "radial_bin_centers_lam_d": geom.radial_centers_lam_d.astype(np.float32),
                "radial_bin_counts": geom.radial_bin_counts,
                "radial_dex_j": rad_dex[:, 0, :].mean(axis=0).astype(np.float32),
                "radial_dex_k": rad_dex[:, 1, :].mean(axis=0).astype(np.float32),
                "radial_pred_on_axis_j": rad_pred[0, 0, :].astype(np.float32),
                "radial_true_on_axis_j": rad_true[0, 0, :].astype(np.float32),
                "mtf_bin_centers_u_norm": geom.mtf_centers_u_norm.astype(np.float32),
                "mtf_bin_counts": geom.mtf_bin_counts,
                "mtf_passband_mask": geom.mtf_passband_mask,
                "mtf_rel_error_j": mtf_rel[:, 0, :].mean(axis=0).astype(np.float32),
                "mtf_rel_error_k": mtf_rel[:, 1, :].mean(axis=0).astype(np.float32),
                "mtf_pred_on_axis_j": mtf_pred[0, 0, :].astype(np.float32),
                "mtf_true_on_axis_j": mtf_true[0, 0, :].astype(np.float32),
                "phase_pred_mid_j_rad": p_mid.astype(np.float16),
                "phase_true_mid_j_rad": t_mid_arr.astype(np.float16),
                "psf_pred_panel": psf_pred_np[panel_slots].astype(np.float32),
                "psf_true_panel": psf_true_np[panel_slots].astype(np.float32),
            }
            if veran_phase_rms_rad is not None:
                payload["veran_phase_rms_rad"] = np.float32(veran_phase_rms_rad)
            return payload
    finally:
        if was_training:
            base_model.train()


@torch.no_grad()
def _capture_pretrain_probe(
    base_trainer: TubeMaskPretrainer,
    probe_dir: ExposureLike,
    probe_wind: float,
    pupil: np.ndarray,
    names: list[str],
    modes: int,
    *,
    subaperture_pitch_m: float,
    cadence_s: float,
    command_delay_steps: int,
    mask_fraction: float,
    source_dropout: float,
    max_targets: int,
    seed: int,
    step_idx: int,
    epoch_one_based: int,
    lr: float,
    schedule_phase: str,
    device: torch.device,
) -> dict[str, Any]:
    """Capture compact float16 sinh-inverted electron spots, 100% DM dropout OPD, and masked MSEs."""
    was_training = base_trainer.training
    base_trainer.eval()
    try:
        with torch.random.fork_rng(devices=[]):
            frames, commands, telemetry = _load_exposure_inputs(
                probe_dir,
                pupil,
                names,
                modes,
                cadence_s,
                command_delay_steps,
                device,
            )
            gen = torch.Generator(device=device).manual_seed(seed + 9_000_007)
            result = base_trainer(
                frames,
                probe_wind,
                dm_commands=commands,
                telemetry=telemetry,
                source_dropout=source_dropout,
                subaperture_pitch_m=subaperture_pitch_m,
                cadence_s=cadence_s,
                mask_fraction=mask_fraction,
                max_targets=max_targets,
                generator=gen,
            )
            cfg = base_trainer.encoder.cfg
            time_len = int(frames.shape[1])
            t_mid = time_len // 2
            mask = result["mask"]
            vis_rows = result["visible_rows"]

            active = illuminated_subapertures(base_trainer.registered_pupil, cfg.patch_grid)
            vis_mid = mask.visible[0, t_mid]
            vis_grid = torch.zeros(cfg.patch_grid * cfg.patch_grid, dtype=torch.bool, device=device)
            vis_grid[vis_mid] = True
            hid_mid = active[~vis_grid[active]]

            timeline = torch.arange(time_len, device=device).unsqueeze(0)
            spots_per_frame = int(mask.visible.shape[2])
            ctx_vis: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
            key_times = [timeline.repeat_interleave(spots_per_frame, 1)]
            dm_keep = vis_rows.get("dm")
            if dm_keep is not None and dm_keep.shape[1] > 0:
                key_times.append(select_rows(timeline, dm_keep).repeat_interleave(cfg.command_tokens, 1))
            for t_name, (vals, pos) in telemetry.items():
                keep_t = vis_rows.get(t_name)
                if keep_t is not None and keep_t.shape[1] > 0:
                    ts = select_rows(pos, keep_t)
                    key_times.append(ts)
                    ctx_vis[t_name] = (select_rows(vals, keep_t), ts)

            memory = base_trainer.encoder(
                frames,
                commands,
                mask.visible,
                command_rows=dm_keep,
                telemetry=ctx_vis,
            )
            keys, key_pos = base_trainer._build_memory_and_key_pos(memory)
            key_times_cat = torch.cat(key_times, dim=1)

            recon_frame = frames[0, t_mid].detach().float().clone()
            side = cfg.frame_size // cfg.patch_grid
            if hid_mid.numel() > 0:
                q_pos_table = base_trainer.query_position.get_pos(device=device, dtype=keys.dtype)[0]
                q_hid = q_pos_table[hid_mid].unsqueeze(0)
                t_hid = torch.full((1, int(hid_mid.numel())), t_mid, dtype=torch.long, device=device)
                pred_parts = []
                for q_c, t_c in zip(q_hid.split(256, dim=1), t_hid.split(256, dim=1)):
                    dec_c = base_trainer.cross(
                        q_c,
                        keys,
                        key_pos,
                        query_times=t_c,
                        key_times=key_times_cat,
                    )
                    pred_parts.append(base_trainer.readout(dec_c).float())
                pred_electrons = torch.sinh(torch.cat(pred_parts, dim=1)[0]).reshape(-1, side, side)
                for idx_local, patch_id in enumerate(hid_mid.tolist()):
                    py = (patch_id // cfg.patch_grid) * side
                    px = (patch_id % cfg.patch_grid) * side
                    recon_frame[py : py + side, px : px + side] = pred_electrons[idx_local]

            empty_cmd_rows = timeline[:, :0]
            key_times_nodm = [timeline.repeat_interleave(spots_per_frame, 1)]
            ctx_nodm: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
            for t_name, (vals, pos) in telemetry.items():
                key_times_nodm.append(pos)
                ctx_nodm[t_name] = (vals, pos)
            mem_nodm = base_trainer.encoder(
                frames,
                commands,
                mask.visible,
                command_rows=empty_cmd_rows,
                telemetry=ctx_nodm,
            )
            keys_nodm, key_pos_nodm = base_trainer._build_memory_and_key_pos(mem_nodm)
            kt_nodm_cat = torch.cat(key_times_nodm, dim=1)
            dm_norm_pred = base_trainer.source_heads["dm"](
                timeline,
                keys_nodm,
                key_pos_nodm,
                kt_nodm_cat,
            ).float()
            dm_dropout_mse = float(
                F.mse_loss(dm_norm_pred, commands.float() / base_trainer.command_scale).item()
            )
            dm_recon_opd = (dm_norm_pred * base_trainer.command_scale)[0].cpu().numpy()
            dm_true_opd = commands[0].detach().float().cpu().numpy()
            t_keep = min(time_len, 100)

            payload: dict[str, Any] = {
                "probe_kind": np.asarray("pretrain"),
                "global_step": np.int64(step_idx),
                "epoch": np.int64(epoch_one_based),
                "lr": np.float32(lr),
                "schedule_phase": np.asarray(schedule_phase),
                "tube_frames": np.int64(int(mask.tube_frames[0].item())),
                "spots_mse": np.float32(float(result["losses"]["spots"].item())),
                "dm_mse": np.float32(float(result["losses"].get("dm", torch.tensor(math.nan)).item())),
                "dm_dropout_mse": np.float32(dm_dropout_mse),
                "visible_spot_mask_mid": vis_grid.reshape(cfg.patch_grid, cfg.patch_grid).cpu().numpy().astype(np.uint8),
                "spot_frame_true_electrons": frames[0, t_mid].detach().float().cpu().numpy().astype(np.float16),
                "spot_frame_recon_electrons": recon_frame.cpu().numpy().astype(np.float16),
                "dm_true_opd_nm": dm_true_opd[:t_keep].astype(np.float16),
                "dm_recon_dropout_opd_nm": dm_recon_opd[:t_keep].astype(np.float16),
            }
            for src_name, src_loss in sorted(result["losses"].items()):
                if src_name not in {"spots", "dm"}:
                    payload[f"telemetry_{src_name}_mse"] = np.float32(float(src_loss.item()))
            return payload
    finally:
        if was_training:
            base_trainer.train()


def ensure_tensorboard_available() -> Any:
    """Import and return TensorBoard ``SummaryWriter`` or fail fast with ``ImportError``."""
    try:
        import tensorboard as _tb  # noqa: F401
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as exc:
        raise ImportError(
            "TensorBoard logging requested via --tb-logdir, but 'tensorboard' is unavailable "
            "in this Python environment. Install 'tensorboard' or omit --tb-logdir."
        ) from exc
    return SummaryWriter


def resolve_psfr_purge_step(*, resume: bool, start_global_step: int) -> int | None:
    """Return ``int(start_global_step)`` strictly when resuming past step 0, else ``None``."""
    if isinstance(start_global_step, bool) or int(start_global_step) < 0:
        raise ValueError("start_global_step must be a nonnegative integer")
    step = int(start_global_step)
    if bool(resume) and step > 0:
        return step
    return None


def create_psfr_summary_writer(
    tb_logdir: str | os.PathLike[str] | None,
    *,
    is_rank_zero: bool = True,
    purge_step: int | None = None,
    resume: bool = False,
    start_global_step: int = 0,
) -> Any:
    """Lazily initialize a rank-0 ``SummaryWriter`` when ``tb_logdir`` is provided.

    All ranks check ``tensorboard`` availability so DDP workers fail fast together
    with ``ImportError`` if ``tensorboard`` is missing, while only rank 0 creates
    ``tb_logdir`` and opens event files. ``purge_step`` is passed to ``SummaryWriter``
    strictly when positive (never ``purge_step=0`` on fresh step-0 runs).
    """
    if tb_logdir is None:
        return None
    log_dir_str = os.fspath(tb_logdir)
    if not str(log_dir_str).strip():
        raise ValueError("tb_logdir must be a non-empty path")

    summary_writer_cls = ensure_tensorboard_available()

    if purge_step is not None:
        if isinstance(purge_step, bool) or int(purge_step) < 0:
            raise ValueError("purge_step must be a nonnegative integer")
        effective_purge: int | None = int(purge_step) if int(purge_step) > 0 else None
    else:
        effective_purge = resolve_psfr_purge_step(
            resume=resume,
            start_global_step=start_global_step,
        )

    if not is_rank_zero:
        return None

    os.makedirs(log_dir_str, exist_ok=True)
    if effective_purge is not None:
        return summary_writer_cls(log_dir=log_dir_str, purge_step=effective_purge)
    return summary_writer_cls(log_dir=log_dir_str)


def _default_mplconfigdir() -> str:
    uid_token = getattr(os, "getuid", os.getpid)()
    return str(Path(tempfile.gettempdir()) / f"mpl_psfr_tb_{uid_token}")


def _import_agg_figure_tools() -> tuple[Any, Any, Any, Any]:
    os.environ.setdefault("MPLCONFIGDIR", _default_mplconfigdir())
    import matplotlib

    if "matplotlib.pyplot" not in sys.modules:
        matplotlib.use("Agg")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    import matplotlib.pyplot as plt

    return matplotlib, Figure, FigureCanvasAgg, plt


def _as_float32_array(arr: Any, *, name: str) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(out)):
        out = np.nan_to_num(out, nan=0.0, posinf=65504.0, neginf=-65504.0).astype(
            np.float32, copy=False
        )
    if out.dtype != np.float32:
        raise TypeError(f"{name} could not be converted to float32")
    return out


def _scalar_float_or_none(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    arr = np.asarray(value)
    if arr.ndim != 0:
        if arr.size != 1:
            return None
        arr = arr.reshape(())
    raw_item = arr.item()
    if raw_item is None or isinstance(raw_item, bool):
        return None
    val = float(raw_item)
    return val if math.isfinite(val) else None


def extract_supervised_probe_scalars(probe: Mapping[str, Any]) -> dict[str, float]:
    """Extract finite ``probe/*`` scalar metrics from a supervised WSD probe dict."""
    scalars: dict[str, float] = {}
    for tag, src_key in _SUPERVISED_PROBE_SCALAR_KEYS:
        if src_key in probe:
            val = _scalar_float_or_none(probe[src_key])
            if val is not None:
                scalars[tag] = val
    return scalars


def extract_pretrain_probe_scalars(probe: Mapping[str, Any]) -> dict[str, float]:
    """Extract finite ``probe/*`` scalar metrics from a MultiMAE pretrain WSD probe dict."""
    scalars: dict[str, float] = {}
    for tag, src_key in _PRETRAIN_PROBE_SCALAR_KEYS:
        if src_key in probe:
            val = _scalar_float_or_none(probe[src_key])
            if val is not None:
                scalars[tag] = val
    for key in sorted(probe):
        if key.startswith("telemetry_") and key.endswith("_mse"):
            val = _scalar_float_or_none(probe[key])
            if val is not None:
                scalars[f"probe/{key}"] = val
    return scalars


def render_supervised_probe_figure(
    probe: Mapping[str, Any],
    *,
    dpi: int = PSFR_TB_FIGURE_DPI,
    suptitle_override: str | None = None,
    long_exposure_10s: bool = False,
) -> Any:
    """Render an ``Agg``-safe 2x3 Matplotlib figure for ``probes/phase_psf_mtf`` or ``eval/probe_10s_phase_psf_mtf``.

    Casts all ``float16`` arrays to ``float32``, clamps PSF intensities at
    ``eps = 1e-12`` before ``log10``, labels exact physical units (``1250 nm``,
    ``2200 nm``, ``rad``, ``0.5 lam/D``, ``D = 7.92223 m``, ``lam/D``, ``dex``,
    ``u/(D/lam)``), and closes the figure on error so no figure handles leak.
    """
    if int(dpi) < 36:
        raise ValueError("dpi must be >= 36")

    phase_true = _as_float32_array(probe["phase_true_mid_j_rad"], name="phase_true_mid_j_rad")
    phase_pred = _as_float32_array(probe["phase_pred_mid_j_rad"], name="phase_pred_mid_j_rad")
    if phase_true.ndim != 2 or phase_pred.shape != phase_true.shape:
        raise ValueError(
            f"Expected matching 2D pupil phase maps, got {phase_true.shape} and {phase_pred.shape}"
        )
    phase_res = (phase_pred - phase_true).astype(np.float32, copy=False)

    psf_true = _as_float32_array(probe["psf_true_panel"], name="psf_true_panel")
    psf_pred = _as_float32_array(probe["psf_pred_panel"], name="psf_pred_panel")
    if (
        psf_true.ndim != 4
        or psf_pred.shape != psf_true.shape
        or psf_true.shape[0] < 1
        or psf_true.shape[1] < 2
    ):
        raise ValueError(
            f"Expected matching [K, 2, S, S] PSF panels, got {psf_true.shape} and {psf_pred.shape}"
        )

    r_lam_d = _as_float32_array(probe["radial_bin_centers_lam_d"], name="radial_bin_centers_lam_d")
    dex_j = _as_float32_array(probe["radial_dex_j"], name="radial_dex_j")
    dex_k = _as_float32_array(probe["radial_dex_k"], name="radial_dex_k")
    u_norm = _as_float32_array(probe["mtf_bin_centers_u_norm"], name="mtf_bin_centers_u_norm")
    mtf_true_j = _as_float32_array(probe["mtf_true_on_axis_j"], name="mtf_true_on_axis_j")
    mtf_pred_j = _as_float32_array(probe["mtf_pred_on_axis_j"], name="mtf_pred_on_axis_j")
    mtf_rel_j = _as_float32_array(probe["mtf_rel_error_j"], name="mtf_rel_error_j")
    if r_lam_d.ndim != 1 or dex_j.shape != r_lam_d.shape or dex_k.shape != r_lam_d.shape:
        raise ValueError("Radial dex arrays must be 1D with matching lengths")
    if u_norm.ndim != 1 or mtf_true_j.shape != u_norm.shape or mtf_pred_j.shape != u_norm.shape or mtf_rel_j.shape != u_norm.shape:
        raise ValueError("MTF radial arrays must be 1D with matching lengths")

    bands_nm = _as_float32_array(probe.get("bands_nm", [1250.0, 2200.0]), name="bands_nm").reshape(-1)
    j_nm = float(bands_nm[0]) if bands_nm.size >= 1 else 1250.0
    k_nm = float(bands_nm[1]) if bands_nm.size >= 2 else 2200.0

    field_xy = _as_float32_array(
        probe.get("panel_field_xy_arcsec", np.zeros((psf_true.shape[0], 2), dtype=np.float32)),
        name="panel_field_xy_arcsec",
    )
    step_idx = int(np.asarray(probe.get("global_step", 0)).item())
    epoch = int(np.asarray(probe.get("epoch", 1)).item())
    lr_val = _scalar_float_or_none(probe.get("lr", 0.0)) or 0.0
    sched_phase = str(np.asarray(probe.get("schedule_phase", "wsd")).item())
    phase_rms = _scalar_float_or_none(probe.get("phase_rms_rad", 0.0)) or 0.0
    veran_rms = (
        _scalar_float_or_none(probe["veran_phase_rms_rad"])
        if "veran_phase_rms_rad" in probe
        else None
    )
    hell_j = _scalar_float_or_none(probe.get("hellinger_j", 0.0)) or 0.0
    hell_k = _scalar_float_or_none(probe.get("hellinger_k", 0.0)) or 0.0
    mtf_err_j = _scalar_float_or_none(probe.get("mtf_rel_error_passband_j", 0.0)) or 0.0

    eps_f32 = np.float32(PSFR_TB_LOG10_EPS)
    psf_true_log10 = np.log10(np.maximum(psf_true, eps_f32)).astype(np.float32, copy=False)
    psf_pred_log10 = np.log10(np.maximum(psf_pred, eps_f32)).astype(np.float32, copy=False)

    n_slots = min(2, int(psf_true_log10.shape[0]))
    stamp_h, stamp_w = int(psf_true_log10.shape[2]), int(psf_true_log10.shape[3])
    psf_rows = [
        np.concatenate(
            [
                psf_true_log10[slot_i, 0],
                psf_pred_log10[slot_i, 0],
                psf_true_log10[slot_i, 1],
                psf_pred_log10[slot_i, 1],
            ],
            axis=1,
        )
        for slot_i in range(n_slots)
    ]
    psf_mosaic = np.concatenate(psf_rows, axis=0).astype(np.float32, copy=False)

    phase_vmax = max(
        float(np.percentile(np.abs(np.concatenate([phase_true.ravel(), phase_pred.ravel()])), 99.0)),
        1e-4,
    )
    res_vmax = max(float(np.percentile(np.abs(phase_res.ravel()), 99.0)), 1e-4)
    psf_vmax = float(np.max(psf_mosaic))
    psf_vmin = max(psf_vmax - 5.5, float(np.log10(PSFR_TB_LOG10_EPS)))
    if psf_vmax <= psf_vmin:
        psf_vmin = psf_vmax - 1.0

    matplotlib, Figure, FigureCanvasAgg, plt = _import_agg_figure_tools()
    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.0,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    }
    with matplotlib.rc_context(rc):
        fig = Figure(figsize=(12.0, 6.8), dpi=int(dpi), constrained_layout=True)
        FigureCanvasAgg(fig)
        axes = fig.subplots(2, 3)
        try:
            im_t = axes[0, 0].imshow(
                phase_true,
                cmap="RdBu_r",
                vmin=-phase_vmax,
                vmax=phase_vmax,
                origin="lower",
                interpolation="nearest",
            )
            axes[0, 0].set_title(f"Ground-Truth Phase ({j_nm:.0f} nm, rad)")
            axes[0, 0].set_xlabel("Pupil x (px)")
            axes[0, 0].set_ylabel("Pupil y (px)")
            fig.colorbar(im_t, ax=axes[0, 0], fraction=0.046, pad=0.03, label="Phase (rad)")

            im_p = axes[0, 1].imshow(
                phase_pred,
                cmap="RdBu_r",
                vmin=-phase_vmax,
                vmax=phase_vmax,
                origin="lower",
                interpolation="nearest",
            )
            axes[0, 1].set_title(f"PSFR Pred Phase ({j_nm:.0f} nm, rad)")
            axes[0, 1].set_xlabel("Pupil x (px)")
            axes[0, 1].set_ylabel("Pupil y (px)")
            fig.colorbar(im_p, ax=axes[0, 1], fraction=0.046, pad=0.03, label="Phase (rad)")

            im_r = axes[0, 2].imshow(
                phase_res,
                cmap="RdBu_r",
                vmin=-res_vmax,
                vmax=res_vmax,
                origin="lower",
                interpolation="nearest",
            )
            axes[0, 2].set_title(
                f"Phase Residual Pred - True ({j_nm:.0f} nm, RMS={phase_rms:.3f} rad)"
            )
            axes[0, 2].set_xlabel("Pupil x (px)")
            axes[0, 2].set_ylabel("Pupil y (px)")
            fig.colorbar(im_r, ax=axes[0, 2], fraction=0.046, pad=0.03, label="Residual (rad)")

            im_psf = axes[1, 0].imshow(
                psf_mosaic,
                cmap="magma",
                vmin=psf_vmin,
                vmax=psf_vmax,
                origin="lower",
                interpolation="nearest",
            )
            for col_sep in (1, 2, 3):
                axes[1, 0].axvline(col_sep * stamp_w - 0.5, color="#FFFFFF", linewidth=0.8, alpha=0.85)
            if n_slots > 1:
                axes[1, 0].axhline(stamp_h - 0.5, color="#FFFFFF", linewidth=0.8, alpha=0.85)
            axes[1, 0].set_xticks([0.5 * stamp_w, 1.5 * stamp_w, 2.5 * stamp_w, 3.5 * stamp_w])
            axes[1, 0].set_xticklabels(
                [
                    f"GT J\n({j_nm:.0f} nm)",
                    f"PSFR J\n({j_nm:.0f} nm)",
                    f"GT K\n({k_nm:.0f} nm)",
                    f"PSFR K\n({k_nm:.0f} nm)",
                ]
            )
            y_ticks = [(row_i + 0.5) * stamp_h for row_i in range(n_slots)]
            y_labels: list[str] = []
            for row_i in range(n_slots):
                role = "On-axis" if row_i == 0 else "Outer"
                if field_xy.ndim == 2 and row_i < field_xy.shape[0] and field_xy.shape[1] >= 2:
                    fx, fy = float(field_xy[row_i, 0]), float(field_xy[row_i, 1])
                    y_labels.append(f"{role}\n({fx:+.1f},{fy:+.1f})\"")
                else:
                    y_labels.append(role)
            axes[1, 0].set_yticks(y_ticks)
            axes[1, 0].set_yticklabels(y_labels)
            axes[1, 0].set_title(
                f"log10 J/K PSFs (0.5 lam/D, D={SUBARU_DIAMETER_M:.5f} m)"
            )
            axes[1, 0].set_xlabel("Band / Source (0.5 lam/D grid)")
            fig.colorbar(im_psf, ax=axes[1, 0], fraction=0.046, pad=0.03, label="log10 PSF (eps=1e-12)")

            axes[1, 1].plot(r_lam_d, dex_j, color="#193D51", linewidth=1.5, label=f"J ({j_nm:.0f} nm)")
            axes[1, 1].plot(r_lam_d, dex_k, color="#CF7970", linewidth=1.4, label=f"K ({k_nm:.0f} nm)")
            axes[1, 1].axvline(2.44, color="#697276", linestyle="--", linewidth=0.9, label="2.44 lam/D core")
            axes[1, 1].axvline(16.0, color="#5B4685", linestyle=":", linewidth=1.0, label="16.0 lam/D Nyquist")
            axes[1, 1].set_title("1D Radial PSF Wing Error (dex)")
            axes[1, 1].set_xlabel("Angular radius (lam/D)")
            axes[1, 1].set_ylabel("Radial error (dex)")
            axes[1, 1].grid(True, alpha=0.25, linewidth=0.5)
            axes[1, 1].legend(loc="upper right", frameon=False)

            axes[1, 2].plot(u_norm, mtf_true_j, color="#19272E", linewidth=1.5, label=f"GT MTF ({j_nm:.0f} nm)")
            axes[1, 2].plot(
                u_norm,
                mtf_pred_j,
                color="#48B0DA",
                linestyle="--",
                linewidth=1.5,
                label=f"PSFR MTF ({j_nm:.0f} nm)",
            )
            axes[1, 2].plot(
                u_norm,
                np.clip(mtf_rel_j, 0.0, 1.5),
                color="#CF7970",
                linestyle=":",
                linewidth=1.2,
                label="|dMTF|/MTF (J)",
            )
            axes[1, 2].axvline(1.0, color="#697276", linestyle="--", linewidth=0.8)
            axes[1, 2].set_ylim(-0.02, 1.08)
            axes[1, 2].set_title(f"Radial MTF (passband err={mtf_err_j:.3f})")
            axes[1, 2].set_xlabel("Spatial frequency u/(D/lam)")
            axes[1, 2].set_ylabel("MTF / relative error")
            axes[1, 2].grid(True, alpha=0.25, linewidth=0.5)
            axes[1, 2].legend(loc="upper right", frameon=False)

            if suptitle_override is not None:
                suptitle = str(suptitle_override)
            elif long_exposure_10s:
                run_id_str = str(np.asarray(probe.get("run_id", "obs_0")).item())
                n_frames_10s = int(np.asarray(probe.get("n_frames", 0)).item())
                num_win_10s = int(np.asarray(probe.get("num_windows", 0)).item())
                dur_s = _scalar_float_or_none(probe.get("exposure_duration_s"))
                dur_label = f"{dur_s:.1f} s" if dur_s is not None else "10.0 s"
                if n_frames_10s > 0 and num_win_10s > 0:
                    stack_detail = f"{dur_label}, {n_frames_10s} frames/{num_win_10s} windows"
                elif n_frames_10s > 0:
                    stack_detail = f"{dur_label}, {n_frames_10s} frames"
                else:
                    stack_detail = dur_label
                suptitle = (
                    f"PSF-Reconstruction Transformer Long-Exposure Eval Probe ({stack_detail}) | "
                    f"run_id={run_id_str} (step {step_idx}) | "
                    f"Hellinger J/K={hell_j:.4f}/{hell_k:.4f} | Phase RMS={phase_rms:.3f} rad"
                )
                if veran_rms is not None:
                    suptitle += f" | R_coh RMS={veran_rms:.3f} rad"
            else:
                suptitle = (
                    "PSF-Reconstruction Transformer WSD Probe | "
                    f"step {step_idx} (epoch {epoch}, {sched_phase}, lr={lr_val:.2e}) | "
                    f"Hellinger J/K={hell_j:.4f}/{hell_k:.4f}"
                )
                if veran_rms is not None:
                    suptitle += f" | R_coh RMS={veran_rms:.3f} rad"
            fig.suptitle(
                suptitle,
                fontsize=9.0,
                fontweight="bold",
            )
            return fig
        except Exception:
            plt.close(fig)
            raise


def render_pretrain_probe_figure(
    probe: Mapping[str, Any],
    *,
    dpi: int = PSFR_TB_FIGURE_DPI,
) -> Any:
    """Render an ``Agg``-safe 2x2 Matplotlib figure for ``probes/multimae_spots_and_dm``.

    Casts all ``float16`` arrays to ``float32``, labels ``700 nm`` ``electrons``
    SHWFS detector frames and ``100%`` DM-dropout ``nm`` OPD spectrograms, and
    closes the figure on error so no figure handles leak.
    """
    if int(dpi) < 36:
        raise ValueError("dpi must be >= 36")

    vis_mask = _as_float32_array(probe["visible_spot_mask_mid"], name="visible_spot_mask_mid")
    spot_true_e = _as_float32_array(probe["spot_frame_true_electrons"], name="spot_frame_true_electrons")
    spot_recon_e = _as_float32_array(probe["spot_frame_recon_electrons"], name="spot_frame_recon_electrons")
    dm_true_nm = _as_float32_array(probe["dm_true_opd_nm"], name="dm_true_opd_nm")
    dm_recon_nm = _as_float32_array(probe["dm_recon_dropout_opd_nm"], name="dm_recon_dropout_opd_nm")

    if vis_mask.ndim != 2:
        raise ValueError(f"Expected 2D visible_spot_mask_mid, got {vis_mask.shape}")
    if spot_true_e.ndim != 2 or spot_recon_e.shape != spot_true_e.shape:
        raise ValueError(
            f"Expected matching 2D spot frames in electrons, got {spot_true_e.shape} and {spot_recon_e.shape}"
        )
    if dm_true_nm.ndim != 2 or dm_recon_nm.shape != dm_true_nm.shape:
        raise ValueError(
            f"Expected matching 2D DM OPD arrays in nm, got {dm_true_nm.shape} and {dm_recon_nm.shape}"
        )

    step_idx = int(np.asarray(probe.get("global_step", 0)).item())
    epoch = int(np.asarray(probe.get("epoch", 1)).item())
    lr_val = _scalar_float_or_none(probe.get("lr", 0.0)) or 0.0
    sched_phase = str(np.asarray(probe.get("schedule_phase", "wsd")).item())
    tube_frames = int(np.asarray(probe.get("tube_frames", 1)).item())
    spots_mse = _scalar_float_or_none(probe.get("spots_mse", 0.0)) or 0.0
    dm_drop_mse = _scalar_float_or_none(probe.get("dm_dropout_mse", 0.0)) or 0.0

    spot_pair_asinh = np.arcsinh(
        np.concatenate([spot_true_e, spot_recon_e], axis=1)
    ).astype(np.float32, copy=False)
    spot_vmin = float(np.min(spot_pair_asinh))
    spot_vmax = float(np.max(spot_pair_asinh))
    if spot_vmax <= spot_vmin:
        spot_vmax = spot_vmin + 1.0

    dm_vmax = max(
        float(np.percentile(np.abs(np.concatenate([dm_true_nm.ravel(), dm_recon_nm.ravel()])), 99.0)),
        1e-4,
    )
    w_frame = int(spot_true_e.shape[1])

    matplotlib, Figure, FigureCanvasAgg, plt = _import_agg_figure_tools()
    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    }
    with matplotlib.rc_context(rc):
        fig = Figure(figsize=(10.5, 6.6), dpi=int(dpi), constrained_layout=True)
        FigureCanvasAgg(fig)
        axes = fig.subplots(2, 2)
        try:
            im_mask = axes[0, 0].imshow(
                vis_mask,
                cmap="Blues",
                vmin=0.0,
                vmax=1.0,
                origin="lower",
                interpolation="nearest",
            )
            axes[0, 0].set_title(f"Visible SHWFS Mask (700 nm, tube={tube_frames} frames)")
            axes[0, 0].set_xlabel("Subaperture x")
            axes[0, 0].set_ylabel("Subaperture y")
            fig.colorbar(im_mask, ax=axes[0, 0], fraction=0.046, pad=0.03, label="Visible (1=unmasked)")

            im_spots = axes[0, 1].imshow(
                spot_pair_asinh,
                cmap="viridis",
                vmin=spot_vmin,
                vmax=spot_vmax,
                origin="lower",
                interpolation="nearest",
            )
            axes[0, 1].axvline(w_frame - 0.5, color="#FFFFFF", linewidth=0.9, alpha=0.9)
            axes[0, 1].set_xticks([0.5 * w_frame, 1.5 * w_frame])
            axes[0, 1].set_xticklabels(
                ["Ground Truth\n(700 nm electrons)", "PSFR MultiMAE\n(sinh electrons)"]
            )
            axes[0, 1].set_ylabel("Detector y (px)")
            axes[0, 1].set_title(f"SHWFS Spots (700 nm, electrons, MSE={spots_mse:.4f})")
            fig.colorbar(
                im_spots,
                ax=axes[0, 1],
                fraction=0.046,
                pad=0.03,
                label="asinh(electrons) at 700 nm",
            )

            im_dm_t = axes[1, 0].imshow(
                dm_true_nm,
                cmap="RdBu_r",
                vmin=-dm_vmax,
                vmax=dm_vmax,
                origin="lower",
                aspect="auto",
                interpolation="nearest",
            )
            axes[1, 0].set_title(f"Applied DM Commands GT ({dm_true_nm.shape[1]} modes, nm OPD)")
            axes[1, 0].set_xlabel("DM mode index")
            axes[1, 0].set_ylabel("Frame t")
            fig.colorbar(im_dm_t, ax=axes[1, 0], fraction=0.046, pad=0.03, label="OPD (nm)")

            im_dm_r = axes[1, 1].imshow(
                dm_recon_nm,
                cmap="RdBu_r",
                vmin=-dm_vmax,
                vmax=dm_vmax,
                origin="lower",
                aspect="auto",
                interpolation="nearest",
            )
            axes[1, 1].set_title(
                f"100% DM-Dropout PSFR Recon (MSE={dm_drop_mse:.4f}, nm OPD)"
            )
            axes[1, 1].set_xlabel("DM mode index")
            axes[1, 1].set_ylabel("Frame t")
            fig.colorbar(im_dm_r, ax=axes[1, 1], fraction=0.046, pad=0.03, label="OPD (nm)")

            fig.suptitle(
                "TubeMaskPretrainer WSD Probe | "
                f"step {step_idx} (epoch {epoch}, {sched_phase}, lr={lr_val:.2e})",
                fontsize=9.0,
                fontweight="bold",
            )
            return fig
        except Exception:
            plt.close(fig)
            raise


def log_supervised_probe_to_tensorboard(
    writer: Any,
    probe: Mapping[str, Any],
    *,
    step_idx: int | None = None,
    dpi: int = PSFR_TB_FIGURE_DPI,
) -> None:
    """Log supervised WSD probe scalars and ``probes/phase_psf_mtf`` figure cleanly."""
    if writer is None:
        return
    step = int(np.asarray(probe["global_step"]).item()) if step_idx is None else int(step_idx)
    for tag, val in extract_supervised_probe_scalars(probe).items():
        writer.add_scalar(tag, float(val), global_step=step)
    _, _, _, plt = _import_agg_figure_tools()
    fig = render_supervised_probe_figure(probe, dpi=dpi)
    try:
        writer.add_figure(SUPERVISED_PROBE_FIGURE_TAG, fig, global_step=step, close=True)
    finally:
        plt.close(fig)


def log_pretrain_probe_to_tensorboard(
    writer: Any,
    probe: Mapping[str, Any],
    *,
    step_idx: int | None = None,
    dpi: int = PSFR_TB_FIGURE_DPI,
) -> None:
    """Log MultiMAE pretrain WSD probe scalars and ``probes/multimae_spots_and_dm`` figure cleanly."""
    if writer is None:
        return
    step = int(np.asarray(probe["global_step"]).item()) if step_idx is None else int(step_idx)
    for tag, val in extract_pretrain_probe_scalars(probe).items():
        writer.add_scalar(tag, float(val), global_step=step)
    _, _, _, plt = _import_agg_figure_tools()
    fig = render_pretrain_probe_figure(probe, dpi=dpi)
    try:
        writer.add_figure(PRETRAIN_PROBE_FIGURE_TAG, fig, global_step=step, close=True)
    finally:
        plt.close(fig)


def render_pretrain_eval_modal_figure(
    summary: Mapping[str, Any],
    *,
    dpi: int = PSFR_TB_FIGURE_DPI,
) -> Any:
    """Render an ``Agg``-safe log-scale modal RMSE spectrum for ``eval/dm_mode_rmse_nm``."""
    if int(dpi) < 36:
        raise ValueError("dpi must be >= 36")

    cmd_scale = _as_float32_array(summary["command_scale_nm"], name="command_scale_nm").reshape(-1)
    mm_section = summary["multimae"]
    drop_section = summary["full_dm_dropout"]
    mm_rmse = _as_float32_array(mm_section["dm_mode_rmse_nm"], name="multimae.dm_mode_rmse_nm").reshape(-1)
    drop_rmse = _as_float32_array(
        drop_section["dm_mode_rmse_nm"], name="full_dm_dropout.dm_mode_rmse_nm"
    ).reshape(-1)
    n_modes = int(cmd_scale.shape[0])
    if mm_rmse.shape != (n_modes,) or drop_rmse.shape != (n_modes,):
        raise ValueError(
            f"Expected [M={n_modes}] modal RMSE vectors, got {mm_rmse.shape} and {drop_rmse.shape}"
        )

    mode_idx = np.arange(n_modes, dtype=np.int64)
    floor_nm = 1e-6
    scale_plot = np.maximum(np.nan_to_num(cmd_scale, nan=floor_nm), floor_nm)
    mm_plot = np.maximum(np.nan_to_num(mm_rmse, nan=floor_nm), floor_nm)
    drop_plot = np.maximum(np.nan_to_num(drop_rmse, nan=floor_nm), floor_nm)

    mm_rss = _scalar_float_or_none(mm_section.get("dm_total_wavefront_rmse_nm"))
    drop_rss = _scalar_float_or_none(drop_section.get("dm_total_wavefront_rmse_nm"))
    mm_label = (
        f"MultiMAE (RSS={mm_rss:.2f} nm)" if mm_rss is not None else "MultiMAE"
    )
    drop_label = (
        f"100% DM Dropout (RSS={drop_rss:.2f} nm)" if drop_rss is not None else "100% DM Dropout"
    )
    cfg = summary.get("config", {})
    attn_mode = str(cfg.get("encoder_attention", "interleaved"))
    num_regs = int(cfg.get("num_registers", 4))
    n_exp = int(summary.get("num_exposures", 0))

    matplotlib, Figure, FigureCanvasAgg, plt = _import_agg_figure_tools()
    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    }
    with matplotlib.rc_context(rc):
        fig = Figure(figsize=(9.0, 4.5), dpi=int(dpi), constrained_layout=True)
        FigureCanvasAgg(fig)
        ax = fig.subplots(1, 1)
        try:
            ax.semilogy(
                mode_idx,
                scale_plot,
                color="#697276",
                linestyle="--",
                linewidth=1.1,
                alpha=0.85,
                label="Training command_scale_nm (1-sigma OPD)",
            )
            ax.semilogy(
                mode_idx,
                mm_plot,
                color="#193D51",
                linewidth=1.35,
                label=mm_label,
            )
            ax.semilogy(
                mode_idx,
                drop_plot,
                color="#CF7970",
                linewidth=1.35,
                label=drop_label,
            )
            ax.set_xlabel(f"KL / DM mode index (0..{max(0, n_modes - 1)})")
            ax.set_ylabel("Wavefront OPD RMSE (nm RMS)")
            ax.set_title(
                f"TubeMaskPretrainer Modal OPD RMSE | {attn_mode}, regs={num_regs}, "
                f"{n_modes} modes, N={n_exp} exposures"
            )
            ax.grid(True, which="both", alpha=0.25, linewidth=0.5)
            ax.legend(loc="upper right", frameon=False)
            return fig
        except Exception:
            plt.close(fig)
            raise


def log_pretrain_eval_to_tensorboard(
    writer: Any,
    summary: Mapping[str, Any],
    *,
    step_idx: int = 0,
    dpi: int = PSFR_TB_FIGURE_DPI,
) -> None:
    """Log standalone pretrain evaluation scalars and ``eval/dm_mode_rmse_nm`` modal spectrum figure."""
    if writer is None:
        return
    step = int(step_idx)
    scalar_keys = (
        "dm_opd_rmse_nm",
        "dm_total_wavefront_rmse_nm",
        "dm_norm_mse",
        "spots_asinh_mse",
        "spots_electrons_rmse",
    )
    for regime in ("multimae", "full_dm_dropout"):
        section = summary.get(regime)
        if not isinstance(section, Mapping):
            continue
        for key in scalar_keys:
            val = _scalar_float_or_none(section.get(key))
            if val is not None:
                writer.add_scalar(f"eval/{regime}/{key}", float(val), global_step=step)
    _, _, _, plt = _import_agg_figure_tools()
    fig = render_pretrain_eval_modal_figure(summary, dpi=dpi)
    try:
        writer.add_figure(PRETRAIN_EVAL_MODAL_FIGURE_TAG, fig, global_step=step, close=True)
    finally:
        plt.close(fig)


def render_psfr_eval_figure(
    summary: Mapping[str, Any],
    npz_payload: Mapping[str, Any],
    *,
    dpi: int = PSFR_TB_FIGURE_DPI,
    suptitle_override: str | None = None,
    long_exposure_10s: bool = False,
) -> Any:
    """Render a compact 1x2 headless ``Agg`` figure for ``eval/widefield_wing_and_mtf`` (or ``_10s``).

    Panel 1 plots wide-field (``all`` zone) J/K 1D radial PSF profile ``dex`` error vs. angular radius
    (``lam/D``) with ``2.44 lam/D`` core and ``16.0 lam/D`` AO Nyquist vertical markers, overlaying
    model and mean-PSF baseline when available. Panel 2 plots wide-field J/K radial MTF & relative
    error vs. ``u/(D/lam)`` out to the ``1.0`` optical diffraction cutoff.
    """
    if int(dpi) < 36:
        raise ValueError("dpi must be >= 36")

    r_lam_d = _as_float32_array(
        npz_payload["radial_bin_centers_lam_d"], name="radial_bin_centers_lam_d"
    ).reshape(-1)
    u_norm = _as_float32_array(
        npz_payload["mtf_bin_centers_u_norm"], name="mtf_bin_centers_u_norm"
    ).reshape(-1)
    bands_arr = np.asarray(npz_payload.get("bands_nm", [1250.0, 2200.0]), dtype=np.float64).reshape(-1)
    j_nm = float(bands_arr[0]) if bands_arr.size >= 1 else 1250.0
    k_nm = float(bands_arr[1]) if bands_arr.size >= 2 else 2200.0

    opt_geom = summary.get("optical_geometry", {}) if isinstance(summary.get("optical_geometry"), Mapping) else {}
    core_r = float(opt_geom.get("core_radius_lam_d", 2.44))
    nyq_r = float(opt_geom.get("ao_nyquist_radius_lam_d", 16.0))
    diam_m = float(opt_geom.get("diameter_m", SUBARU_DIAMETER_M))
    n_exp = int(summary.get("num_exposures", 0))

    has_model = "model_radial_dex_by_band_zone" in npz_payload
    has_base = "baseline_radial_dex_by_band_zone" in npz_payload

    matplotlib, Figure, FigureCanvasAgg, plt = _import_agg_figure_tools()
    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 8.0,
        "axes.titlesize": 8.8,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.2,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    }
    with matplotlib.rc_context(rc):
        fig = Figure(figsize=(10.5, 4.4), dpi=int(dpi), constrained_layout=True)
        FigureCanvasAgg(fig)
        axes = fig.subplots(1, 2)
        try:
            ax_dex, ax_mtf = axes[0], axes[1]

            # Panel 1: Wide-field 1D radial PSF profile dex error vs. angular radius (lam/D).
            if has_model or has_base:
                if has_model:
                    m_dex = _as_float32_array(
                        npz_payload["model_radial_dex_by_band_zone"], name="model_radial_dex_by_band_zone"
                    )
                    ax_dex.plot(r_lam_d, m_dex[0, 0], color="#193D51", linewidth=1.6, label=f"PSFR J ({j_nm:.0f} nm)")
                    ax_dex.plot(r_lam_d, m_dex[1, 0], color="#CF7970", linewidth=1.5, label=f"PSFR K ({k_nm:.0f} nm)")
                if has_base:
                    b_dex = _as_float32_array(
                        npz_payload["baseline_radial_dex_by_band_zone"], name="baseline_radial_dex_by_band_zone"
                    )
                    ax_dex.plot(
                        r_lam_d,
                        b_dex[0, 0],
                        color="#48B0DA",
                        linestyle="--",
                        linewidth=1.3,
                        label=f"Mean-PSF J ({j_nm:.0f} nm)",
                    )
                    ax_dex.plot(
                        r_lam_d,
                        b_dex[1, 0],
                        color="#D99B52",
                        linestyle="--",
                        linewidth=1.3,
                        label=f"Mean-PSF K ({k_nm:.0f} nm)",
                    )
                ax_dex.axvline(core_r, color="#697276", linestyle="--", linewidth=0.9, label=f"{core_r:.2f} lam/D core")
                ax_dex.axvline(nyq_r, color="#5B4685", linestyle=":", linewidth=1.0, label=f"{nyq_r:.1f} lam/D Nyquist")
                ax_dex.set_xlabel("Angular radius (lam/D)")
                ax_dex.set_ylabel("Wide-field 1D radial error (dex)")
                ax_dex.set_title("Wide-Field J/K Radial Wing Profile Error (dex)")
                ax_dex.grid(True, alpha=0.25, linewidth=0.5)
                ax_dex.legend(loc="upper right", frameon=False)
            elif isinstance(summary.get("gt_propagation"), Mapping):
                gt_bands = summary["gt_propagation"].get("by_band", {})
                x_pos = np.arange(3, dtype=np.float64)
                width = 0.35
                j_vals = [
                    float(gt_bands.get("J", {}).get(k, 0.0))
                    for k in ("radial_dex_core", "radial_dex_ao_control", "radial_dex_super_nyquist_wings")
                ]
                k_vals = [
                    float(gt_bands.get("K", {}).get(k, 0.0))
                    for k in ("radial_dex_core", "radial_dex_ao_control", "radial_dex_super_nyquist_wings")
                ]
                ax_dex.bar(x_pos - 0.5 * width, j_vals, width=width, color="#193D51", label=f"GT Prop J ({j_nm:.0f} nm)")
                ax_dex.bar(x_pos + 0.5 * width, k_vals, width=width, color="#CF7970", label=f"GT Prop K ({k_nm:.0f} nm)")
                ax_dex.set_xticks(x_pos)
                ax_dex.set_xticklabels([f"Core\n(<={core_r:.2f})", f"AO Control\n(<={nyq_r:.1f})", f"Wings\n(>{nyq_r:.1f})"])
                ax_dex.set_ylabel("On-axis GT prop radial error (dex)")
                ax_dex.set_title("GT Fraunhofer Propagation Radial Error (dex)")
                ax_dex.grid(True, axis="y", alpha=0.25, linewidth=0.5)
                ax_dex.legend(loc="upper right", frameon=False)

            # Panel 2: Wide-field J/K radial MTF & relative error vs. u/(D/lam) out to 1.0 cutoff.
            if has_model or has_base:
                pass_mask = u_norm <= 1.05
                u_plot = u_norm[pass_mask] if pass_mask.any() else u_norm
                true_key = (
                    "model_mtf_true_radial_by_band_zone"
                    if "model_mtf_true_radial_by_band_zone" in npz_payload
                    else "baseline_mtf_true_radial_by_band_zone"
                )
                if true_key in npz_payload:
                    mtf_true = _as_float32_array(npz_payload[true_key], name=true_key)
                    t_j = mtf_true[0, 0][pass_mask] if pass_mask.any() else mtf_true[0, 0]
                    t_k = mtf_true[1, 0][pass_mask] if pass_mask.any() else mtf_true[1, 0]
                    ax_mtf.plot(u_plot, t_j, color="#19272E", linewidth=1.4, label=f"GT MTF J ({j_nm:.0f} nm)")
                    ax_mtf.plot(u_plot, t_k, color="#697276", linewidth=1.3, linestyle="-.", label=f"GT MTF K ({k_nm:.0f} nm)")
                if has_model and "model_mtf_pred_radial_by_band_zone" in npz_payload:
                    m_mtf = _as_float32_array(
                        npz_payload["model_mtf_pred_radial_by_band_zone"], name="model_mtf_pred_radial_by_band_zone"
                    )
                    m_rel = _as_float32_array(
                        npz_payload["model_mtf_rel_error_curve_by_band_zone"],
                        name="model_mtf_rel_error_curve_by_band_zone",
                    )
                    p_j = m_mtf[0, 0][pass_mask] if pass_mask.any() else m_mtf[0, 0]
                    p_k = m_mtf[1, 0][pass_mask] if pass_mask.any() else m_mtf[1, 0]
                    r_j = np.clip(m_rel[0, 0][pass_mask] if pass_mask.any() else m_rel[0, 0], 0.0, 1.5)
                    r_k = np.clip(m_rel[1, 0][pass_mask] if pass_mask.any() else m_rel[1, 0], 0.0, 1.5)
                    ax_mtf.plot(u_plot, p_j, color="#48B0DA", linestyle="--", linewidth=1.4, label="PSFR MTF J")
                    ax_mtf.plot(u_plot, p_k, color="#CF7970", linestyle="--", linewidth=1.4, label="PSFR MTF K")
                    ax_mtf.plot(u_plot, r_j, color="#193D51", linestyle=":", linewidth=1.2, label="|dMTF|/MTF J")
                    ax_mtf.plot(u_plot, r_k, color="#A8383B", linestyle=":", linewidth=1.2, label="|dMTF|/MTF K")
                if has_base and "baseline_mtf_rel_error_curve_by_band_zone" in npz_payload:
                    b_rel = _as_float32_array(
                        npz_payload["baseline_mtf_rel_error_curve_by_band_zone"],
                        name="baseline_mtf_rel_error_curve_by_band_zone",
                    )
                    br_j = np.clip(b_rel[0, 0][pass_mask] if pass_mask.any() else b_rel[0, 0], 0.0, 1.5)
                    ax_mtf.plot(u_plot, br_j, color="#D99B52", linestyle=":", linewidth=1.1, label="Base |dMTF|/MTF J")
                ax_mtf.axvline(1.0, color="#697276", linestyle="--", linewidth=0.9, label="u = D/lam cutoff")
                ax_mtf.set_xlim(0.0, 1.05)
                ax_mtf.set_ylim(-0.02, 1.15)
                ax_mtf.set_xlabel(f"Spatial frequency u/(D/lam) (D={diam_m:.5f} m)")
                ax_mtf.set_ylabel("Radial MTF / relative error")
                ax_mtf.set_title("Wide-Field J/K Radial MTF & Relative Error")
                ax_mtf.grid(True, alpha=0.25, linewidth=0.5)
                ax_mtf.legend(loc="upper right", frameon=False, ncol=2)
            elif isinstance(summary.get("gt_propagation"), Mapping):
                gt_bands = summary["gt_propagation"].get("by_band", {})
                x_pos = np.arange(2, dtype=np.float64)
                width = 0.35
                j_vals = [
                    float(gt_bands.get("J", {}).get("mtf_rel_error", 0.0)),
                    float(gt_bands.get("J", {}).get("hellinger", 0.0)),
                ]
                k_vals = [
                    float(gt_bands.get("K", {}).get("mtf_rel_error", 0.0)),
                    float(gt_bands.get("K", {}).get("hellinger", 0.0)),
                ]
                ax_mtf.bar(x_pos - 0.5 * width, j_vals, width=width, color="#193D51", label=f"J ({j_nm:.0f} nm)")
                ax_mtf.bar(x_pos + 0.5 * width, k_vals, width=width, color="#CF7970", label=f"K ({k_nm:.0f} nm)")
                ax_mtf.set_xticks(x_pos)
                ax_mtf.set_xticklabels(["MTF rel err\n(u <= D/lam)", "Hellinger"])
                ax_mtf.set_ylabel("Discrepancy")
                ax_mtf.set_title(f"GT Propagation MTF & Hellinger (D={diam_m:.5f} m)")
                ax_mtf.grid(True, axis="y", alpha=0.25, linewidth=0.5)
                ax_mtf.legend(loc="upper right", frameon=False)

            if suptitle_override is not None:
                suptitle_str = str(suptitle_override)
            else:
                if long_exposure_10s:
                    n_obs = int(summary.get("num_observations", n_exp))
                    dur_s = _scalar_float_or_none(summary.get("exposure_duration_s"))
                    tot_frames = int(summary.get("total_frames_per_observation", 0))
                    dur_str = f"{dur_s:.1f} s" if dur_s is not None else "10.0 s"
                    frames_tag = f", {tot_frames} frames/obs" if tot_frames > 0 else ""
                    title_bits = [
                        f"PSF-Reconstruction Transformer Long-Exposure Wide-Field Eval "
                        f"({dur_str}, N={n_obs} observations{frames_tag})"
                    ]
                else:
                    title_bits = [f"PSF-Reconstruction Transformer Wide-Field Eval (N={n_exp} exposures)"]
                if isinstance(summary.get("model"), Mapping):
                    m_psf = summary["model"].get("psf", {}).get("overall", {})
                    h_val = _scalar_float_or_none(m_psf.get("hellinger"))
                    p_rms = _scalar_float_or_none(summary["model"].get("phase", {}).get("phase_rms_rad"))
                    if h_val is not None:
                        title_bits.append(f"Hellinger={h_val:.4f}")
                    if p_rms is not None:
                        title_bits.append(f"Phase RMS={p_rms:.3f} rad")
                suptitle_str = " | ".join(title_bits)
            fig.suptitle(suptitle_str, fontsize=9.0, fontweight="bold")
            return fig
        except Exception:
            plt.close(fig)
            raise


def render_polychromatic_ircs_eval_figure(
    summary_block: Mapping[str, Any],
    npz_payload: Mapping[str, Any],
    *,
    dpi: int = PSFR_TB_FIGURE_DPI,
    suptitle_override: str | None = None,
) -> Any:
    """Render a 1x2 headless ``Agg`` figure for ``eval/polychromatic_ircs_10s``.

    Masks ``NaN``-padded variable-bin rows per filter via ``np.isfinite(...)`` so
    ``IRCS_J``, ``IRCS_H``, ``IRCS_Kp``, and custom ``--filter-curve`` bands plot on
    exact physical ``lam/D`` and ``u/(D/lam)`` coordinates without leaking figure handles.
    """
    if int(dpi) < 36:
        raise ValueError("dpi must be >= 36")

    required_keys = (
        "polychromatic_filter_names",
        "polychromatic_effective_wavelength_nm",
        "polychromatic_pixel_scale_mas",
        "polychromatic_radial_bin_centers_lam_d_by_filter",
        "polychromatic_radial_dex_by_filter",
        "polychromatic_mtf_bin_centers_u_norm_by_filter",
        "polychromatic_mtf_pred_radial_by_filter",
        "polychromatic_mtf_true_radial_by_filter",
        "polychromatic_mtf_rel_error_curve_by_filter",
    )
    missing = [k for k in required_keys if k not in npz_payload]
    if missing:
        raise ValueError(f"Missing required polychromatic NPZ arrays for IRCS figure: {missing}")

    filt_names = [str(x) for x in np.asarray(npz_payload["polychromatic_filter_names"]).reshape(-1).tolist()]
    n_filt = len(filt_names)
    if n_filt < 1:
        raise ValueError("Expected at least one polychromatic filter in polychromatic_filter_names")

    eff_wls = np.asarray(npz_payload["polychromatic_effective_wavelength_nm"], dtype=np.float64).reshape(-1)
    px_scales = np.asarray(npz_payload["polychromatic_pixel_scale_mas"], dtype=np.float64).reshape(-1)
    if eff_wls.shape != (n_filt,) or px_scales.shape != (n_filt,):
        raise ValueError(
            f"Expected [{n_filt}] wavelength/pixel-scale vectors, got {eff_wls.shape} and {px_scales.shape}"
        )

    rad_centers_mat = np.asarray(npz_payload["polychromatic_radial_bin_centers_lam_d_by_filter"], dtype=np.float64)
    rad_dex_mat = np.asarray(npz_payload["polychromatic_radial_dex_by_filter"], dtype=np.float64)
    mtf_centers_mat = np.asarray(npz_payload["polychromatic_mtf_bin_centers_u_norm_by_filter"], dtype=np.float64)
    mtf_pred_mat = np.asarray(npz_payload["polychromatic_mtf_pred_radial_by_filter"], dtype=np.float64)
    mtf_true_mat = np.asarray(npz_payload["polychromatic_mtf_true_radial_by_filter"], dtype=np.float64)
    mtf_err_mat = np.asarray(npz_payload["polychromatic_mtf_rel_error_curve_by_filter"], dtype=np.float64)

    if rad_centers_mat.ndim != 2 or rad_centers_mat.shape[0] != n_filt or rad_dex_mat.shape != rad_centers_mat.shape:
        raise ValueError(
            f"Mismatched polychromatic radial curve shapes: {rad_centers_mat.shape} vs {rad_dex_mat.shape}"
        )
    if (
        mtf_centers_mat.ndim != 2
        or mtf_centers_mat.shape[0] != n_filt
        or mtf_pred_mat.shape != mtf_centers_mat.shape
        or mtf_true_mat.shape != mtf_centers_mat.shape
        or mtf_err_mat.shape != mtf_centers_mat.shape
    ):
        raise ValueError(
            f"Mismatched polychromatic MTF curve shapes: centers={mtf_centers_mat.shape}, "
            f"pred={mtf_pred_mat.shape}, true={mtf_true_mat.shape}, err={mtf_err_mat.shape}"
        )

    opt_geom = (
        summary_block.get("optical_geometry", {})
        if isinstance(summary_block.get("optical_geometry"), Mapping)
        else {}
    )
    core_r = float(opt_geom.get("core_radius_lam_d", 2.44))
    nyq_r = float(opt_geom.get("ao_nyquist_radius_lam_d", 16.0))
    diam_m = float(opt_geom.get("diameter_m", SUBARU_DIAMETER_M))

    palette = ("#193D51", "#CF7970", "#2E8B57", "#5B4685", "#D99B52", "#48B0DA")
    matplotlib, Figure, FigureCanvasAgg, plt = _import_agg_figure_tools()
    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 8.0,
        "axes.titlesize": 8.8,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 6.8,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    }
    with matplotlib.rc_context(rc):
        fig = Figure(figsize=(11.2, 4.6), dpi=int(dpi), constrained_layout=True)
        FigureCanvasAgg(fig)
        axes = fig.subplots(1, 2)
        try:
            ax_dex, ax_mtf = axes[0], axes[1]
            max_u_seen = 1.15
            for f_idx, fname in enumerate(filt_names):
                col = palette[f_idx % len(palette)]
                lam_nm = float(eff_wls[f_idx])
                px_mas = float(px_scales[f_idx])

                rad_valid = np.isfinite(rad_centers_mat[f_idx]) & np.isfinite(rad_dex_mat[f_idx])
                if not rad_valid.any():
                    raise ValueError(f"Filter {fname!r} has zero finite radial dex bins")
                r_f = rad_centers_mat[f_idx, rad_valid].astype(np.float32)
                dex_f = rad_dex_mat[f_idx, rad_valid].astype(np.float32)
                ax_dex.plot(
                    r_f,
                    dex_f,
                    color=col,
                    linewidth=1.55,
                    label=f"{fname} ({lam_nm:.0f} nm, {px_mas:.2f} mas/px)",
                )

                mtf_valid = (
                    np.isfinite(mtf_centers_mat[f_idx])
                    & np.isfinite(mtf_true_mat[f_idx])
                    & np.isfinite(mtf_pred_mat[f_idx])
                    & np.isfinite(mtf_err_mat[f_idx])
                )
                if not mtf_valid.any():
                    raise ValueError(f"Filter {fname!r} has zero finite MTF bins")
                u_f = mtf_centers_mat[f_idx, mtf_valid].astype(np.float32)
                mtf_t_f = mtf_true_mat[f_idx, mtf_valid].astype(np.float32)
                mtf_p_f = mtf_pred_mat[f_idx, mtf_valid].astype(np.float32)
                mtf_e_f = np.clip(mtf_err_mat[f_idx, mtf_valid], 0.0, 1.5).astype(np.float32)
                max_u_seen = max(max_u_seen, float(np.max(u_f)) * 1.02)

                ax_mtf.plot(u_f, mtf_t_f, color=col, linestyle="-", linewidth=1.45, alpha=0.9, label=f"GT MTF {fname}")
                ax_mtf.plot(u_f, mtf_p_f, color=col, linestyle="--", linewidth=1.4, label=f"PSFR MTF {fname}")
                ax_mtf.plot(u_f, mtf_e_f, color=col, linestyle=":", linewidth=1.2, label=f"|dMTF|/MTF {fname}")

            ax_dex.axvline(core_r, color="#697276", linestyle="--", linewidth=0.9, label=f"{core_r:.2f} lam/D core")
            ax_dex.axvline(nyq_r, color="#5B4685", linestyle=":", linewidth=1.0, label=f"{nyq_r:.1f} lam/D Nyquist")
            ax_dex.set_xlabel("Angular radius (lam/D)")
            ax_dex.set_ylabel("On-axis 1D radial error (dex)")
            ax_dex.set_title("On-Axis Broadband IRCS Radial Wing Profile Error (dex)")
            ax_dex.grid(True, alpha=0.25, linewidth=0.5)
            ax_dex.legend(loc="upper right", frameon=False)

            ax_mtf.axvline(1.0, color="#697276", linestyle="--", linewidth=0.9, label="u = D/lam cutoff")
            ax_mtf.set_xlim(0.0, max_u_seen)
            ax_mtf.set_ylim(-0.02, 1.18)
            ax_mtf.set_xlabel(f"Spatial frequency u/(D/lam) (D={diam_m:.5f} m)")
            ax_mtf.set_ylabel("Broadband radial MTF / relative error")
            ax_mtf.set_title("On-Axis Broadband IRCS Radial MTF & Relative Error")
            ax_mtf.grid(True, alpha=0.25, linewidth=0.5)
            ax_mtf.legend(loc="upper right", frameon=False, ncol=2)

            if suptitle_override is not None:
                suptitle_poly = str(suptitle_override)
            else:
                is_10s = "num_observations" in summary_block or "exposure_duration_s" in summary_block
                if is_10s:
                    n_obs = int(summary_block.get("num_observations", summary_block.get("num_exposures", 0)))
                    dur_s = _scalar_float_or_none(summary_block.get("exposure_duration_s"))
                    tot_frames = int(summary_block.get("total_frames_per_observation", 0))
                    dur_str = f"{dur_s:.1f} s" if dur_s is not None else "10.0 s"
                    frames_tag = f", {tot_frames} frames/obs" if tot_frames > 0 else ""
                    header_bits = [
                        f"PSF-Reconstruction Transformer On-Axis Broadband IRCS Eval "
                        f"({dur_str}, N={n_obs} observations{frames_tag})"
                    ]
                else:
                    n_exp_b = int(summary_block.get("num_exposures", 0))
                    header_bits = [
                        f"PSF-Reconstruction Transformer On-Axis Broadband IRCS Eval (N={n_exp_b} exposures)"
                    ]
                poly_sec = (
                    summary_block["polychromatic_on_axis"]
                    if isinstance(summary_block.get("polychromatic_on_axis"), Mapping)
                    else summary_block
                )
                poly_ov = poly_sec.get("overall", {}) if isinstance(poly_sec, Mapping) else {}
                if isinstance(poly_ov, Mapping):
                    h_ov = _scalar_float_or_none(poly_ov.get("hellinger"))
                    m_ov = _scalar_float_or_none(poly_ov.get("mtf_rel_error"))
                    if h_ov is not None:
                        header_bits.append(f"Hellinger={h_ov:.4f}")
                    if m_ov is not None:
                        header_bits.append(f"MTF err={m_ov:.3f}")
                suptitle_poly = " | ".join(header_bits)
            fig.suptitle(suptitle_poly, fontsize=9.0, fontweight="bold")
            return fig
        except Exception:
            plt.close(fig)
            raise


def log_psfr_eval_to_tensorboard(
    writer: Any,
    summary: Mapping[str, Any],
    npz_payload: Mapping[str, Any],
    *,
    npz_payload_10s: Mapping[str, Any] | None = None,
    probe_10s_payload: Mapping[str, Any] | None = None,
    step_idx: int = 0,
    dpi: int = PSFR_TB_FIGURE_DPI,
) -> None:
    """Log rank-0 wide-field ``0.2 s`` and stacked ``10.0 s`` ``psfr eval`` scalars and diagnostic figures."""
    if writer is None:
        return
    step = int(step_idx)
    psf_scalar_keys = (
        "hellinger",
        "hellinger_core",
        "hellinger_ao_control",
        "hellinger_super_nyquist_wings",
        "radial_dex_core",
        "radial_dex_ao_control",
        "radial_dex_super_nyquist_wings",
        "mtf_rel_error",
        "centroid_error_mas",
        "flux_abs_error",
        "wing_ellipticity_error",
    )
    outer_scalar_keys = (
        "hellinger_super_nyquist_wings",
        "radial_dex_super_nyquist_wings",
    )

    def _log_psf_report(prefix: str, report: Mapping[str, Any]) -> None:
        psf_sec = report.get("psf")
        if not isinstance(psf_sec, Mapping):
            return
        overall = psf_sec.get("overall")
        if isinstance(overall, Mapping):
            for key in psf_scalar_keys:
                val = _scalar_float_or_none(overall.get(key))
                if val is not None:
                    writer.add_scalar(f"{prefix}/psf/overall/{key}", float(val), global_step=step)
        by_band = psf_sec.get("by_band")
        if isinstance(by_band, Mapping):
            for band_name, band_tag in (("J", "j"), ("K", "k")):
                b_sec = by_band.get(band_name)
                if not isinstance(b_sec, Mapping):
                    continue
                for key in psf_scalar_keys:
                    val = _scalar_float_or_none(b_sec.get(key))
                    if val is not None:
                        writer.add_scalar(f"{prefix}/psf/{band_tag}/{key}", float(val), global_step=step)
        by_bz = psf_sec.get("by_band_and_zone")
        if isinstance(by_bz, Mapping):
            for band_name, band_tag in (("J", "j"), ("K", "k")):
                outer_sec = by_bz.get(band_name, {}).get("outer_field") if isinstance(by_bz.get(band_name), Mapping) else None
                if not isinstance(outer_sec, Mapping):
                    continue
                for key in outer_scalar_keys:
                    val = _scalar_float_or_none(outer_sec.get(key))
                    if val is not None:
                        writer.add_scalar(f"{prefix}/outer_field/{band_tag}/{key}", float(val), global_step=step)

    model_sec = summary.get("model")
    if isinstance(model_sec, Mapping):
        phase_sec = model_sec.get("phase")
        if isinstance(phase_sec, Mapping):
            for key in ("phase_rms_rad", "abs_piston_rad", "signed_piston_rad"):
                val = _scalar_float_or_none(phase_sec.get(key))
                if val is not None:
                    writer.add_scalar(f"eval/phase/{key}", float(val), global_step=step)
        _log_psf_report("eval", model_sec)

    base_sec = summary.get("baseline")
    if isinstance(base_sec, Mapping):
        _log_psf_report("eval/baseline", base_sec)

    gt_sec = summary.get("gt_propagation")
    if isinstance(gt_sec, Mapping):
        gt_keys = ("hellinger", "flux_abs_error", "mtf_rel_error")
        gt_overall = gt_sec.get("overall")
        if isinstance(gt_overall, Mapping):
            for key in gt_keys:
                val = _scalar_float_or_none(gt_overall.get(key))
                if val is not None:
                    writer.add_scalar(f"eval/gt_propagation/overall/{key}", float(val), global_step=step)
        gt_bands = gt_sec.get("by_band")
        if isinstance(gt_bands, Mapping):
            for band_name, band_tag in (("J", "j"), ("K", "k")):
                b_sec = gt_bands.get(band_name)
                if not isinstance(b_sec, Mapping):
                    continue
                for key in gt_keys:
                    val = _scalar_float_or_none(b_sec.get(key))
                    if val is not None:
                        writer.add_scalar(f"eval/gt_propagation/{band_tag}/{key}", float(val), global_step=step)

    poly_keys = (
        "hellinger",
        "hellinger_super_nyquist_wings",
        "radial_dex_core",
        "radial_dex_ao_control",
        "radial_dex_super_nyquist_wings",
        "mtf_rel_error",
        "flux_abs_error",
        "centroid_error_mas",
        "strehl",
        "strehl_abs_error",
        "fwhm_mas",
        "fwhm_over_dl",
        "ee50_mas",
        "ee50_over_dl",
    )

    def _log_polychromatic_section(prefix: str, poly_block: Mapping[str, Any]) -> None:
        poly_overall = poly_block.get("overall")
        if isinstance(poly_overall, Mapping):
            for key in poly_keys:
                val = _scalar_float_or_none(poly_overall.get(key))
                if val is not None:
                    writer.add_scalar(f"{prefix}/polychromatic/overall/{key}", float(val), global_step=step)
        poly_by_filter = poly_block.get("by_filter")
        if isinstance(poly_by_filter, Mapping):
            for filt_name, f_sec in poly_by_filter.items():
                if not isinstance(f_sec, Mapping):
                    continue
                tag = str(filt_name).lower()
                for key in poly_keys:
                    val = _scalar_float_or_none(f_sec.get(key))
                    if val is not None:
                        writer.add_scalar(f"{prefix}/polychromatic/{tag}/{key}", float(val), global_step=step)

    poly_sec = summary.get("polychromatic_on_axis")
    if isinstance(poly_sec, Mapping):
        _log_polychromatic_section("eval", poly_sec)

    _, _, _, plt = _import_agg_figure_tools()
    fig = render_psfr_eval_figure(summary, npz_payload, dpi=dpi)
    try:
        writer.add_figure(EVAL_WIDEFIELD_FIGURE_TAG, fig, global_step=step, close=True)
    finally:
        plt.close(fig)

    long_sec = summary.get("long_exposure_10s")
    if isinstance(long_sec, Mapping):
        l1_val = _scalar_float_or_none(long_sec.get("window_vs_long_psf_max_l1"))
        if l1_val is not None:
            writer.add_scalar("eval_10s/window_vs_long_psf_max_l1", float(l1_val), global_step=step)

        logged_veran_10s = False
        long_model = long_sec.get("model")
        if isinstance(long_model, Mapping):
            long_phase = long_model.get("phase")
            if isinstance(long_phase, Mapping):
                for key in ("phase_rms_rad", "abs_piston_rad", "signed_piston_rad", "veran_phase_rms_rad"):
                    val = _scalar_float_or_none(long_phase.get(key))
                    if val is not None:
                        writer.add_scalar(f"eval_10s/phase/{key}", float(val), global_step=step)
                        if key == "veran_phase_rms_rad":
                            logged_veran_10s = True
            _log_psf_report("eval_10s", long_model)

        if (
            not logged_veran_10s
            and isinstance(probe_10s_payload, Mapping)
            and "veran_phase_rms_rad" in probe_10s_payload
        ):
            v_rms_10s = _scalar_float_or_none(probe_10s_payload.get("veran_phase_rms_rad"))
            if v_rms_10s is not None:
                writer.add_scalar("eval_10s/phase/veran_phase_rms_rad", float(v_rms_10s), global_step=step)

        long_base = long_sec.get("baseline")
        if isinstance(long_base, Mapping):
            _log_psf_report("eval_10s/baseline", long_base)

        long_poly = long_sec.get("polychromatic_on_axis")
        if isinstance(long_poly, Mapping):
            _log_polychromatic_section("eval_10s", long_poly)

        if isinstance(npz_payload_10s, Mapping) and "radial_bin_centers_lam_d" in npz_payload_10s:
            fig_10s = render_psfr_eval_figure(
                long_sec,
                npz_payload_10s,
                dpi=dpi,
                long_exposure_10s=True,
            )
            try:
                writer.add_figure(EVAL_WIDEFIELD_10S_FIGURE_TAG, fig_10s, global_step=step, close=True)
            finally:
                plt.close(fig_10s)

        if isinstance(probe_10s_payload, Mapping):
            fig_probe_10s = render_supervised_probe_figure(
                probe_10s_payload,
                dpi=dpi,
                long_exposure_10s=True,
            )
            try:
                writer.add_figure(EVAL_PROBE_10S_FIGURE_TAG, fig_probe_10s, global_step=step, close=True)
            finally:
                plt.close(fig_probe_10s)

        if (
            isinstance(long_poly, Mapping)
            and isinstance(npz_payload_10s, Mapping)
            and "polychromatic_filter_names" in npz_payload_10s
        ):
            fig_poly_10s = render_polychromatic_ircs_eval_figure(
                long_sec,
                npz_payload_10s,
                dpi=dpi,
            )
            try:
                writer.add_figure(EVAL_POLYCHROMATIC_IRCS_10S_FIGURE_TAG, fig_poly_10s, global_step=step, close=True)
            finally:
                plt.close(fig_poly_10s)
