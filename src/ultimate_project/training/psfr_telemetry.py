"""Default-on training history JSONL and WSD probe snapshot telemetry for PSFR runners."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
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
from ultimate_project.models.psfr import illuminated_subapertures, select_rows

LAYERSCALE_LOG_INTERVAL: int = 50
MAX_PROBE_SNAPSHOT_BYTES: int = 1 * 1024 * 1024
MAX_PROBES_DIR_BYTES: int = 25 * 1024 * 1024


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


@torch.no_grad()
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
) -> dict[str, Any]:
    """Capture compact float16/float32 supervised phase, PSF, radial dex, and MTF probe arrays."""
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
            memory = base_model.encode(frames, commands, telemetry=telemetry)
            phase_pred = base_model.decode_phase(memory).float()
            psf_pred = base_model.psf_decoder(memory, queries).float()

            bands_nm = exposure_bands_nm(probe_dir)
            cfg = base_model.cfg

            phase_pred_np = phase_pred[0].cpu().numpy()
            phase_true_np = target_phase[0].cpu().numpy()
            phase_stats = evaluate_phase_window(phase_pred_np, phase_true_np, pupil)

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

            t_mid = phase_pred_np.shape[0] // 2
            illum = pupil > 0
            p_mid = phase_pred_np[t_mid].copy()
            t_mid_arr = phase_true_np[t_mid].copy()
            p_mid[illum] = p_mid[illum] - float(np.mean(p_mid[illum]))
            t_mid_arr[illum] = t_mid_arr[illum] - float(np.mean(t_mid_arr[illum]))
            p_mid[~illum] = 0.0
            t_mid_arr[~illum] = 0.0

            outer_slot = len(sel_indices) - 1
            panel_slots = [0, outer_slot] if len(sel_indices) > 1 else [0]
            return {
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
                "radial_dex_j": rad_dex[:, 0, :].mean(axis=0).astype(np.float32),
                "radial_dex_k": rad_dex[:, 1, :].mean(axis=0).astype(np.float32),
                "radial_pred_on_axis_j": rad_pred[0, 0, :].astype(np.float32),
                "radial_true_on_axis_j": rad_true[0, 0, :].astype(np.float32),
                "mtf_bin_centers_u_norm": geom.mtf_centers_u_norm.astype(np.float32),
                "mtf_passband_mask": geom.mtf_passband_mask,
                "mtf_rel_error_j": mtf_rel[:, 0, :].mean(axis=0).astype(np.float32),
                "mtf_rel_error_k": mtf_rel[:, 1, :].mean(axis=0).astype(np.float32),
                "mtf_pred_on_axis_j": mtf_pred[0, 0, :].astype(np.float32),
                "mtf_true_on_axis_j": mtf_true[0, 0, :].astype(np.float32),
                "phase_pred_mid_j_rad": p_mid.astype(np.float16),
                "phase_true_mid_j_rad": t_mid_arr.astype(np.float16),
                "psf_pred_panel": psf_pred_np[panel_slots].astype(np.float16),
                "psf_true_panel": psf_true_np[panel_slots].astype(np.float16),
            }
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
