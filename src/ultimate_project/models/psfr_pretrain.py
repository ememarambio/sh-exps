"""Frozen-flow wind-tube MultiMAE pretraining modules for closed-loop PSFR."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultimate_project.models.densevit import (
    FourierPosEmbed,
    LayerScale,
    MLP,
    RotaryEmbedding,
    ViT5encoder,
    _apply_rms_norm,
    rotate_half,
)
from ultimate_project.models.psfr import (
    ExposureConfig,
    ExposureMemory,
    PSFReconstructionTransformer,
    detector_spots,
    illuminated_subapertures,
    select_rows,
    validate_readings,
)


@dataclass
class WindTubeMask:
    visible: torch.Tensor         # original detector indices [B,T,V]
    target_frames: torch.Tensor   # [B,Q]
    target_patches: torch.Tensor
    tube_frames: torch.Tensor     # [B]


def sample_wind_tubes(
    active: torch.Tensor,
    time: int,
    wind_mps: torch.Tensor,
    pitch_m: float,
    cadence_s: float,
    mask_fraction: float,
    max_targets: int,
    generator: torch.Generator | None = None,
) -> WindTubeMask:
    """Sample a fixed visible count per frame, allowing a different tube duration per exposure."""
    if time < 1 or active.numel() < 2 or max_targets < 1 or not 0 < mask_fraction < 1:
        raise ValueError("Need frames, at least two illuminated spots, targets and a mask fraction in (0,1)")
    if not all(math.isfinite(x) and x > 0 for x in (pitch_m, cadence_s)):
        raise ValueError("Subaperture pitch in metres and frame cadence in seconds must be finite and positive")
    if wind_mps.ndim != 1 or not wind_mps.isfinite().all() or (wind_mps < 0).any():
        raise ValueError("Supply one finite nonnegative maximum layer wind speed in m/s per exposure")
    # Zero wind gives a full-exposure tube. Round half up and clip to the available frames.
    crossing = 2 * pitch_m / (cadence_s * wind_mps)
    lengths = (crossing + 0.5).floor().clamp(1, time).long()
    hidden_count = min(active.numel() - 1, max(1, round(mask_fraction * active.numel())))
    visible, target_frames, target_patches = [], [], []
    device = active.device
    for length in lengths.tolist():
        if 1 < length < time:
            t_offset = int(torch.randint(0, length, (1,), device=device, generator=generator).item())
        else:
            t_offset = 0
        segments = (time + t_offset + length - 1) // length
        order = torch.rand(segments, active.numel(), device=device, generator=generator).argsort(-1)
        ids = active[order].repeat_interleave(length, dim=0)[t_offset : t_offset + time]
        visible_ids = ids[:, hidden_count:]
        visible.append(visible_ids.sort(dim=-1).values)

        if length > 4 and time > 1:
            n_grid_slots = int(active.max().item()) + 1
            vis_lookup = torch.zeros((time, n_grid_slots), dtype=torch.bool, device=device)
            vis_lookup.scatter_(1, visible_ids, True)
            near_vis = vis_lookup.clone()
            for shift in (1, 2):
                if shift < time:
                    near_vis[shift:] |= vis_lookup[:-shift]
                    near_vis[:-shift] |= vis_lookup[shift:]
            hidden_ids = ids[:, :hidden_count]
            t_rows = torch.arange(time, device=device)[:, None].expand(time, hidden_count)
            is_boundary_leak = near_vis[t_rows, hidden_ids]
            safe_flat = (~is_boundary_leak).reshape(-1).nonzero(as_tuple=False).flatten()
            if safe_flat.numel() >= max_targets:
                perm_safe = torch.randperm(safe_flat.numel(), device=device, generator=generator)[:max_targets]
                choices = safe_flat[perm_safe]
            else:
                unsafe_flat = is_boundary_leak.reshape(-1).nonzero(as_tuple=False).flatten()
                need = min(max_targets, time * hidden_count) - safe_flat.numel()
                safe_perm = (
                    safe_flat[torch.randperm(safe_flat.numel(), device=device, generator=generator)]
                    if safe_flat.numel() > 0
                    else safe_flat
                )
                if need > 0 and unsafe_flat.numel() > 0:
                    unsafe_perm = unsafe_flat[
                        torch.randperm(unsafe_flat.numel(), device=device, generator=generator)[:need]
                    ]
                    choices = torch.cat((safe_perm, unsafe_perm), dim=0)
                else:
                    choices = safe_perm[:max_targets]
        else:
            choices = torch.randperm(time * hidden_count, device=device, generator=generator)[:max_targets]
        target_frames.append(choices // hidden_count)
        target_patches.append(ids[choices // hidden_count, choices % hidden_count])
    return WindTubeMask(torch.stack(visible), torch.stack(target_frames), torch.stack(target_patches), lengths)


def sample_modality_counts(
    spots: int,
    frames: int,
    sizes: Mapping[str, tuple[int, int]],
    mask_fraction: float,
    source_dropout: float,
    device: torch.device | str,
    generator: torch.Generator | None,
) -> tuple[int, dict[str, int]]:
    """Split one visible-token budget, respecting the cost of each physical reading."""
    if spots < 2 or frames < 1 or not 0 < mask_fraction < 1 or not 0 <= source_dropout <= 1:
        raise ValueError("Need illuminated spots, frames, 0 < mask_fraction < 1 and 0 <= source_dropout <= 1")
    # Reserve one visible and one hidden spot in each frame for the wind-tube task.
    total = frames * spots + sum(count * cost for count, cost in sizes.values())
    budget = max(frames, round((1 - mask_fraction) * total)) - frames
    capacity = {}
    for name, (count, cost) in sizes.items():
        dropped = torch.rand((), device=device, generator=generator).item() < source_dropout
        capacity[name] = 0 if dropped else count
    available = (spots - 2) * frames + sum(capacity[k] * cost for k, (_, cost) in sizes.items())
    budget = min(budget, available)
    counts = {name: 0 for name in sizes}
    names = [name for name in sizes if capacity[name]]
    order = torch.randperm(len(names), device=device, generator=generator).tolist()
    # Independent Gamma(1,1) draws normalized by their sum give Dirichlet(1,...,1).
    # Include one component for spots. Map shares to legal counts of whole readings.
    weights = torch.empty(len(names) + 1, device=device).exponential_(generator=generator).tolist()
    remaining_weight = sum(weights)
    for index in order:
        name = names[index]
        cost = sizes[name][1]
        available -= capacity[name] * cost
        low = max(0, (budget - available + cost - 1) // cost)
        high = min(capacity[name], budget // cost)
        # A physical reading is indivisible. Leave any remainder to the spots.
        low = min(low, high)
        share = weights[index] / remaining_weight
        remaining_weight -= weights[index]
        count = low + min(high - low, int(share * (high - low + 1)))
        counts[name] = count
        budget -= count * cost
    return min(spots - 1, 1 + budget // frames), counts


def partition_readings(
    values: torch.Tensor,
    visible: int,
    generator: torch.Generator | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    order = torch.rand(values.shape[:2], device=values.device, generator=generator).argsort(1)
    return order[:, :visible].sort(1).values, order[:, visible:].sort(1).values


class KeyPosRotaryCrossAttention(nn.Module):
    """Fused SDPA cross-attention with K-only spatial/modality embeddings and 1D relative time RoPE."""

    def __init__(self, dim: int, num_heads: int, *, rope_base: float = 1e-4) -> None:
        super().__init__()
        if dim % (4 * num_heads):
            raise ValueError("dim must be divisible by 4 * heads for half-head 1D time RoPE")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)
        self.time_rope = RotaryEmbedding(self.head_dim // 2, base=rope_base)
        self.proj = nn.Linear(dim, dim, bias=True)

    def _reshape_heads(self, t: torch.Tensor) -> torch.Tensor:
        b, n, c = t.shape
        return t.reshape(b, n, self.num_heads, self.head_dim).transpose(1, 2)

    def _apply_time_rope(self, t: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        half = self.head_dim // 2
        t_rot, t_pass = t[..., :half], t[..., half:]
        inv_freq = self.time_rope.inv_freq.to(device=t.device, dtype=t.dtype)
        pos = positions.to(device=t.device, dtype=t.dtype)
        if pos.ndim == 3 and pos.shape[-1] == 2:
            pos = pos[..., 0]
        if pos.ndim == 1:
            freqs = torch.einsum("n,d->nd", pos, inv_freq)
            emb = torch.repeat_interleave(freqs, repeats=2, dim=-1)
            cos = emb.cos().unsqueeze(0).unsqueeze(0)
            sin = emb.sin().unsqueeze(0).unsqueeze(0)
        elif pos.ndim == 2:
            freqs = torch.einsum("bn,d->bnd", pos, inv_freq)
            emb = torch.repeat_interleave(freqs, repeats=2, dim=-1)
            cos = emb.cos().unsqueeze(1)
            sin = emb.sin().unsqueeze(1)
        else:
            raise ValueError(f"Expected 1D (N,) or 2D (B, N) timestamps, got {tuple(pos.shape)}")
        t_rot = t_rot * cos + rotate_half(t_rot) * sin
        return torch.cat((t_rot, t_pass), dim=-1)

    def forward(
        self,
        query: torch.Tensor,
        key_input: torch.Tensor,
        value_input: torch.Tensor,
        *,
        query_times: torch.Tensor,
        key_times: torch.Tensor,
    ) -> torch.Tensor:
        b, nq, c = query.shape
        q = _apply_rms_norm(self.q_norm, self._reshape_heads(self.q_proj(query)))
        k = _apply_rms_norm(self.k_norm, self._reshape_heads(self.k_proj(key_input)))
        v = self._reshape_heads(self.v_proj(value_input))
        q = self._apply_time_rope(q, query_times)
        k = self._apply_time_rope(k, key_times)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).reshape(b, nq, c))


class KeyPosRotaryCrossBlock(nn.Module):
    """Pre-RMSNorm + QK-RMSNorm + LayerScale cross-attention block with K-only key_pos and 1D time RoPE."""

    def __init__(
        self,
        cfg: ExposureConfig,
        *,
        mlp_ratio: float = 4.0,
        layerscale_init: float = 1e-4,
    ) -> None:
        super().__init__()
        self.norm_q = nn.RMSNorm(cfg.dim)
        self.norm_kv = nn.RMSNorm(cfg.dim)
        self.cross = KeyPosRotaryCrossAttention(cfg.dim, cfg.heads)
        self.ls1 = LayerScale(cfg.dim, init_value=layerscale_init)
        self.norm2 = nn.RMSNorm(cfg.dim)
        self.mlp = MLP(cfg.dim, mlp_ratio=mlp_ratio)
        self.ls2 = LayerScale(cfg.dim, init_value=layerscale_init)

    def forward(
        self,
        q: torch.Tensor,
        memory_tokens: torch.Tensor,
        key_pos: torch.Tensor,
        *,
        query_times: torch.Tensor,
        key_times: torch.Tensor,
    ) -> torch.Tensor:
        v_in = _apply_rms_norm(self.norm_kv, memory_tokens)
        k_in = v_in + key_pos.to(v_in.dtype)
        q = q + self.ls1(
            self.cross(_apply_rms_norm(self.norm_q, q), k_in, v_in, query_times=query_times, key_times=key_times)
        )
        return q + self.ls2(self.mlp(_apply_rms_norm(self.norm2, q)))


class TelemetryReadout(nn.Module):
    """Query the shared memory at each hidden reading's acquisition time."""

    def __init__(self, cfg: ExposureConfig, features: int) -> None:
        super().__init__()
        self.query = nn.Parameter(torch.empty(1, 1, cfg.dim))
        nn.init.trunc_normal_(self.query, std=0.02)
        self.cross = KeyPosRotaryCrossBlock(cfg, layerscale_init=1e-4)
        self.output = nn.Sequential(nn.RMSNorm(cfg.dim), nn.Linear(cfg.dim, features))
        self.apply(ViT5encoder._init_weights)

    def forward(
        self,
        positions: torch.Tensor,
        keys: torch.Tensor,
        key_pos: torch.Tensor,
        key_times: torch.Tensor,
    ) -> torch.Tensor:
        queries = self.query.expand(*positions.shape, -1)
        decoded = self.cross(queries, keys, key_pos, query_times=positions, key_times=key_times)
        return self.output(decoded)


class TubeMaskPretrainer(nn.Module):
    """Reconstruct hidden detector spots and telemetry readings from one shared encoder."""

    def __init__(self, model: PSFReconstructionTransformer, *, command_scale: Any = None) -> None:
        super().__init__()
        self.encoder = model.encoder
        cfg = self.encoder.cfg
        self.register_buffer("registered_pupil", model.query_pupil.detach().clone())
        if command_scale is None:
            scale = self.encoder.spatial.command_scale.detach().float().clone()
        else:
            scale = torch.as_tensor(command_scale, dtype=torch.float32).expand(cfg.modes).clone()
            if not scale.isfinite().all() or (scale <= 0).any():
                raise ValueError("Each command mode needs a finite, positive reconstruction scale")
            self.encoder.spatial.command_scale.copy_(
                scale.to(
                    device=self.encoder.spatial.command_scale.device,
                    dtype=self.encoder.spatial.command_scale.dtype,
                )
            )
        self.register_buffer("command_scale", scale)
        self.query_position = FourierPosEmbed((cfg.patch_grid, cfg.patch_grid), cfg.dim)
        self.spot_pos_embed = FourierPosEmbed((cfg.patch_grid, cfg.patch_grid), cfg.dim)
        self.spot_type = nn.Parameter(torch.empty(1, 1, 1, cfg.dim))
        self.command_key_ids = nn.Parameter(torch.empty(1, 1, cfg.command_tokens, cfg.dim))
        self.context_type = (
            nn.Parameter(torch.empty(1, 1, cfg.dim))
            if bool(self.encoder.telemetry_adapters)
            else None
        )
        self.cross = KeyPosRotaryCrossBlock(cfg, layerscale_init=1e-4)
        self.readout = nn.Sequential(nn.RMSNorm(cfg.dim), nn.Linear(cfg.dim, (cfg.frame_size // cfg.patch_grid) ** 2))
        self.query_position.apply(ViT5encoder._init_weights)
        self.spot_pos_embed.apply(ViT5encoder._init_weights)
        self.cross.apply(ViT5encoder._init_weights)
        self.readout.apply(ViT5encoder._init_weights)
        nn.init.ones_(self.query_position.pos_gain)
        nn.init.ones_(self.spot_pos_embed.pos_gain)
        nn.init.trunc_normal_(self.spot_type, std=0.02)
        nn.init.trunc_normal_(self.command_key_ids, std=0.02)
        if self.context_type is not None:
            nn.init.trunc_normal_(self.context_type, std=0.02)
        self.source_heads = nn.ModuleDict({"dm": TelemetryReadout(cfg, cfg.modes)})
        for name, adapter in self.encoder.telemetry_adapters.items():
            self.source_heads[name] = TelemetryReadout(cfg, adapter.features)

    def _build_memory_and_key_pos(self, memory: ExposureMemory) -> tuple[torch.Tensor, torch.Tensor]:
        spots = memory.subapertures.flatten(1, 2)
        batch = spots.shape[0]
        dtype = spots.dtype
        spot_table = self.spot_pos_embed.get_pos(device=spots.device, dtype=dtype)[0]
        spot_pos = (spot_table[memory.patch_ids] + self.spot_type.to(dtype)).flatten(1, 2)
        mem_parts = [spots]
        pos_parts = [spot_pos]
        if memory.commands.shape[1]:
            mem_parts.append(memory.commands.flatten(1, 2))
            cmd_pos = self.command_key_ids.to(dtype).expand(batch, memory.commands.shape[1], -1, -1).flatten(1, 2)
            pos_parts.append(cmd_pos)
        if memory.context is not None and memory.context.shape[1]:
            mem_parts.append(memory.context)
            if self.context_type is not None:
                ctx_pos = self.context_type.to(dtype).expand(batch, memory.context.shape[1], -1)
            else:
                ctx_pos = memory.context.new_zeros(memory.context.shape)
            pos_parts.append(ctx_pos)
        return torch.cat(mem_parts, dim=1), torch.cat(pos_parts, dim=1)

    def forward(
        self,
        frames: torch.Tensor,
        max_wind_mps: Any,
        *,
        dm_commands: torch.Tensor | None = None,
        telemetry: Mapping[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        subaperture_pitch_m: float,
        cadence_s: float = 0.002,
        mask_fraction: float = 0.75,
        source_dropout: float = 0.15,
        max_targets: int = 256,
        generator: torch.Generator | None = None,
        precomputed_mask: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if frames.ndim != 4 or min(frames.shape[:2]) < 1:
            raise ValueError("Expected nonempty detector exposures [B,T,H,W]")
        batch, time = frames.shape[:2]
        cfg = self.encoder.cfg
        speeds = torch.as_tensor(max_wind_mps, dtype=torch.float32, device=frames.device)
        if speeds.ndim == 0:
            speeds = speeds.expand(batch)
        if speeds.shape != (batch,):
            raise ValueError("max_wind_mps must be scalar or have one value per exposure")
        timeline = torch.arange(time, device=frames.device).expand(batch, -1)
        sources: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        sizes: dict[str, tuple[int, int]] = {}
        if dm_commands is not None:
            validate_readings(dm_commands, timeline, frames, cfg.modes)
            sources["dm"] = (dm_commands, timeline)
            sizes["dm"] = (time, cfg.command_tokens)
        for name, (values, positions) in (telemetry or {}).items():
            adapter = self.encoder.telemetry_adapters[name]
            validate_readings(values, positions, frames, adapter.features)
            sources[name] = (values, positions)
            sizes[name] = (values.shape[1], 1)

        if precomputed_mask is not None:
            nb = frames.device.type == "cuda"
            vis_spots = precomputed_mask["visible"].to(frames.device, non_blocking=nb)
            mask = WindTubeMask(
                visible=vis_spots,
                target_frames=precomputed_mask["target_frames"].to(frames.device, non_blocking=nb),
                target_patches=precomputed_mask["target_patches"].to(frames.device, non_blocking=nb),
                tube_frames=precomputed_mask["tube_frames"].to(frames.device, non_blocking=nb),
            )
            spots = int(vis_spots.shape[2])
            visible = {
                name: precomputed_mask["visible_rows"][name].to(frames.device, non_blocking=nb)
                for name in sources
            }
            hidden = {
                name: precomputed_mask["hidden_rows"][name].to(frames.device, non_blocking=nb)
                for name in sources
            }
            context: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
            key_times = [timeline.repeat_interleave(spots, 1)]
            for name, (values, positions) in sources.items():
                keep = visible[name]
                if keep.shape[1]:
                    times = select_rows(positions, keep)
                    key_times.append(times.repeat_interleave(sizes[name][1], 1))
                    if name != "dm":
                        context[name] = (select_rows(values, keep), times)
        else:
            active = illuminated_subapertures(self.registered_pupil, cfg.patch_grid)
            spots, counts = sample_modality_counts(
                active.numel(), time, sizes, mask_fraction, source_dropout, frames.device, generator
            )
            mask = sample_wind_tubes(
                active, time, speeds, subaperture_pitch_m, cadence_s, 1 - spots / active.numel(), max_targets, generator
            )
            visible = {}
            hidden = {}
            context = {}
            key_times = [timeline.repeat_interleave(spots, 1)]
            for name, (values, positions) in sources.items():
                keep, hide = partition_readings(values, counts[name], generator)
                visible[name], hidden[name] = keep, hide
                if keep.shape[1]:
                    times = select_rows(positions, keep)
                    key_times.append(times.repeat_interleave(sizes[name][1], 1))
                    if name != "dm":
                        context[name] = (select_rows(values, keep), times)
        memory = self.encoder(
            frames,
            dm_commands,
            mask.visible,
            command_rows=visible.get("dm"),
            telemetry=context,
        )
        keys, key_pos = self._build_memory_and_key_pos(memory)
        key_times_cat = torch.cat(key_times, dim=1)
        queries = self.query_position.get_pos(device=keys.device, dtype=keys.dtype)[0][mask.target_patches]
        decoded = self.cross(queries, keys, key_pos, query_times=mask.target_frames, key_times=key_times_cat)
        predicted = self.readout(decoded)
        pixels = detector_spots(frames, cfg.patch_grid, mask.target_frames, mask.target_patches)
        losses = {"spots": F.mse_loss(predicted.float(), torch.asinh(pixels.detach().float()))}
        predictions: dict[str, torch.Tensor] = {}
        for name, (values, positions) in sources.items():
            rows = hidden[name]
            if rows.shape[1]:
                scale = self.command_scale if name == "dm" else self.encoder.telemetry_adapters[name].target_scale
                output = self.source_heads[name](select_rows(positions, rows), keys, key_pos, key_times_cat).float()
                target = select_rows(values.detach(), rows).float() / scale
                losses[name] = F.mse_loss(output, target)
                predictions[name] = output * scale  # return the original physical units
        return {
            "loss": sum(losses.values()),
            "losses": losses,
            "predicted_asinh_electrons": predicted,
            "telemetry_predictions": predictions,
            "visible_rows": visible,
            "hidden_rows": hidden,
            "mask": mask,
        }


__all__ = [
    "KeyPosRotaryCrossAttention",
    "KeyPosRotaryCrossBlock",
    "TelemetryReadout",
    "TubeMaskPretrainer",
    "WindTubeMask",
    "partition_readings",
    "sample_modality_counts",
    "sample_wind_tubes",
]
